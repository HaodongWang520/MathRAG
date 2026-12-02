from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .context import build_context, citation_support, load_texts
from .profile import SessionProfile, create_profile, estimate_tokens, observe, render_profile
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from .rerank import FEATURES, FeatureBuilder
from .retrieve import MSE_COMBOS, Retriever, _as_list
from .user_profile import DualProfile
from .user_store import ProfileStore, now_iso
from .utils import get_logger, save_json

log = get_logger("rag")

# 会话级画像：只存在内存里，进程结束即消失（不落盘、不登录）。
_SESSIONS: dict[str, SessionProfile] = {}


def get_session(session_id: str, survey: dict | None = None) -> SessionProfile:
    """取当前会话画像；首轮才应用问卷，后续轮次不被重复覆盖。"""
    profile = _SESSIONS.get(session_id)
    if profile is None:
        profile = create_profile(session_id, survey)
        _SESSIONS[session_id] = profile
        log.info("新建会话画像: %s（问卷字段 %d 个）", session_id, len(profile.explicit))
    return profile


def reset_sessions() -> None:
    """清空所有会话画像（测试/演示用；本就只在内存中）。"""
    _SESSIONS.clear()


def _load_texts(path: Path, doc_ids: set[str]) -> dict[str, dict]:
    """兼容旧调用名；实现已迁到 ``mathrag.context.load_texts``。"""
    return load_texts(path, doc_ids)


def run(cfg: Config, split: str = "test", n: int | None = None, dry_run: bool = False,
        run_name: str = "hybrid_all", session_id: str | None = None,
        survey: dict | None = None, profile_enabled: bool | None = None,
        user_id: str | None = None, log_events: bool = True,
        use_rerank: bool = True) -> Path:
    dataset = cfg.get("dataset.name", "mse")
    processed = cfg.path("processed") / dataset
    queries = pd.read_parquet(processed / f"queries_{split}.parquet")
    limit = n or int(cfg.get("rag.max_queries", 50))
    queries = queries.head(limit)

    # 画像：user_id 走双画像（持久化快照 + 事件日志）；否则才回退到会话级临时画像
    use_profile = bool(cfg.get("rag.profile.enabled", True)) if profile_enabled is None else profile_enabled
    profile: SessionProfile | None = None
    dual: DualProfile | None = None
    store: ProfileStore | None = None
    if user_id:
        store = ProfileStore(cfg.path("profiles") / "profiles.sqlite")
        store.upsert_user(user_id)
        if use_profile:
            payload = store.load_profile(user_id)
            if payload:
                dual = DualProfile.from_dict(payload)
                log.info(
                    "启用双画像: user=%s, source=%s, items=%d, teaching_level=%s",
                    user_id, dual.interest.source, dual.interest.n_items, dual.teaching.level or "未设置",
                )
            else:
                # 没有快照时仍记录事件，但本轮不注入画像；提示先跑构建脚本
                log.warning("用户 %s 尚无画像快照，本轮不注入画像；先跑 scripts/48_build_profiles.py --user-id %s",
                            user_id, user_id)
    elif use_profile and session_id:
        profile = get_session(session_id, survey)
        log.info("启用会话级画像: session=%s, level=%s", session_id, profile.level or "未自报")

    retriever = Retriever(cfg)
    from .retrieve import PW_COMBOS

    combos = MSE_COMBOS if dataset == "mse" else PW_COMBOS
    sources = combos.get(run_name, combos.get("hybrid_bd", ["bm25", "dense"]))
    top_n = int(cfg.get("rag.top_n", 5))
    max_context = int(cfg.get("rag.max_context_chars", 6000))

    # 检索：优先接入 GBDT 重排模型（与最终检索方案一致）；模型缺失时回退到加权融合
    builder, model, retrieval_mode = None, None, "fusion"
    model_path = processed / "rerank_model.pkl"
    if use_rerank and dataset == "mse" and model_path.exists():
        saved = joblib.load(model_path)
        if list(saved.get("features", FEATURES)) != FEATURES:
            raise RuntimeError(f"重排模型特征与当前代码不一致: {model_path}")
        model = saved["model"]
        depth = int(saved.get("depth", cfg.get("retrieve.depth", 4000)))
        pool = int(saved.get("pool", cfg.get("rerank.pool", 1500)))
        builder = FeatureBuilder(cfg, retriever, depth=depth, pool=pool)
        retrieval_mode = "gbdt_rerank"
        log.info("RAG 检索接入 GBDT 重排模型（depth=%d, pool=%d）", depth, pool)
    else:
        log.warning("未找到 %s，回退到加权融合检索（先跑 scripts/11_rerank.py 可启用重排）", model_path)

    # 级联精排：GBDT 粗排取前 top_in，再用 BGE cross-encoder 精排到 top_n
    cascade_cfg = dict(cfg.get("rag.cascade", {}) or {})
    use_cascade = bool(cascade_cfg.get("enabled", False)) and builder is not None
    top_in = int(cascade_cfg.get("top_in", 20))
    reranker = None
    if use_cascade:
        from .bge_rerank import BgeReranker

        reranker = BgeReranker(
            model_name=str(cascade_cfg.get("model", "BAAI/bge-reranker-base")),
            max_length=int(cascade_cfg.get("max_length", 384)),
            batch=int(cascade_cfg.get("batch", 8)),
            threads=int(cascade_cfg.get("threads", 0)) or None,
        )
        log.info("启用 BGE 级联精排: GBDT 前 %d -> BGE -> top %d", top_in, top_n)

    # 先检索，收集需要的文档 id
    plans = []
    needed: set[str] = set()
    limit = top_in if use_cascade else top_n
    for _, row in queries.iterrows():
        if builder is not None:
            X, _, ids, _ = builder.build(row)
            if len(ids):
                scores = model.predict_proba(X)[:, 1]
                ranked = [ids[i] for i in np.argsort(-scores)][:limit]
            else:
                runs = retriever.search_all(row["text"], _as_list(row["tags"]))
                ranked = [d for d, _ in retriever.fuse(runs, sources)][:limit]
        else:
            runs = retriever.search_all(row["text"], _as_list(row["tags"]))
            ranked = [d for d, _ in retriever.fuse(runs, sources)][:limit]
        plans.append((row, ranked))
        needed.update(ranked)

    texts = _load_texts(processed / "docs.parquet", needed)
    log.info("检索完成，涉及候选文档 %d 条", len(texts))

    if use_cascade:
        refined = []
        t0 = time.time()
        for row, ranked in plans:
            items = [(d, texts[d]) for d in ranked if d in texts]
            refined.append((row, reranker.rerank(row["text"], items, top_n)))
        plans = refined
        log.info("BGE 精排完成: %d 条查询, %.1fs", len(plans), time.time() - t0)

    client = None
    if not dry_run:
        key_env = cfg.get("rag.api_key_env", "DEEPSEEK_API_KEY")
        api_key = os.environ.get(key_env) or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(f"未设置 {key_env}，可先用 --dry-run 检查 prompt")
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("需要安装 openai：pip install openai") from exc
        import httpx

        # httpx 0.28 解析 NO_PROXY 中的 "[::1]" 会抛 InvalidURL；未配置代理时直接忽略代理变量
        proxy_env = any(
            os.environ.get(k)
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
        )
        http_client = httpx.Client(trust_env=False) if not proxy_env else None
        client = OpenAI(api_key=api_key, base_url=cfg.get("rag.base_url"), http_client=http_client)

    out_dir = cfg.path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row, ranked in plans:
        items = [(d, texts[d]) for d in ranked if d in texts]
        context, order = build_context(items, max_context)
        profile_block = ""
        if dual is not None:
            observe(dual.teaching, row)
            profile_block = dual.render(
                max_tokens=int(cfg.get("rag.profile.max_tokens", 250))
            )
        elif profile is not None:
            observe(profile, row)
            profile_block = render_profile(
                profile, max_tokens=int(cfg.get("rag.profile.max_tokens", 250))
            )
        if store is not None and log_events:
            # user_id + 时间戳：只记结构化事件，不记问答正文
            store.log_event(
                user_id, row["qid"], "query", "ask", now_iso(),
                meta={"tags": _as_list(row["tags"]), "qtype": str(row.get("qtype", ""))},
            )
        user_prompt = build_user_prompt(row["text"], context=context, profile_block=profile_block)
        record = {
            "qid": str(row["qid"]),
            "question": row["text"],
            "gold": _as_list(row["gold"]),
            "retrieval_mode": retrieval_mode,
            "retrieved": order,
            "retrieval_hit": any(d in set(row["gold"]) for d in order),
            "prompt": user_prompt,
            "prompt_version": PROMPT_VERSION,
            "user_id": user_id,
            "profile_source": ("dual:" + dual.interest.source) if dual is not None else ("session" if profile else "none"),
            "profile_block": profile_block,
            "profile_tokens": estimate_tokens(profile_block),
        }
        if dry_run:
            record["answer"] = ""
        else:
            resp = client.chat.completions.create(
                model=cfg.get("rag.model", "deepseek-chat"),
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=float(cfg.get("rag.temperature", 0.2)),
            )
            answer = resp.choices[0].message.content or ""
            record["answer"] = answer
            record["citations"] = citation_support(answer, order, texts)
        records.append(record)

    suffix = "dryrun" if dry_run else "answers"
    out_path = out_dir / f"rag_{dataset}_{split}_{suffix}.jsonl"
    pd.DataFrame(records).to_json(out_path, orient="records", lines=True, force_ascii=False)

    if not dry_run:
        flat = []
        for rec in records:
            for c in rec.get("citations", []):
                flat.append({"qid": rec["qid"], "answer": rec["answer"], **c, "manual_ok": ""})
        ann = pd.DataFrame(flat)
        ann.to_csv(out_dir / f"rag_citations_to_check_{split}.csv", index=False, encoding="utf-8-sig")
        supported = sum(1 for rec in records for c in rec.get("citations", []) if c["supported"])
        total = sum(len(rec.get("citations", [])) for rec in records)
        summary = {
            "n_queries": len(records),
            "retrieval_mode": retrieval_mode,
            "retrieval_hit_rate": sum(1 for r in records if r["retrieval_hit"]) / max(1, len(records)),
            "n_citations": total,
            "citation_overlap_supported_rate": supported / max(1, total),
        }
        save_json(out_dir / f"rag_summary_{dataset}_{split}.json", summary)
        log.info("RAG 摘要: %s", summary)

    log.info("已写入 %s", out_path)
    return out_path
