"""交互式 RAG：最终检索（29 维 GBDT + 微调 BGE）+ 双画像 + v3 提示词。

用法：
    # 单条问题
    python scripts/59_chat_final.py --query "如何计算 2x2 矩阵的逆" --tags "linear-algebra,matrices" --user-id u_calc

    # 用 test 集里的 qid（自动带 tags）
    python scripts/59_chat_final.py --qid q0000409 --user-id u_calc

    # 只看检索与 prompt，不调用大模型
    python scripts/59_chat_final.py --query "..." --dry-run --no-bge

    # 交互模式（首次 --user-id 会自动弹 5 题问卷）
    python scripts/59_chat_final.py --user-id u_calc

    # 强制首次问卷（非交互终端/自动化也可以用）
    python scripts/59_chat_final.py --user-id u_new --onboarding

环境变量：DEEPSEEK_API_KEY（真实回答时需要；base_url 见 configs/default.yaml）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.final_retrieval import FinalRanker, RankResult  # noqa: E402
from mathrag.prompts import SYSTEM_PROMPT, PROMPT_VERSION, build_user_prompt  # noqa: E402
from mathrag.profile import SessionProfile, create_profile, observe, parse_survey  # noqa: E402
from mathrag.context import build_context, citation_support  # noqa: E402
from mathrag.user_profile import DualProfile  # noqa: E402
from mathrag.user_store import ProfileStore, now_iso  # noqa: E402
from mathrag.utils import get_logger  # noqa: E402

log = get_logger("59_chat_final")

# 进程内画像缓存：同一 user_id 的 DualProfile 只从 SQLite 读一次，
# 后续轮次的 observe()/turns/recent_tags 留在同一个对象里。
_PROFILE_CACHE: dict[str, DualProfile] = {}

# 反馈语法：c1=点击第1篇，s2=收藏第2篇，k3=跳过第3篇
_FEEDBACK_RE = re.compile(r"(?<![A-Za-z])([cskCSK])\s*(\d+)")


def _load_query(qid: str) -> tuple[str, list[str]]:
    proc = ROOT / "data" / "processed" / "mse" / "queries_test.parquet"
    df = pd.read_parquet(proc)
    hit = df[df["qid"] == qid]
    if hit.empty:
        raise SystemExit(f"qid 不存在: {qid}")
    row = hit.iloc[0]
    raw = row["tags"]
    tags = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    return str(row["text"]), [str(t) for t in tags]


def _team_onboard(user_id: str, store: ProfileStore) -> SessionProfile:
    """首次使用：5 题问卷 + 2 个可选项，写入 teaching-only 快照。

    只写教学画像，不碰兴趣向量；兴趣画像等后续有 ask/click 事件后再用
    scripts/48_build_profiles.py 重建。
    """
    print("\n[首次使用] 还没有教学画像，先填 5 个问题；不确定的直接回车跳过。")
    print("  阶段：high_school / undergrad_low / undergrad_high / master / self")
    print("  目标：exam / homework / research / interest")
    print("  深度：L1 直觉 / L2 推导 / L3 严格")
    print("  知识状态格式：已掌握=求导法则,矩阵乘法;薄弱=分部积分\n")

    def ask(prompt: str, default: str = "") -> str:
        try:
            value = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return ""
        return value or default

    stage = ask("Q1 学习阶段 > ")
    goal = ask("Q2 主要目标 > ")
    courses = ask("Q3 已学课程（逗号分隔，可空）> ")
    level = ask("Q4 解释深度 L1/L2/L3 > ")
    knowledge = ask("Q5 知识状态（已掌握=…;薄弱=…，可空）> ")
    language = ask("Q6 回答语言（中文/English，默认中文）> ", "中文")
    styles = ask("Q7 讲解风格（逗号分隔，可空，如 例子优先,分步推导）> ")

    survey = parse_survey(
        stage=stage or None,
        goal=goal or None,
        courses=courses or None,
        level=level or None,
        knowledge=knowledge or None,
        language=language,
        styles=styles or None,
    )
    teach = create_profile(user_id, survey)
    if not teach.has_content():
        print("[首次使用] 没有填任何字段，本次不保存；下次会重新询问。")
        return teach
    store.upsert_user(user_id)
    existing = store.load_profile(user_id) or {}
    existing.pop("_updated_at", None)
    existing["user_id"] = user_id
    existing["teaching"] = teach.to_teaching_dict()
    store.save_profile(user_id, existing)
    bits = [f"阶段={teach.stage or '未填'}", f"目标={teach.goal or '未填'}",
            f"深度={teach.level or '未填'}"]
    print(f"[首次使用] 已保存教学画像：{'，'.join(bits)}；薄弱点={'、'.join(teach.weak) or '未填'}")
    return teach


def _profile_block(cfg: Config, user_id: str | None, qid: str, query: str,
                   tags: list[str], allow_onboard: bool = False,
                   cache: dict[str, DualProfile] | None = None) -> tuple[str, DualProfile | None]:
    if not user_id:
        return "", None
    cache = _PROFILE_CACHE if cache is None else cache
    store = ProfileStore(cfg.path("profiles") / "profiles.sqlite")

    dual = cache.get(user_id)
    if dual is None:
        store.upsert_user(user_id)
        payload = store.load_profile(user_id)
        if (not payload or not payload.get("teaching")) and allow_onboard:
            teach = _team_onboard(user_id, store)
            if teach.has_content():
                payload = store.load_profile(user_id)
        if not payload:
            log.warning("用户 %s 无画像快照；加 --onboarding 填问卷，或跑 scripts/48_build_profiles.py --user-id %s", user_id, user_id)
            return "", None
        dual = DualProfile.from_dict(payload)
        cache[user_id] = dual

    # 只更新内存中的教学画像；不写回快照
    observe(dual.teaching, {"qid": qid, "text": query, "tags": tags})
    return dual.render(max_tokens=int(cfg.get("rag.profile.max_tokens", 250))), dual


def _feedback_enabled(args) -> bool:
    """默认只在交互终端开启；--feedback 强制开启，--no-feedback/--no-log-events 关闭。"""
    if args.dry_run or args.no_feedback or args.no_log_events:
        return False
    return bool(args.feedback) or sys.stdin.isatty()


def _parse_feedback(text: str, n: int) -> list[tuple[str, int]]:
    """解析 c1,s2,k3；返回 [(event_type, 1-based rank)]，越界/重复忽略。"""
    out: list[tuple[str, int]] = []
    for code, idx in _FEEDBACK_RE.findall(text or ""):
        event = {"c": "click", "s": "save", "k": "skip"}[code.lower()]
        rank = int(idx)
        if 1 <= rank <= n and (event, rank) not in out:
            out.append((event, rank))
    return out


def _collect_feedback(cfg: Config, result: RankResult, user_id: str, tags: list[str],
                      qid: str, query: str, enabled: bool) -> list[dict]:
    """回答后收集 click/save/skip，写入 events 表；返回本轮反馈摘要。"""
    if not enabled or not user_id or not result.items:
        return []

    # 终端宽度：先让用户看清“这五篇到底是什么”，再让用户打标。
    width = max(72, min(110, shutil.get_terminal_size((100, 24)).columns - 4))

    def clean(value: object, limit: int) -> str:
        s = re.sub(r"\s+", " ", str(value or "")).strip()
        return s[:limit].rstrip() + "…" if len(s) > limit else s

    print("\n[反馈] 先读内容，再决定 c / s / k：")
    print(f"  当前问题：{clean(query, 120)}")
    print("  c = 会点开 / 相关      s = 会收藏 / 值得回看      k = 跳过 / 不相关")
    print("=" * width)
    for i, (doc_id, doc) in enumerate(result.items, 1):
        title = clean(doc.get("title") or "（无标题）", 110)
        body = clean(doc.get("text") or "（无正文）", 360)
        for ln in textwrap.wrap(f"[{i}] {doc_id}  {title}", width=width,
                                subsequent_indent="    ",
                                break_long_words=False, break_on_hyphens=False):
            print(ln)
        for ln in textwrap.wrap("内容：" + body, width=width - 4,
                                break_long_words=False, break_on_hyphens=False):
            print("    " + ln)
        print("-" * width)

    try:
        raw = input("输入 c1,s2,k3；可多项；回车跳过 > ").strip()
    except (EOFError, KeyboardInterrupt):
        return []
    picked = _parse_feedback(raw, len(result.items))
    if raw and not picked:
        print("[反馈] 未识别到有效标记，本次不写事件。")
        return []

    store = ProfileStore(cfg.path("profiles") / "profiles.sqlite")
    weight = {"click": 1.0, "save": 1.5, "skip": 0.0}
    out: list[dict] = []
    for event, rank in picked:
        doc_id, _ = result.items[rank - 1]
        store.log_event(
            user_id, doc_id, "doc", event, now_iso(), weight=weight[event],
            meta={"tags": tags, "qtype": "natural", "surface": "chat_final_feedback",
                  "rank": rank, "qid": qid},
        )
        out.append({"event_type": event, "doc_id": doc_id, "rank": rank})
    if out:
        print(f"[反馈] 已写入 {len(out)} 条事件："
              + "、".join(f"{x['event_type']}:{x['doc_id']}" for x in out))
    return out


def _client(cfg: Config, api_key: str | None, base_url: str | None):
    key_env = cfg.get("rag.api_key_env", "DEEPSEEK_API_KEY")
    key = api_key or os.environ.get(key_env) or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(f"未设置 {key_env}；可加 --dry-run 只看检索与 prompt")
    from openai import OpenAI
    import httpx

    proxy_env = any(os.environ.get(k) for k in
                    ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"))
    http_client = httpx.Client(trust_env=False) if not proxy_env else None
    return OpenAI(api_key=key, base_url=base_url or cfg.get("rag.base_url"), http_client=http_client)


def _complete(cfg: Config, system: str, user: str, api_key: str | None = None,
              base_url: str | None = None, llm_model: str | None = None) -> str:
    client = _client(cfg, api_key, base_url)
    resp = client.chat.completions.create(
        model=llm_model or cfg.get("rag.model", "deepseek-chat"),
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=float(cfg.get("rag.temperature", 0.2)),
    )
    return resp.choices[0].message.content or ""


def _llm(cfg: Config, prompt: str, api_key: str | None = None,
         base_url: str | None = None, llm_model: str | None = None) -> str:
    return _complete(cfg, SYSTEM_PROMPT, prompt, api_key, base_url, llm_model)


def _has_cjk(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


def _translate_query(cfg: Config, query: str, api_key: str | None = None,
                     base_url: str | None = None, llm_model: str | None = None) -> str:
    """MSE 语料是英文；中文问题先转英文再检索，回答仍可用中文。"""
    system = ("You translate Chinese math questions into concise English for retrieval. "
              "Keep LaTeX, formulas, numbers and symbols unchanged. Output only the English query.")
    return _complete(cfg, system, query, api_key, base_url, llm_model).strip()


def _print_retrieval(result) -> None:
    print(f"\n[检索] 候选池 {result.pool_size} 篇，GBDT 前 25：")
    for rank, doc_id in enumerate(result.gbdt_top25, 1):
        g = result.gbdt_scores.get(doc_id, float("nan"))
        b = result.bge_scores.get(doc_id)
        bs = f"{b:+.4f}" if b is not None else "—"
        print(f"  {rank:2d}. {doc_id}  GBDT={g:.4f}  BGE={bs}")
    if result.bge_order:
        print("\n[BGE 最终顺序] " + " > ".join(result.bge_order[:5]))


def _run_once(args, cfg: Config, ranker: FinalRanker, query: str, tags: list[str],
              qid: str, out_f, profile_cache: dict[str, DualProfile] | None = None) -> None:
    search_query = args.search_query or query
    if args.qid is None and args.search_query is None and _has_cjk(query):
        if args.translate or not args.dry_run:
            try:
                search_query = _translate_query(cfg, query, args.api_key, args.base_url, args.llm_model)
                print(f"\n[检索用英文] {search_query}")
            except Exception as exc:
                log.warning("中文问题转英文失败，直接用原问题检索：%s", exc)
        else:
            log.warning("中文问题未翻译；dry-run 下请加 --search-query 指定英文检索词，否则召回会很差")
    result = ranker.rank(search_query, tags, top_n=args.top_n, use_bge=not args.no_bge, qid=qid)
    if not result.items:
        print("检索为空。")
        return

    profile, _ = _profile_block(
        cfg, args.user_id, qid, query, tags,
        allow_onboard=not args.no_onboarding and (args.onboarding or sys.stdin.isatty()),
        cache=profile_cache,
    )
    context, order = build_context(result.items, int(cfg.get("rag.max_context_chars", 6000)))
    prompt = build_user_prompt(query, context=context, profile_block=profile)

    if args.dry_run:
        _print_retrieval(result)
        if profile:
            print("\n[画像]\n" + profile)
        print("\n[Prompt]\n" + prompt)
        answer = ""
    else:
        _print_retrieval(result)
        answer = _llm(cfg, prompt, args.api_key, args.base_url, args.llm_model)
        print("\n[回答]\n" + answer)
        cites = citation_support(answer, order, {d: t for d, t in result.items})
        bad = [c for c in cites if not c["supported"]]
        if bad:
            print(f"\n[引用粗检] {len(bad)}/{len(cites)} 条重叠不足，建议人工抽检。")

    feedback: list[dict] = []
    if args.user_id and not args.dry_run and not args.no_log_events:
        store = ProfileStore(cfg.path("profiles") / "profiles.sqlite")
        store.log_event(args.user_id, qid, "query", "ask", now_iso(),
                        meta={"tags": tags, "qtype": "natural", "surface": "chat_final"})
        feedback = _collect_feedback(
            cfg, result, args.user_id, tags, qid, query, _feedback_enabled(args)
        )
    if out_f:
        out_f.write(json.dumps({
            "qid": qid, "question": query, "tags": tags, "user_id": args.user_id,
            "search_query": search_query,
            "retrieved": order, "pool_size": result.pool_size,
            "gbdt_top25": result.gbdt_top25, "bge_order": result.bge_order[:args.top_n],
            "profile_block": profile, "profile_tokens": len(profile),
            "feedback": feedback,
            "prompt_version": PROMPT_VERSION, "prompt": prompt,
            "answer": answer,
        }, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--query", default=None)
    ap.add_argument("--qid", default=None)
    ap.add_argument("--search-query", default=None, help="手动指定英文检索词；默认直接用问题")
    ap.add_argument("--translate", action="store_true", help="中文问题强制先转英文再检索（默认非 dry-run 自动）")
    ap.add_argument("--tags", default=None, help="逗号分隔；用 qid 时自动取该题 tags")
    ap.add_argument("--user-id", default=None)
    ap.add_argument("--onboarding", action="store_true", help="首次使用强制填问卷（默认仅交互终端自动）")
    ap.add_argument("--no-onboarding", action="store_true", help="首次使用不填问卷，没有快照就跳过画像")
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--model", default="artifacts/final_29d_gbdt.pkl")
    ap.add_argument("--bge-model", default="diagnosis_out/models/bge_ft_mse")
    ap.add_argument("--api-key", default=None, help="不设环境变量时直接传 key")
    ap.add_argument("--base-url", default=None, help="OpenAI 兼容 base_url，默认读配置")
    ap.add_argument("--llm-model", default=None, help="对话模型名，默认读 rag.model")
    ap.add_argument("--no-bge", action="store_true", help="只用 GBDT 排序，便于快速调试")
    ap.add_argument("--dry-run", action="store_true", help="不调用大模型，只打印检索与 prompt")
    ap.add_argument("--feedback", action="store_true",
                    help="回答后提示 click/save/skip 反馈（默认交互终端自动开启）")
    ap.add_argument("--no-feedback", action="store_true",
                    help="不提示反馈，适合自动化/评测")
    ap.add_argument("--no-log-events", action="store_true",
                    help="不写 ask/click/save/skip 事件，适合只读评测")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None, help="可选：把每轮结果追加到 JSONL")
    args = ap.parse_args()

    cfg = Config.load(args.config, ROOT)
    ranker = FinalRanker(cfg, model_path=ROOT / args.model,
                         bge_model=str(ROOT / args.bge_model),
                         threads=args.threads, load_bge=not args.no_bge)

    base_tags = None
    if args.qid:
        query, tags = _load_query(args.qid)
        base_tags = tags
    elif args.query:
        query = args.query
        base_tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    else:
        query = None

    out_f = open(args.out, "a", encoding="utf-8") if args.out else None
    try:
        while True:
            if query is None:
                try:
                    query = input("\n问题（空行退出）> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not query:
                    break
                tags = base_tags or [t.strip() for t in (args.tags or "").split(",") if t.strip()]
                qid = "adhoc"
            else:
                tags, qid = base_tags or [], args.qid or "adhoc"

            _run_once(args, cfg, ranker, query, tags, qid, out_f, _PROFILE_CACHE)

            if args.query or args.qid:
                break
            query = None
    finally:
        if out_f:
            out_f.close()


if __name__ == "__main__":
    main()
