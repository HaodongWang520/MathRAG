"""步骤 23：用 MiniLM 句向量替换 LSA，测它对"原模式"的实际影响。

只做测量，不改默认索引：
1. 用 all-MiniLM-L6-v2（本地缓存）编码 300k 文档与 test 查询；
2. 算 dense 单路 nDCG@10 / R@100 / MRR，与现有 LSA（0.0229 / 0.0960）对比；
3. 把 MiniLM dense 接进 RRF 池（dense 权重 0/0.2/0.5/1.0），看 pool_recall 与 hybrid 检索 nDCG 的变化；
4. 统计"dense 独有命中"（BM25 top-10 没有、dense top-10 有）。

    python scripts/23_dense_minilm.py --limit-docs 5000   # 冒烟
    python scripts/23_dense_minilm.py                     # 全量
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PYLIBS = ROOT / "diagnosis_out" / "pylibs"
if PYLIBS.exists():
    sys.path.insert(0, str(PYLIBS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import aggregate, metrics_for_query  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, save_json  # noqa: E402

log = get_logger("23_dense_minilm")
MODEL_DIR = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"


def _load_model():
    from transformers import AutoModel, AutoTokenizer

    snap = sorted(MODEL_DIR.iterdir())[0]
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    model = AutoModel.from_pretrained(str(snap), local_files_only=True).eval()
    return tok, model


def encode(texts: list[str], tok, model, batch_size: int, max_length: int,
           int8: bool = True, sort_batches: bool = True) -> np.ndarray:
    if int8:
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    # 按 token 长度分桶，减少 padding 浪费
    order = np.arange(len(texts))
    if sort_batches:
        lens = [len(x) for x in tok(texts, truncation=True, max_length=max_length,
                                    add_special_tokens=False)["input_ids"]]
        order = np.argsort(np.asarray(lens))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch = [texts[i] for i in idx]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            out[idx] = emb.numpy()
            if (start // batch_size) % 100 == 0:
                done = start + len(batch)
                rate = done / max(1e-6, time.time() - t0)
                log.info("编码 %d/%d（%.0f 条/秒，剩 %.0fs）", done, len(texts), rate,
                         (len(texts) - done) / max(rate, 1e-6))
    return out


def _dense_metrics(E: np.ndarray, Q: np.ndarray, queries: pd.DataFrame, out_dir: Path) -> dict:
    rows = []
    topk = 100
    for i, (_, row) in enumerate(queries.iterrows()):
        scores = E @ Q[i]
        if topk < len(scores):
            cand = np.argpartition(-scores, topk)[:topk]
            order = cand[np.argsort(-scores[cand])]
        else:
            order = np.argsort(-scores)
        ranked = [row_ids[j] for j in order]
        gold = _as_list(row["gold"])
        grades_list = _as_list(row["gold_grades"]) if "gold_grades" in row else [1.0] * len(gold)
        grades = {d: float(g) for d, g in zip(gold, grades_list)}
        m = metrics_for_query(ranked, gold, grades, [10, 100])
        m["qid"] = str(row["qid"])
        m["qtype"] = str(row.get("qtype", "unknown"))
        rows.append(m)
    agg = aggregate(rows, ["ndcg@10", "recall@100", "mrr@10"])
    save_json(out_dir / "dense_minilm.json", {"metrics": agg, "per_query": rows})
    return agg


row_ids: list[str] = []


def main() -> None:
    global row_ids
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--limit-docs", type=int, default=0)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--no-int8", action="store_true")
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--out", default="diagnosis_out/minilm")
    args = parser.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(args.config, ROOT)
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")

    tok, model = _load_model()
    log.info("MiniLM 参数 %.1fM，hidden=%d", sum(p.numel() for p in model.parameters()) / 1e6,
             model.config.hidden_size)

    docs = pd.read_parquet(processed / "docs.parquet", columns=["doc_id", "text"])
    if args.limit_docs:
        docs = docs.iloc[: args.limit_docs]
    row_ids = docs["doc_id"].tolist()
    dpath = out_dir / f"docs_{len(docs)}.npy"
    if dpath.exists():
        E = np.load(dpath)
        log.info("加载已编码文档 %s", dpath)
    else:
        E = encode(docs["text"].astype(str).tolist(), tok, model, args.batch, args.max_length,
                   int8=not args.no_int8)
        np.save(dpath, E)
        log.info("文档向量已保存 %s", dpath)

    queries = pd.read_parquet(processed / "queries_test.parquet")
    if args.max_queries:
        queries = queries.iloc[: args.max_queries]
    qpath = out_dir / f"queries_{len(queries)}.npy"
    if qpath.exists():
        Q = np.load(qpath)
    else:
        Q = encode(queries["text"].astype(str).tolist(), tok, model, args.batch, args.max_length,
                   int8=not args.no_int8)
        np.save(qpath, Q)

    agg = _dense_metrics(E, Q, queries, out_dir)
    log.info("MiniLM dense: nDCG@10=%.4f R@100=%.4f MRR=%.4f",
             agg["ndcg@10"]["mean"], agg["recall@100"]["mean"], agg["mrr@10"]["mean"])

    # 接进 RRF 池：需要 bm25 / concept 的 run
    retriever = Retriever(cfg)
    weights_list = [0.0, 0.2, 0.5, 1.0]
    pool_stats = {w: {"pool_hit": 0, "n": 0} for w in weights_list}
    dense_only_hit = 0
    bm25_only_hit = 0
    for i, (_, row) in enumerate(queries.iterrows()):
        text = row["text"]
        tags = _as_list(row["tags"])
        gold = _as_list(row["gold"])
        bm25_scores = retriever.bm25.score_all(text)
        bm25_run = retriever.bm25.topk(bm25_scores, retriever.depth)
        concept_run = retriever.concept.search(
            retriever.concept_weights(text, tags, expand=False), retriever.depth, tiebreak=bm25_scores
        )
        scores = E @ Q[i]
        top = min(retriever.depth, len(scores))
        cand = np.argpartition(-scores, top - 1)[:top]
        order = cand[np.argsort(-scores[cand])]
        dense_run = [(row_ids[j], float(scores[j])) for j in order]

        bm25_top = {d for d, _ in bm25_run[:10]}
        dense_top = {d for d, _ in dense_run[:10]}
        if set(gold) & dense_top and not (set(gold) & bm25_top):
            dense_only_hit += 1
        if set(gold) & bm25_top and not (set(gold) & dense_top):
            bm25_only_hit += 1

        for w in weights_list:
            rrf: dict[str, float] = {}
            for run, weight in ((bm25_run, 0.5), (concept_run, 1.0), (dense_run, w)):
                for rank, (doc, _) in enumerate(run):
                    rrf[doc] = rrf.get(doc, 0.0) + weight / (60 + rank + 1)
            pool_n = int(cfg.get("rerank.pool", 1500))
            pool = [d for d, _ in sorted(rrf.items(), key=lambda kv: -kv[1])[:pool_n]]
            pool_stats[w]["n"] += 1
            pool_stats[w]["pool_hit"] += int(bool(set(gold) & set(pool)))
        if (i + 1) % 250 == 0:
            log.info("池评估 %d/%d", i + 1, len(queries))

    table = {w: round(v["pool_hit"] / max(1, v["n"]), 4) for w, v in pool_stats.items()}
    log.info("pool_recall by dense weight: %s", table)
    log.info("dense 独有命中@10: %d；bm25 独有命中@10: %d", dense_only_hit, bm25_only_hit)
    save_json(out_dir / "summary.json", {
        "dense_metrics": agg,
        "pool_recall_by_dense_weight": table,
        "dense_only_hit10": dense_only_hit,
        "bm25_only_hit10": bm25_only_hit,
        "n_queries": len(queries),
        "n_docs": len(docs),
        "max_length": args.max_length,
    })


if __name__ == "__main__":
    main()
