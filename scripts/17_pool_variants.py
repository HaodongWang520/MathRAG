"""步骤 17：池构造对比（Step A + B）。

在同一批通道 run（bm25 / dense / concept 各 top-depth）上，比较不同候选池
构造方式的 pool_recall，不训练、不改索引：

    max         当前逻辑：每路 min-max 后取「各路最大归一化分数」降序
    unionK      每路 top-K 的并集，按 max-score 排序（池内优先，剩余按 max-score 补）
    conc1000_bm500   concept top-1000 ∪ bm25 top-500，按 max-score 排序
    rrf         加权 RRF（bm25 0.5 / concept 1.0 / dense 0），k=60

用法：
    python scripts/17_pool_variants.py --n 100          # 冒烟
    python scripts/17_pool_variants.py --n 0            # 全量 test（约 6 分钟）

产出：
    diagnosis_out/pool_variants/summary.json
    diagnosis_out/pool_variants/per_query.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.rerank import _normalize  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, save_json, set_seed  # noqa: E402

log = get_logger("17_pool")


def _tie(doc: str) -> str:
    """与 gold 无关的稳定 tie key，避免按 doc_id 排序时泄露“查询-金标同号”的位置。"""
    return hashlib.md5(doc.encode("utf-8")).hexdigest()[:12]


def build_orders(runs: dict[str, list[tuple[str, float]]], rrf_k: int = 60) -> dict[str, list[str]]:
    """返回每种池构造的完整候选顺序（长度 = 并集大小）。"""
    names = list(runs)
    norm = {n: _normalize(runs[n]) for n in names}
    maxscore: dict[str, float] = {}
    for n in names:
        for doc, s in norm[n].items():
            if s > maxscore.get(doc, -1.0):
                maxscore[doc] = s
    base = [d for d, _ in sorted(maxscore.items(), key=lambda kv: (-kv[1], _tie(kv[0])))]

    orders: dict[str, list[str]] = {"max": base}
    for k in (300, 500, 750, 1000):
        seen: set[str] = set()
        for n in names:
            for doc, _ in runs[n][:k]:
                if doc not in seen:
                    seen.add(doc)
        orders[f"union{k}"] = [d for d in base if d in seen] + [d for d in base if d not in seen]

    special: set[str] = set()
    for doc, _ in runs.get("concept", [])[:1000]:
        special.add(doc)
    for doc, _ in runs.get("bm25", [])[:500]:
        special.add(doc)
    orders["conc1000_bm500"] = [d for d in base if d in special] + [d for d in base if d not in special]

    w = {"bm25": 0.5, "concept": 1.0, "dense": 0.0}
    rrf: dict[str, float] = {}
    for n in names:
        for i, (doc, _) in enumerate(runs[n]):
            rrf[doc] = rrf.get(doc, 0.0) + w.get(n, 1.0) / (rrf_k + i + 1)
    rorder = [d for d, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], _tie(kv[0])))]
    orders["rrf"] = rorder + [d for d in base if d not in rrf]
    return orders


def rank_of(order: list[str], gold: set[str]) -> int | None:
    for i, doc in enumerate(order):
        if doc in gold:
            return i + 1
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=0, help="抽样查询数，0 = 全部")
    parser.add_argument("--depth", type=int, default=4000)
    parser.add_argument("--concept-depth", type=int, default=0, help="concept 通道单独深度，0 = 同 depth")
    parser.add_argument("--k", type=int, default=1500, help="目标池大小")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    if args.dataset:
        cfg.set("dataset.name", args.dataset)
    set_seed(args.seed)
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    queries = pd.read_parquet(processed / f"queries_{args.split}.parquet")
    if args.n and len(queries) > args.n:
        queries = queries.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    log.info("池构造对比：%d 条查询，depth=%d，目标池=%d", len(queries), args.depth, args.k)

    retriever = Retriever(cfg)
    retriever.depth = args.depth

    variants = ["max", "union300", "union500", "union750", "union1000", "conc1000_bm500", "rrf"]
    ranks: dict[str, list[int | None]] = {v: [] for v in variants}
    rows = []
    t0 = time.time()
    for qi, row in enumerate(queries.itertuples(index=False), 1):
        text = row.text
        tags = _as_list(row.tags) if hasattr(row, "tags") else []
        gold = set(_as_list(row.gold))
        bm_scores = retriever.bm25.score_all(text)
        c_depth = args.concept_depth or args.depth
        runs = {
            "bm25": retriever.bm25.topk(bm_scores, args.depth),
            "dense": retriever.dense.search(text, args.depth),
        }
        if retriever.extractor.concepts:
            runs["concept"] = retriever.concept.search(
                retriever.concept_weights(text, tags), c_depth, tiebreak=bm_scores
            )
        orders = build_orders(runs)
        rec = {"qid": str(row.qid), "qtype": str(getattr(row, "qtype", "unknown")),
               "r_bm25": 0, "r_dense": 0, "r_concept": 0}
        for name in ("bm25", "dense", "concept"):
            hit = next((i + 1 for i, (d, _) in enumerate(runs.get(name, [])) if d in gold), 0)
            rec[f"r_{name}"] = hit
        for v in variants:
            r = rank_of(orders[v], gold)
            ranks[v].append(r)
            rec[f"rank_{v}"] = r if r is not None else 0
        rows.append(rec)
        if qi % 200 == 0:
            log.info("已处理 %d/%d（%.0fs）", qi, len(queries), time.time() - t0)

    summary: dict[str, dict] = {}
    for v in variants:
        rs = ranks[v]
        found = [r for r in rs if r is not None]
        summary[v] = {
            "n": len(rs),
            "recall@%d" % args.k: float(np.mean([1.0 if (r is not None and r <= args.k) else 0.0 for r in rs])),
            "recall@3000": float(np.mean([1.0 if (r is not None and r <= 3000) else 0.0 for r in rs])),
            "recall@4000": float(np.mean([1.0 if (r is not None and r <= 4000) else 0.0 for r in rs])),
            "found": len(found),
            "median_rank_found": float(np.median(found)) if found else None,
        }

    # 分解：max 池的 gold 去向
    mr = ranks["max"]
    buckets = {
        "in_pool": sum(1 for r in mr if r is not None and r <= args.k),
        "size_k_3000": sum(1 for r in mr if r is not None and args.k < r <= 3000),
        "size_3000_4000": sum(1 for r in mr if r is not None and 3000 < r <= 4000),
        "rank_gt_4000": sum(1 for r in mr if r is not None and r > 4000),
        "missing": sum(1 for r in mr if r is None),
    }
    summary["_decomposition"] = buckets

    out_dir = Path(args.out) if args.out else ROOT / "diagnosis_out" / "pool_variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "summary.json", summary)
    pd.DataFrame(rows).to_csv(out_dir / "per_query.csv", index=False, encoding="utf-8-sig")

    print("\n| 池构造 | recall@%d | recall@3000 | recall@4000 | 中位名次 |" % args.k)
    print("|---|---|---|---|---|")
    for v in variants:
        s = summary[v]
        med = "-" if s["median_rank_found"] is None else f"{s['median_rank_found']:.0f}"
        print(f"| {v} | {s['recall@%d' % args.k]:.4f} | {s['recall@3000']:.4f} | {s['recall@4000']:.4f} | {med} |")
    print("\n分解（max 池）：", buckets)
    log.info("完成，用时 %.0fs -> %s", time.time() - t0, out_dir)


if __name__ == "__main__":
    main()
