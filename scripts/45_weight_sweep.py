"""步骤 45：三路融合权重的二维敏感度扫描（一次检索，离线网格）。

对每条查询只检索一次（bm25 / dense=稀疏 TF-IDF / concept 三路 depth=4000），
然后对每个权重组合线上算加权 RRF 池（1500）与融合排序质量，回答
"0.5 / 0.3 / 1.0 是不是最优、偏离会掉多少"。

    python scripts/45_weight_sweep.py --n 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
POOL, RRF_K = 1500, 60

BM25_GRID = [0.25, 0.5, 0.75, 1.0]
CONCEPT_GRID = [0.5, 1.0, 1.5, 2.0]
DENSE_FIX = 0.3


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--split", default="test")
    ap.add_argument("--bm25", default="", help="逗号分隔的 bm25 权重，覆盖默认网格")
    ap.add_argument("--concept", default="", help="逗号分隔的 concept 权重")
    ap.add_argument("--dense", default=str(DENSE_FIX))
    args = ap.parse_args()

    bm25_grid = [float(x) for x in args.bm25.split(",")] if args.bm25 else BM25_GRID
    concept_grid = [float(x) for x in args.concept.split(",")] if args.concept else CONCEPT_GRID
    dense_fix = float(args.dense)

    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    retriever = Retriever(cfg)
    log(f"dense backend = {retriever.dense.backend}  weights = {retriever.weights}")

    q = pd.read_parquet(PROC / f"queries_{args.split}.parquet").head(args.n)
    combos = [(b, dense_fix, c) for b in bm25_grid for c in concept_grid]
    acc = {cb: {"recall": [], "ndcg": [], "recall10": []} for cb in combos}
    cur = (0.5, 0.3, 1.0)
    t0 = time.time()

    for it, row in enumerate(q.itertuples(index=False)):
        runs = retriever.search_components(row.text, _as_list(row.tags))
        gold = set(_as_list(row.gold))
        ranks: dict[str, list[str]] = {}
        for name in ("bm25", "dense", "concept"):
            run = runs.get(name) or []
            ranks[name] = [d for d, _ in run]
        for cb in combos:
            wb, wd, wc = cb
            score: dict[str, float] = {}
            for name, w in (("bm25", wb), ("dense", wd), ("concept", wc)):
                if not w:
                    continue
                for i, d in enumerate(ranks[name]):
                    score[d] = score.get(d, 0.0) + w / (RRF_K + i + 1)
            fused = [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])]
            pool = fused[:POOL]
            acc[cb]["recall"].append(1.0 if gold & set(pool) else 0.0)
            acc[cb]["recall10"].append(1.0 if gold & set(pool[:10]) else 0.0)
            r = metrics_for_query(pool, list(gold), {d: 1.0 for d in gold}, [10])
            acc[cb]["ndcg"].append(r["ndcg@10"])
        if it % 500 == 0:
            log(f"  {it}/{len(q)} {time.time()-t0:.0f}s")

    rows = []
    for cb, v in acc.items():
        rows.append({"bm25": cb[0], "dense": cb[1], "concept": cb[2],
                     "pool_recall": round(float(np.mean(v["recall"])), 4),
                     "pool_R@10": round(float(np.mean(v["recall10"])), 4),
                     "pool_ndcg@10": round(float(np.mean(v["ndcg"])), 4),
                     "is_current": cb == cur})
    df = pd.DataFrame(rows).sort_values("pool_recall", ascending=False)
    print(df.to_string(index=False))
    best_rec = df.iloc[0]
    best_nd = df.sort_values("pool_ndcg@10", ascending=False).iloc[0]
    res = {"n": len(q), "split": args.split, "backend": retriever.dense.backend,
           "elapsed_s": round(time.time() - t0, 1), "rows": rows,
           "best_by_recall": best_rec.to_dict(), "best_by_ndcg": best_nd.to_dict()}
    json.dump(res, open(OUT / f"weight_sweep_n{len(q)}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log(f"已写 pool_ablation/weight_sweep_n{len(q)}.json")


if __name__ == "__main__":
    main()
