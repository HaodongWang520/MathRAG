"""步骤 27：稀疏 TF-IDF dense 通道的快速探针。

不开特征构建，只测三件事（100~300 条 test 查询足够定性）：
  1. dense(sparse tf-idf) 单路 R@10/100/1500；
  2. RRF 池在 dense 权重 0 / 0.3 下的 pool_recall；
  3. 加权融合（bm25 0.5 / dense w / concept 1.0）的 nDCG@10。

    python scripts/27_sparse_probe.py --n 200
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
OUT = ROOT / "diagnosis_out" / "sparse_probe"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rrf_pool(runs, weights, k=60, pool=1500):
    score: dict[str, float] = {}
    for name, run in runs.items():
        w = float(weights.get(name, 1.0))
        if not w:
            continue
        for i, (doc, _) in enumerate(run):
            score[doc] = score.get(doc, 0.0) + w / (k + i + 1)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:pool]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    depth = int(cfg.get("retrieve.depth", 4000))
    retriever = Retriever(cfg)
    log(f"dense backend = {retriever.dense.backend}")
    log(f"融合权重 = {retriever.weights}")

    q = pd.read_parquet(PROC / "queries_test.parquet")
    q = q.head(args.n)
    rows = []
    t0 = time.time()
    for row in q.itertuples(index=False):
        runs = retriever.search_components(row.text, _as_list(row.tags))
        gold = _as_list(row.gold)
        gset = set(gold)
        rec = {"qid": row.qid}
        for name, run in runs.items():
            ids = [d for d, _ in run]
            for k in (10, 100, 1500):
                rec[f"{name}_r{k}"] = 1.0 if gset & set(ids[:k]) else 0.0
        for tag, w in (("w0", {"bm25": 0.5, "dense": 0.0, "concept": 1.0}),
                       ("w03", {"bm25": 0.5, "dense": 0.3, "concept": 1.0}),
                       ("w07", {"bm25": 0.5, "dense": 0.7, "concept": 1.0})):
            pool = rrf_pool(runs, w)
            rec[f"pool_{tag}_1500"] = 1.0 if gset & set(pool) else 0.0
            rec[f"pool_{tag}_r10"] = 1.0 if gset & set(pool[:10]) else 0.0
            r = metrics_for_query(pool, gold, {d: 1.0 for d in gold}, [10])
            rec[f"pool_{tag}_ndcg10"] = r["ndcg@10"]
        rows.append(rec)
    log(f"{args.n} 条查询耗时 {time.time()-t0:.0f}s")

    df = pd.DataFrame(rows)
    res = {"n": args.n, "backend": retriever.dense.backend, "elapsed_s": round(time.time() - t0, 1)}
    for name in ("bm25", "dense", "concept"):
        res[f"{name}_R@10"] = round(float(df[f"{name}_r10"].mean()), 4)
        res[f"{name}_R@100"] = round(float(df[f"{name}_r100"].mean()), 4)
        res[f"{name}_R@1500"] = round(float(df[f"{name}_r1500"].mean()), 4)
    for tag in ("w0", "w03", "w07"):
        res[f"pool_recall_{tag}"] = round(float(df[f"pool_{tag}_1500"].mean()), 4)
        res[f"pool_R@10_{tag}"] = round(float(df[f"pool_{tag}_r10"].mean()), 4)
        res[f"pool_ndcg10_{tag}"] = round(float(df[f"pool_{tag}_ndcg10"].mean()), 4)

    json.dump(res, open(OUT / f"probe_n{args.n}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
