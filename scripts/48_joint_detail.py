"""Read cached joint-grid rank files and score a fixed config list on 2000 queries.

Metrics: pool recall, pool R@10, pool nDCG@10 (+ paired bootstrap vs current config).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path("data/processed/mse")
OUT = Path("diagnosis_out/pool_ablation")
RRF_K = 60
POOL = 1500
CACHE_N = 2000

CFGS = [
    ("current 0.5/0.3/1.0 +M0.3", 0.5, 1.0, 0.3),
    ("三路 0.5/0.3/1.0 无M", 0.5, 1.0, 0.0),
    ("三路 0.25/0.3/2.0 无M", 0.25, 2.0, 0.0),
    ("M1.0 c1.0", 0.5, 1.0, 1.0),
    ("M1.0 c1.5", 0.5, 1.5, 1.0),
    ("M1.0 c2.0", 0.5, 2.0, 1.0),
    ("M1.5 c1.0", 0.5, 1.0, 1.5),
    ("M1.5 c1.5", 0.5, 1.5, 1.5),
    ("M1.5 c2.0", 0.5, 2.0, 1.5),
    ("M2.0 c1.0", 0.5, 1.0, 2.0),
    ("M2.0 c1.5", 0.5, 1.5, 2.0),
    ("M2.0 c2.0", 0.5, 2.0, 2.0),
    ("b0.25 M1.5 c1.5", 0.25, 1.5, 1.5),
    ("b0.75 M1.5 c1.5", 0.75, 1.5, 1.5),
]


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def as_list(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [str(x) for x in v]
    return [str(v)]


def ndcg_at(ranked, gold, k):
    hit = 0.0
    for i, d in enumerate(ranked[:k]):
        if d in gold:
            hit = 1.0 / np.log2(i + 2)
            break
    return hit


def main():
    z = np.load(OUT / f"ranks_test_n{CACHE_N}.npz")
    runs = {k: z[k] for k in ("bm25", "dense", "concept")}
    mrows = np.load(OUT / f"minilm_rows_{CACHE_N}.npz")["rows"]

    q = pd.read_parquet(PROC / "queries_test.parquet").head(CACHE_N)
    golds = [as_list(g) for g in q["gold"]]
    doc_ids = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist()
    ids = np.array(doc_ids, dtype=object)

    res = []
    per_query = {}
    for name, wb, wc, wm in CFGS:
        rec, r10, nd = [], [], []
        t0 = time.time()
        for i in range(len(golds)):
            score = {}
            for arr, w in ((runs["bm25"][i], wb), (runs["dense"][i], 0.3), (runs["concept"][i], wc)):
                if not w:
                    continue
                for r, d in enumerate(arr):
                    if d < 0:
                        continue
                    score[d] = score.get(d, 0.0) + w / (RRF_K + r + 1)
            if wm:
                for r, d in enumerate(mrows[i][:1500]):
                    score[d] = score.get(d, 0.0) + wm / (RRF_K + r + 1)
            pool = [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:POOL]]
            pg = ids[pool]
            g = golds[i]
            gset = set(g)
            rec.append(1.0 if gset & set(pg.tolist()) else 0.0)
            r10.append(1.0 if gset & set(pg[:10].tolist()) else 0.0)
            nd.append(ndcg_at(pg.tolist(), gset, 10))
        per_query[name] = np.array(nd)
        res.append({"cfg": name, "bm25": wb, "concept": wc, "w_minilm": wm,
                    "pool_recall": round(float(np.mean(rec)), 4),
                    "pool_R@10": round(float(np.mean(r10)), 4),
                    "pool_ndcg@10": round(float(np.mean(nd)), 4),
                    "sec": round(time.time() - t0, 1)})
        log(f"{name}: {res[-1]}")

    base = per_query[CFGS[0][0]]
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(base), size=(2000, len(base)))
    boot_base = base[idx].mean(axis=1)
    for r in res:
        d = per_query[r["cfg"]] - base
        boot = d[idx].mean(axis=1)
        r["delta_ndcg_vs_current"] = round(float(d.mean()), 4)
        r["ci95"] = [round(float(np.percentile(boot, 2.5)), 4),
                     round(float(np.percentile(boot, 97.5)), 4)]

    df = pd.DataFrame(res).sort_values("pool_ndcg@10", ascending=False)
    print(df.to_string(index=False))
    json.dump({"n": CACHE_N, "cfg": CFGS, "rows": res,
               "note": "dense fixed 0.3; pool 1500; RRF k=60; test split"},
              open(OUT / "joint_weight_detail_n2000.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log("已写 pool_ablation/joint_weight_detail_n2000.json")


if __name__ == "__main__":
    main()
