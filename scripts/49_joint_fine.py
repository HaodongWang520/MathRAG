"""Fine joint grid around the pool-level optimum (bm25 / concept / w_minilm)."""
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
    ("b0.25 c1.5 M1.5", 0.25, 1.5, 1.5),
    ("b0.10 c1.5 M1.5", 0.10, 1.5, 1.5),
    ("b0.35 c1.5 M1.5", 0.35, 1.5, 1.5),
    ("b0.50 c1.5 M1.5", 0.50, 1.5, 1.5),
    ("b0.25 c1.5 M1.75", 0.25, 1.5, 1.75),
    ("b0.25 c1.5 M2.0", 0.25, 1.5, 2.0),
    ("b0.25 c1.5 M1.25", 0.25, 1.5, 1.25),
    ("b0.25 c1.25 M1.5", 0.25, 1.25, 1.5),
    ("b0.25 c1.75 M1.5", 0.25, 1.75, 1.5),
    ("b0.30 c1.5 M1.5", 0.30, 1.5, 1.5),
]


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def as_list(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [str(x) for x in v]
    return [str(v)]


def ndcg_at(ranked, gold, k):
    for i, d in enumerate(ranked[:k]):
        if d in gold:
            return 1.0 / np.log2(i + 2)
    return 0.0


def main():
    z = np.load(OUT / f"ranks_test_n{CACHE_N}.npz")
    runs = {k: z[k] for k in ("bm25", "dense", "concept")}
    mrows = np.load(OUT / f"minilm_rows_{CACHE_N}.npz")["rows"]
    q = pd.read_parquet(PROC / "queries_test.parquet").head(CACHE_N)
    golds = [as_list(g) for g in q["gold"]]
    ids = np.array(pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist(),
                   dtype=object)

    res, per_query = [], {}
    for name, wb, wc, wm in CFGS:
        rec, r10, nd = [], [], []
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
            pool = ids[[d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:POOL]]].tolist()
            g = set(golds[i])
            rec.append(1.0 if g & set(pool) else 0.0)
            r10.append(1.0 if g & set(pool[:10]) else 0.0)
            nd.append(ndcg_at(pool, g, 10))
        per_query[name] = np.array(nd)
        res.append({"cfg": name, "bm25": wb, "concept": wc, "w_minilm": wm,
                    "pool_recall": round(float(np.mean(rec)), 4),
                    "pool_R@10": round(float(np.mean(r10)), 4),
                    "pool_ndcg@10": round(float(np.mean(nd)), 4)})
        log(res[-1])

    base = per_query[CFGS[0][0]]
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(base), size=(2000, len(base)))
    for r in res:
        d = per_query[r["cfg"]] - base
        boot = d[idx].mean(axis=1)
        r["delta_vs_b0.25c1.5M1.5"] = round(float(d.mean()), 4)
        r["ci95"] = [round(float(np.percentile(boot, 2.5)), 4),
                     round(float(np.percentile(boot, 97.5)), 4)]

    df = pd.DataFrame(res).sort_values("pool_ndcg@10", ascending=False)
    print(df.to_string(index=False))
    json.dump({"n": CACHE_N, "rows": res}, open(OUT / "joint_weight_fine_n2000.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log("已写 pool_ablation/joint_weight_fine_n2000.json")


if __name__ == "__main__":
    main()
