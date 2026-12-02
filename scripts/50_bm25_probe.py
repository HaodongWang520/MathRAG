"""Two-point probe: does zeroing bm25 in the pool RRF hurt once MiniLM is at 2.0?"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path("data/processed/mse")
OUT = Path("diagnosis_out/pool_ablation")
RRF_K, POOL, N = 60, 1500, 2000
CFGS = [
    ("b0.10 c1.5 M2.0", 0.10, 1.5, 2.0),
    ("b0.00 c1.5 M2.5", 0.00, 1.5, 2.5),
    ("b0.00 c1.5 M3.0", 0.00, 1.5, 3.0),
    ("b0.00 c1.5 M4.0", 0.00, 1.5, 4.0),
]


def as_list(v):
    return [str(x) for x in v] if isinstance(v, (list, tuple, np.ndarray)) else [str(v)]


def ndcg_at(ranked, gold, k):
    for i, d in enumerate(ranked[:k]):
        if d in gold:
            return 1.0 / np.log2(i + 2)
    return 0.0


z = np.load(OUT / f"ranks_test_n{N}.npz")
runs = {k: z[k] for k in ("bm25", "dense", "concept")}
mrows = np.load(OUT / f"minilm_rows_{N}.npz")["rows"]
golds = [as_list(g) for g in pd.read_parquet(PROC / "queries_test.parquet").head(N)["gold"]]
ids = np.array(pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist(), dtype=object)

res, perq = [], {}
for name, wb, wc, wm in CFGS:
    rec, r10, nd = [], [], []
    for i in range(N):
        score = {}
        for arr, w in ((runs["bm25"][i], wb), (runs["dense"][i], 0.3), (runs["concept"][i], wc)):
            if not w:
                continue
            for r, d in enumerate(arr):
                if d < 0:
                    continue
                score[d] = score.get(d, 0.0) + w / (RRF_K + r + 1)
        for r, d in enumerate(mrows[i][:1500]):
            score[d] = score.get(d, 0.0) + wm / (RRF_K + r + 1)
        pool = ids[[d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:POOL]]].tolist()
        g = set(golds[i])
        rec.append(1.0 if g & set(pool) else 0.0)
        r10.append(1.0 if g & set(pool[:10]) else 0.0)
        nd.append(ndcg_at(pool, g, 10))
    perq[name] = np.array(nd)
    res.append({"cfg": name, "bm25": wb, "concept": wc, "w_minilm": wm,
                "pool_recall": round(float(np.mean(rec)), 4),
                "pool_R@10": round(float(np.mean(r10)), 4),
                "pool_ndcg@10": round(float(np.mean(nd)), 4)})
    print(time.strftime("[%H:%M:%S]"), res[-1], flush=True)

base = perq[CFGS[0][0]]
rng = np.random.default_rng(42)
idx = rng.integers(0, N, size=(2000, N))
for r in res:
    d = perq[r["cfg"]] - base
    boot = d[idx].mean(axis=1)
    r["delta_vs_b0.10c1.5M2.0"] = round(float(d.mean()), 4)
    r["ci95"] = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
print(pd.DataFrame(res).to_string(index=False))
json.dump({"n": N, "rows": res}, open(OUT / "joint_weight_bm25_probe.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
