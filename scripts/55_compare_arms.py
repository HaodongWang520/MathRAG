"""步骤 55：把各臂的逐查询结果对齐做配对 bootstrap（2000 次，seed 42）。

    python scripts/55_compare_arms.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "diagnosis_out"
ARMS = {
    # 名称: (csv 路径, ndcg 列)
    "baseline_zs": (OUT / "bge2000_base24" / "per_query_csv", "ndcg@10"),
    "baseline_ft": (OUT / "bge2000_base24_ft" / "per_query_csv", "ndcg@10"),
    "old29_zs": (OUT / "bge2000" / "per_query_2000.csv", "ndcg@10_bge"),
    "old29_ft": (OUT / "bge2000_old_ft" / "per_query_csv", "ndcg@10"),
    "nw29_zs": (OUT / "bge2000_nw_zs" / "per_query_csv", "ndcg@10"),
    "nw29_ft": (OUT / "bge2000_nw_ft" / "per_query_csv", "ndcg@10"),
}


def boot(diff: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    frames = {}
    for name, (path, col) in ARMS.items():
        df = pd.read_csv(path, usecols=["qid", col]).rename(columns={col: "ndcg"})
        frames[name] = df.set_index("qid")["ndcg"]
    qids = frames["nw29_ft"].index
    for k in frames:
        frames[k] = frames[k].reindex(qids)
    df = pd.DataFrame(frames)

    desc = df.describe().T[["count", "mean"]].rename(columns={"mean": "nDCG@10"})
    desc["nDCG@10"] = desc["nDCG@10"].round(4)
    print(desc.to_string())

    pairs = [("nw29_ft", "baseline_ft"), ("nw29_ft", "baseline_zs"), ("nw29_ft", "nw29_zs"),
             ("nw29_ft", "old29_ft"), ("nw29_ft", "old29_zs"),
             ("old29_ft", "baseline_ft"), ("nw29_zs", "old29_zs"), ("baseline_ft", "baseline_zs")]
    res = {"arms": {k: round(float(v), 4) for k, v in df.mean().items()}, "n": len(df)}
    for a, b in pairs:
        d, lo, hi = boot((df[a] - df[b]).to_numpy())
        res[f"{a} vs {b}"] = [round(d, 4), round(lo, 4), round(hi, 4)]
        print(f"{a:>12} vs {b:<12} Δ={d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)

    # 与旧口径逐查询对比：旧 final(0.8444) 是同一批查询
    json.dump(res, open(OUT / "pool_ablation" / "arm_compare_2000.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("已写 pool_ablation/arm_compare_2000.json")


if __name__ == "__main__":
    main()
