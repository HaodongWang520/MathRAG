"""步骤 35b：两臂候选池的查询级差异诊断（只读 meta，不重算特征）。

    python scripts/35b_pool_diag.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"


def meta_only(path: Path):
    X, y, meta = joblib.load(path)
    del X, y
    return {m["qid"]: m for m in meta}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = meta_only(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    res = {"n_base": len(base)}
    for arm in ("comm", "minilm"):
        m = meta_only(CACHE / f"test_d4000_p1500_n0_rrf_bm25_sparse_f24_{arm}.joblib")
        ids = sorted(set(base) & set(m))
        found_b = {q: bool(set(base[q]["gold"]) & set(base[q]["ids"])) for q in ids}
        found_a = {q: bool(set(m[q]["gold"]) & set(m[q]["ids"])) for q in ids}
        rec_b = np.mean([found_b[q] for q in ids])
        rec_a = np.mean([found_a[q] for q in ids])
        gain = [q for q in ids if found_a[q] and not found_b[q]]
        loss = [q for q in ids if found_b[q] and not found_a[q]]
        kept = sum(len(set(m[q]["ids"]) & set(base[q]["ids"])) / max(1, len(m[q]["ids"])) for q in ids) / len(ids)
        res[arm] = {
            "n": len(ids),
            "pool_recall_base": round(float(rec_b), 4),
            "pool_recall_arm": round(float(rec_a), 4),
            "queries_rescued": len(gain),
            "queries_lost": len(loss),
            "mean_pool_keep_ratio_vs_base": round(float(kept), 4),
            "median_pool_size": int(np.median([len(m[q]["ids"]) for q in ids])),
        }
        print(f"{arm}: 召回 {rec_b:.4f} -> {rec_a:.4f}  找回 {len(gain)} 丢失 {len(loss)} "
              f"池保留率 {kept:.3f} 池中位 {res[arm]['median_pool_size']}")
    json.dump(res, open(OUT / "pool_diag.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
