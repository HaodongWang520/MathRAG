"""步骤 35e：minilm 26 维臂在 300 查询锚点上的「仅 GBDT」成绩（与 BGE 数字同口径）。

    python scripts/35e_anchor_f26.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(suffix: str, c26, anchor):
    Xd, yd, md = joblib.load(CACHE / f"dev_d4000_p1500_n0_rrf_bm25_sparse_f{suffix}.joblib")
    Xt, yt, mt = joblib.load(CACHE / f"test_d4000_p1500_n0_rrf_bm25_sparse_f{suffix}.joblib")
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    idx = {m["qid"]: i for i, m in enumerate(mt)}
    ot = c26.offs(mt)
    rows, all_rows = [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        gold = set(m["gold"])
        r = metrics_for_query([m["ids"][j] for j in np.argsort(-gs[s:e])], list(gold),
                              {d: 1.0 for d in gold}, [10])
        r["qid"] = m["qid"]
        all_rows.append(r)
    for q in anchor:
        i = idx[q]
        s, e = ot[i], ot[i + 1]
        m = mt[i]
        gold = set(m["gold"])
        r = metrics_for_query([m["ids"][j] for j in np.argsort(-gs[s:e])], list(gold),
                              {d: 1.0 for d in gold}, [10])
        r["qid"] = q
        rows.append(r)
    agg_a = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    agg_2k = {k: float(np.mean([r[k] for r in all_rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    return agg_a, agg_2k, {r["qid"]: r["ndcg@10"] for r in rows}


def main() -> None:
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    anchor = np.load(ROOT / "diagnosis_out" / "cascade_sparse" / "bge_top25_n300_sparse.npz",
                     allow_pickle=True)["qids"].tolist()
    res = {}
    ref = None
    for suffix, name in (("24", "base24"), ("24_minilm", "minilm24_pool"), ("26_minilm", "minilm26")):
        agg_a, agg_2k, rows = run(suffix, c26, anchor)
        res[name] = {"anchor300": agg_a, "all2000": agg_2k}
        log(f"{name}: 300 锚点 {agg_a}  |  2000 {agg_2k}")
        if ref is None:
            ref = rows
        elif name != "base24":
            d, lo, hi = paired_bootstrap([rows[q] for q in anchor], [ref[q] for q in anchor],
                                        n_boot=2000, seed=42)
            res[f"diff_anchor_{name}_vs_base24"] = {"diff": round(float(d), 4),
                                                    "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
            log(f"  300 锚点 {name} - base24 = {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
        del agg_a, rows
    json.dump(res, open(OUT / "anchor_f26.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
