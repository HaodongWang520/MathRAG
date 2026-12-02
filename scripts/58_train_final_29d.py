"""训练最终 29 维 GBDT（dev = nw_dev_f26_minilm_g.joblib）。

    python scripts/58_train_final_29d.py
    python scripts/58_train_final_29d.py --out artifacts/final_29d_gbdt.pkl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from mathrag.evaluate import metrics_for_query  # noqa: E402
from mathrag.final_retrieval import FEATURES29, POOL_WEIGHTS, W_MINI, KMAX  # noqa: E402


def load(tag: str):
    obj = joblib.load(ROOT / "diagnosis_out" / "cache" / f"{tag}.joblib")
    X, y, meta, G = obj
    return np.hstack([X, G[:, [0, 1, 3]]]).astype(np.float32), y, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-cache", default="nw_dev_f26_minilm_g")
    ap.add_argument("--test-cache", default="nw_test_f26_minilm_g")
    ap.add_argument("--out", default="artifacts/final_29d_gbdt.pkl")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "c26", str(ROOT / "scripts" / "26_cascade_k_sweep.py"))
    c26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c26)

    Xd, yd, md = load(args.dev_cache)
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    log = lambda m: print(f"[train] {m}", flush=True)
    log(f"dev={Xd.shape[0]} 候选 / {len(md)} 查询; 29 维")
    log(f"树数={getattr(g, 'n_iter_', '?')}")

    # dev 自检
    gs = g.predict_proba(Xd)[:, 1]
    o = c26.offs(md)
    vals = []
    for i, m in enumerate(md):
        s, e = o[i], o[i + 1]
        vals.append(metrics_for_query(
            [m["ids"][j] for j in np.argsort(-gs[s:e])], list(set(m["gold"])),
            {d: 1.0 for d in set(m["gold"])}, [10])["ndcg@10"])
    log(f"dev nDCG@10={np.mean(vals):.4f}")

    # test 自检
    Xt, yt, mt = load(args.test_cache)
    gst = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    vals_t, ceil25 = [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        vals_t.append(metrics_for_query(
            [m["ids"][j] for j in np.argsort(-gst[s:e])], list(set(m["gold"])),
            {d: 1.0 for d in set(m["gold"])}, [10])["ndcg@10"])
        ceil25.append(1.0 if set(m["gold"]) & set(
            [m["ids"][j] for j in np.argsort(-gst[s:e])[:KMAX]]) else 0.0)
    log(f"test nDCG@10={np.mean(vals_t):.4f}  GBDT@25 覆盖={np.mean(ceil25):.4f}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": g,
        "features": FEATURES29,
        "pool_weights": dict(POOL_WEIGHTS),
        "w_minilm": W_MINI,
        "kmax": KMAX,
        "pool": 1500,
        "dev_cache": args.dev_cache,
        "test_cache": args.test_cache,
        "test_gbdt_ndcg10": float(np.mean(vals_t)),
        "test_gbdt_top25_cover": float(np.mean(ceil25)),
    }, out)
    log(f"已保存 {out}")

    json.dump({
        "features": len(FEATURES29), "dev_ndcg10": float(np.mean(vals)),
        "test_ndcg10": float(np.mean(vals_t)),
        "test_top25_cover": float(np.mean(ceil25)),
        "pool_weights": POOL_WEIGHTS, "w_minilm": W_MINI,
    }, open(out.with_suffix(".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
