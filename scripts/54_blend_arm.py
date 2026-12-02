"""步骤 54：任意臂的 GBDT×BGE 分数融合扫描（复用 53 存下的 BGE 分数）。

    python scripts/54_blend_arm.py --arm bge2000_nw_ft \
        --dev-cache nw_dev_f26_minilm_g --test-cache nw_test_f26_minilm_g --tag nw_ft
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

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
COLS = [0, 1, 3]
KMAX = 25
WS = (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0, 6.0)


def load(tag: str):
    obj = joblib.load(CACHE / f"{tag}.joblib")
    if len(obj) == 4:
        X, y, meta, G = obj
        return np.hstack([X, G[:, COLS]]).astype(np.float32), y, meta
    return obj


def zrows(m):
    return (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dev-cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("c26", str(ROOT / "scripts" / "26_cascade_k_sweep.py"))
    c26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c26)

    arm_dir = ROOT / "diagnosis_out" / args.arm
    z = np.load(arm_dir / f"bge_scores_2000x{KMAX}.npz", allow_pickle=True)
    sc = z["scores"].reshape(-1, KMAX)
    qids = z["qids"].tolist()

    Xd, yd, md = load(args.dev_cache)
    Xt, yt, mt = load(args.test_cache)
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    del Xd, Xt, yd, yt, g

    tops, G = [], []
    for i in range(len(mt)):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])[:KMAX]
        tops.append([mt[i]["ids"][j] for j in o])
        G.append(gs[s:e][o])
    idx = {m["qid"]: i for i, m in enumerate(mt)}
    order = [idx[q] for q in qids]
    tops = [tops[i] for i in order]
    G = np.array([G[i] for i in order], dtype=np.float64)
    metas = [mt[i] for i in order]

    def ndcg_of(orders):
        vals = []
        for o, t, m in zip(orders, tops, metas):
            gold = set(m["gold"])
            vals.append(metrics_for_query([t[j] for j in o], list(gold),
                                          {d: 1.0 for d in gold}, [10])["ndcg@10"])
        return float(np.mean(vals)), vals

    Rb, Gz = zrows(sc), zrows(G)
    res = {}
    pure_bge_orders = [list(np.argsort(-sc[i])) for i in range(len(metas))]
    nd_b, bge_vals = ndcg_of(pure_bge_orders)
    res["pure_bge"] = round(nd_b, 4)
    print(f"纯 BGE K25   nDCG@10={nd_b:.4f}", flush=True)
    best_w, best_nd, best_vals = None, -1, None
    for w in WS:
        blend = Gz + w * Rb if w else Gz
        orders = [list(np.argsort(-blend[i])) for i in range(len(metas))]
        nd, vals = ndcg_of(orders)
        d, lo, hi = paired_bootstrap(vals, bge_vals, n_boot=2000, seed=42)
        res[f"w={w}"] = {"ndcg": round(nd, 4), "delta": [round(d, 4), round(lo, 4), round(hi, 4)]}
        print(f"w={w:<5} nDCG@10={nd:.4f}  Δ vs 纯BGE {d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)
        if nd > best_nd:
            best_w, best_nd, best_vals = w, nd, vals
    res["best"] = {"w": best_w, "ndcg": round(best_nd, 4)}
    json.dump(res, open(OUT / f"blend_{args.tag}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"最优 w={best_w} nDCG@10={best_nd:.4f} -> pool_ablation/blend_{args.tag}.json")


if __name__ == "__main__":
    main()
