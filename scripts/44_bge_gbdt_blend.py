"""步骤 44：GBDT 分数与 BGE 分数的离线融合（零 BGE 成本，用已有 5 万分数）。

对每查询的 25 个候选做簇内 z-norm，按 w 混合，扫描 w，配对 bootstrap 对比纯 BGE。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
B20 = ROOT / "diagnosis_out" / "bge2000"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
KMAX = 25
COLS = [0, 1, 3]


def load(split):
    X, y, meta, G = joblib.load(CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g.joblib")
    return np.hstack([X, G[:, COLS]]).astype(np.float32), y, meta


def zrows(m: np.ndarray) -> np.ndarray:
    mu = m.mean(axis=1, keepdims=True)
    sd = m.std(axis=1, keepdims=True) + 1e-9
    return (m - mu) / sd


def ndcg(orders, tops, metas):
    vals = []
    for o, t, m in zip(orders, tops, metas):
        gold = set(m["gold"])
        r = metrics_for_query([t[j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
        vals.append(r["ndcg@10"])
    return float(np.mean(vals)), vals


def main() -> None:
    torch.set_num_threads(6)
    spec = importlib.util.spec_from_file_location("c26", str(ROOT / "scripts" / "26_cascade_k_sweep.py"))
    c26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c26)

    Xd, yd, md = load("dev")
    Xt, yt, mt = load("test")
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    del Xd, Xt, yd, yt, g
    ot = c26.offs(mt)
    tops, G = [], []
    for i in range(len(mt)):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])[:KMAX]
        tops.append([mt[i]["ids"][j] for j in o])
        G.append(gs[s:e][o])

    z = np.load(B20 / "bge_scores_2000x25.npz", allow_pickle=True)
    qids = z["qids"].tolist()
    sc = z["scores"].reshape(len(qids), KMAX)
    idx = {m["qid"]: i for i, m in enumerate(mt)}
    order = [idx[q] for q in qids]
    tops = [tops[i] for i in order]
    G = np.array([G[i] for i in order])
    metas = [mt[i] for i in order]

    # 一致性校验：qids 顺序必须与 test meta 顺序一致
    same = sum(1 for q, m in zip(qids, metas) if q == m["qid"])
    print(f"qid 顺序一致数：{same}/{len(metas)}")

    cache_in = OUT / "blend_inputs.npz"
    np.savez(cache_in, G=G, sc=sc, qids=np.array(qids, dtype=object),
             tops=np.array([np.array(t, dtype=object) for t in tops], dtype=object))

    Rb, Gz = zrows(sc), zrows(G)
    res = {}
    pure_bge_orders = [list(np.argsort(-sc[i])) for i in range(len(metas))]
    nd_b, bge_vals = ndcg(pure_bge_orders, tops, metas)
    res["pure_bge"] = nd_b
    print(f"纯 BGE K25            nDCG@10={nd_b:.4f}")
    for w in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        blend = Gz + w * Rb
        orders = [list(np.argsort(-blend[i])) for i in range(len(metas))]
        nd, vals = ndcg(orders, tops, metas)
        res[str(w)] = nd
        d, lo, hi = paired_bootstrap(vals, bge_vals, n_boot=2000, seed=42)
        res[str(w) + "_delta_vs_bge"] = [d, lo, hi]
        tag = "纯 GBDT" if w == 0 else f"GBDT + {w}BGE"
        print(f"w={w:<5} {tag:<14} nDCG@10={nd:.4f}  Δ vs 纯BGE {d:+.4f} [{lo:+.4f},{hi:+.4f}]")

    json.dump(res, open(OUT / "bge_gbdt_blend.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 pool_ablation/bge_gbdt_blend.json")


if __name__ == "__main__":
    main()
