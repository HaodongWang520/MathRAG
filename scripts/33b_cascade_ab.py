"""步骤 33b：两条臂的端到端配对显著性（复用已缓存 BGE 分数，不重算）。

臂 A：24 维 GBDT 粗排前 25 → BGE（分数缓存 diagnosis_out/cascade_sparse/bge_top25_n300_sparse.npz）
臂 B：24 维 + 2 概念图特征 → BGE（分数缓存 diagnosis_out/graph_feat/bge_top25_n300_graph.npz）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
SEED = 42
KMAX = 25
KS = [10, 15, 20, 25]


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def train_gbdt(X, y, meta, neg=300, wpos=300):
    rng = np.random.default_rng(SEED)
    o = offs(meta)
    px, py, pw = [], [], []
    for i in range(len(meta)):
        s, e = int(o[i]), int(o[i + 1])
        yy = y[s:e]
        pos = np.flatnonzero(yy == 1)
        ng = np.flatnonzero(yy == 0)
        if len(ng) > neg:
            ng = rng.choice(ng, neg, replace=False)
        keep = np.concatenate([pos, ng])
        w = np.ones(len(keep), dtype=np.float32)
        w[:len(pos)] = float(wpos)
        px.append(X[s + keep]); py.append(yy[keep]); pw.append(w)
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=SEED,
                                       early_stopping=False)
    m.fit(np.vstack(px), np.concatenate(py), sample_weight=np.concatenate(pw))
    return m


def rows_from(scores, topk_ids, mt, K):
    rows = []
    for i, m in enumerate(mt):
        base = i * KMAX
        order = np.argsort(-scores[base:base + K])
        ranked = [topk_ids[i][j] for j in order]
        g = set(m["gold"])
        r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, [10])
        r["qid"] = m["qid"]
        rows.append(r)
    return rows


def main() -> None:
    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    mt = mt[:300]
    ot = offs(mt)
    Xt = Xt[: int(ot[-1])]

    # 臂 A：24 维粗排（与步骤 29 完全同参数）
    g24 = train_gbdt(Xd, yd, md)
    sc24 = g24.predict_proba(Xt)[:, 1]
    top24 = []
    for i, m in enumerate(mt):
        s, e = int(ot[i]), int(ot[i + 1])
        o = np.argsort(-sc24[s:e])[:KMAX]
        top24.append([m["ids"][j] for j in o])

    # 臂 B：26 维（图特征已落盘）
    Gt = np.load(ROOT / "diagnosis_out" / "graph_feat" / "G_sparse_test300.npy")
    Xb = np.hstack([Xt, Gt])
    g26 = train_gbdt(Xd, yd, md)
    sc26 = np.load(ROOT / "diagnosis_out" / "graph_feat" / "gbdt_scores_gbdt26.npy")
    top26 = []
    for i, m in enumerate(mt):
        s, e = int(ot[i]), int(ot[i + 1])
        o = np.argsort(-sc26[s:e])[:KMAX]
        top26.append([m["ids"][j] for j in o])

    zA = np.load(ROOT / "diagnosis_out" / "cascade_sparse" / "bge_top25_n300_sparse.npz")
    zB = np.load(ROOT / "diagnosis_out" / "graph_feat" / "bge_top25_n300_graph.npz")
    sc_a, sc_b = zA["scores"], zB["scores"]
    print(f"BGE 分数块 {len(sc_a)} / {len(sc_b)}，stride {len(sc_a)//len(mt)}")

    out = {}
    for K in KS:
        ra = rows_from(sc_a, top24, mt, K)
        rb = rows_from(sc_b, top26, mt, K)
        agg = lambda r: {k: round(float(np.mean([x[k] for x in r])), 4) for k in ("ndcg@10", "recall@10", "mrr@10")}
        d, lo, hi = paired_bootstrap([x["ndcg@10"] for x in rb], [x["ndcg@10"] for x in ra],
                                     n_boot=5000, seed=SEED)
        out[str(K)] = {"A_24dim": agg(ra), "B_26dim": agg(rb),
                       "diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    json.dump({"n": len(mt), "kmax": KMAX, "arms": out},
              open(ROOT / "diagnosis_out" / "graph_feat" / "cascade_ab.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n== 端到端（GBDT 粗排 → BGE 精排）配对对比 ==")
    print(f"{'K':>3s} {'A(24维)':>9s} {'B(+图特征)':>10s} {'Δ':>8s} {'95%CI':>20s}")
    for K in KS:
        v = out[str(K)]
        print(f"{K:>3d} {v['A_24dim']['ndcg@10']:9.4f} {v['B_26dim']['ndcg@10']:10.4f} "
              f"{v['diff']:+8.4f}   [{v['lo']:+.4f},{v['hi']:+.4f}]")


if __name__ == "__main__":
    main()
