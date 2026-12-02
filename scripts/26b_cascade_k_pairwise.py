"""步骤 26b：级联 K 的相邻档配对检验（复用已缓存的 BGE 分数）。"""
from __future__ import annotations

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
OUT = ROOT / "diagnosis_out" / "cascade"
KMAX, N = 50, 300
KS = [10, 15, 20, 25, 30, 40, 50]


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def main() -> None:
    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf.joblib")
    mt = mt[:N]
    ot = offs(mt)
    Xt = Xt[: int(ot[-1])]

    rng = np.random.default_rng(42)
    px, py, pw = [], [], []
    od = offs(md)
    for i in range(len(md)):
        s, e = od[i], od[i + 1]
        yy = yd[s:e]
        pos = np.flatnonzero(yy == 1)
        negi = np.flatnonzero(yy == 0)
        negi = rng.choice(negi, 300, replace=False) if len(negi) > 300 else negi
        keep = np.concatenate([pos, negi])
        w = np.ones(len(keep), dtype=np.float32)
        w[: len(pos)] = 300.0
        px.append(Xd[s + keep]); py.append(yy[keep]); pw.append(w)
    g = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=42,
                                       early_stopping=False)
    g.fit(np.vstack(px), np.concatenate(py), sample_weight=np.concatenate(pw))

    gs = g.predict_proba(Xt)[:, 1]
    topk_ids = []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])[:KMAX]
        topk_ids.append([m["ids"][j] for j in o])

    sc = np.load(OUT / f"bge_top{KMAX}_n{N}.npz")["scores"]

    rows = {}
    for K in KS:
        rr = []
        for i, m in enumerate(mt):
            base = i * KMAX
            order = np.argsort(-sc[base:base + K])
            ranked = [topk_ids[i][j] for j in order]
            gset = set(m["gold"])
            r = metrics_for_query(ranked, list(gset), {d: 1.0 for d in gset}, [10])
            r["qid"] = m["qid"]
            rr.append(r)
        rows[K] = rr
        print(f"K={K:<3d} nDCG@10={np.mean([x['ndcg@10'] for x in rr]):.4f} "
              f"R@10={np.mean([x['recall@10'] for x in rr]):.4f}")

    print("\n== 相邻档配对检验（ΔnDCG@10, 95% CI）==")
    pairs = [(10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (25, 40), (25, 50), (10, 25)]
    for a, b in pairs:
        ra, rb = rows[a], rows[b]
        d, lo, hi = paired_bootstrap([x["ndcg@10"] for x in rb], [x["ndcg@10"] for x in ra],
                                     n_boot=5000, seed=42)
        sig = "显著" if lo > 0 else ("显著负" if hi < 0 else "不显著")
        print(f"K{a:>2d} → K{b:<2d}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  {sig}")

    print("\n== 每额外 10 篇的边际收益（相对 K=10）==")
    base = np.array([x["ndcg@10"] for x in rows[10]])
    for K in KS[1:]:
        cur = np.array([x["ndcg@10"] for x in rows[K]])
        print(f"K={K:<3d} +{cur.mean()-base.mean():.4f}  每篇 +{(cur.mean()-base.mean())/(K-10):.4f}")


if __name__ == "__main__":
    main()
