"""交叉拟合的难负例实验（避免用同一模型挖自己训练集的负例）。

5 折：每折用其余 4 折训练挖掘模型，给本折查询选 top-50 难负例；
再用全部 dev 的 (50 hard + 150 random) 训练最终模型，test 评测。
对照：均匀 200 负例、hard_n=50/100。

输出：diagnosis_out/ideas/hard_crossfit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import lightgbm as lgb  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.rerank import FEATURES  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "ideas"
PARAMS = dict(
    objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
    num_leaves=31, min_child_samples=40, feature_fraction=0.9,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    lambdarank_truncation_level=20, num_threads=4, seed=42, verbose=-1,
)
ROUNDS = 150

Xdev, ydev, mdev = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf.joblib")
Xte, yte, mte = joblib.load(CACHE / "test_d4000_p1500_n0_rrf.joblib")


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


OD, OT = offs(mdev), offs(mte)


def train(X, y, g):
    return lgb.train(PARAMS, lgb.Dataset(X, label=y, group=g), num_boost_round=ROUNDS)


def rows_for(meta, off, X, y, rng, neg=200, hard=None):
    """hard: 可选的 per-query 难负例下标集合（相对查询内偏移）。"""
    xs, ys, gs = [], [], []
    for qi, m in enumerate(meta):
        s, e = off[qi], off[qi + 1]
        yy = y[s:e]
        pos = list(np.flatnonzero(yy == 1))
        negi = list(np.flatnonzero(yy == 0))
        if hard is not None and hard[qi]:
            hs = [i for i in hard[qi] if yy[i] == 0]
            rest = [i for i in negi if i not in set(hs)]
            keep = hs + list(rng.choice(rest, max(0, neg - len(hs)), replace=False))
        else:
            keep = list(rng.choice(negi, min(len(negi), neg), replace=False))
        idx = np.array(sorted(pos + keep), dtype=np.int64)
        xs.append(X[s + idx]); ys.append(yy[idx]); gs.append(len(idx))
    return np.vstack(xs), np.concatenate(ys), gs


def evaluate(scores):
    rows = []
    for qi, m in enumerate(mte):
        s, e = OT[qi], OT[qi + 1]
        order = np.argsort(-scores[s:e])
        ids = [m["ids"][i] for i in order]
        g = set(m["gold"])
        r = metrics_for_query(ids, list(g), {d: 1.0 for d in g}, [10, 100])
        r["qid"] = m["qid"]
        rows.append(r)
    return {
        "ndcg@10": float(np.mean([r["ndcg@10"] for r in rows])),
        "recall@10": float(np.mean([r["recall@10"] for r in rows])),
        "recall@100": float(np.mean([r["recall@100"] for r in rows])),
    }, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = len(mdev)
    folds = np.array_split(rng.permutation(n), 5)

    hard = [list() for _ in range(n)]
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        xs, ys, gs = [], [], []
        for i in tr:
            s, e = OD[i], OD[i + 1]
            yy = ydev[s:e]
            pos = list(np.flatnonzero(yy == 1))
            negi = list(np.flatnonzero(yy == 0))
            keep = list(rng.choice(negi, min(len(negi), 200), replace=False))
            idx = np.array(sorted(pos + keep), dtype=np.int64)
            xs.append(Xdev[s + idx]); ys.append(yy[idx]); gs.append(len(idx))
        m = train(np.vstack(xs), np.concatenate(ys), gs)
        for i in f:
            s, e = OD[i], OD[i + 1]
            sc = m.predict(Xdev[s:e])
            negi = np.flatnonzero(ydev[s:e] == 0)
            order = negi[np.argsort(-sc[negi])][:50]
            hard[i] = order.tolist()

    Xtr, ytr, gtr = rows_for(mdev, OD, Xdev, ydev, np.random.default_rng(42), 200, hard=hard)
    m_final = train(Xtr, ytr, gtr)
    hard_metrics, hard_rows = evaluate(m_final.predict(Xte))

    # 基线：均匀负例
    Xb, yb, gb = rows_for(mdev, OD, Xdev, ydev, np.random.default_rng(42), 200)
    base = train(Xb, yb, gb)
    base_metrics, base_rows = evaluate(base.predict(Xte))

    qids = sorted({r["qid"] for r in hard_rows})
    hb = {r["qid"]: r for r in hard_rows}
    bb = {r["qid"]: r for r in base_rows}
    diffs = {}
    for metric in ("ndcg@10", "recall@10", "recall@100"):
        d, lo, hi = paired_bootstrap([hb[q][metric] for q in qids], [bb[q][metric] for q in qids],
                                     n_boot=2000, seed=42)
        diffs[metric] = {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

    res = {"hard_metrics": hard_metrics, "base_metrics": base_metrics, "diff": diffs,
           "hard_n": 50, "rounds": ROUNDS}
    json.dump(res, open(OUT / "hard_crossfit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("hard ", {k: round(v, 4) for k, v in hard_metrics.items()})
    print("base ", {k: round(v, 4) for k, v in base_metrics.items()})
    print("diff ", diffs)


if __name__ == "__main__":
    main()
