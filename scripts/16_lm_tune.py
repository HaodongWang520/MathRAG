"""步骤 16：LambdaMART 参数/负采样小网格（复用 15 的特征缓存）。

    python scripts/16_lm_tune.py

只用缓存的 dev/test 特征，不再重建池；每个变体重新训练并在全量 test 上评测。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PYLIBS = ROOT / "diagnosis_out" / "pylibs"
if PYLIBS.exists():
    sys.path.insert(0, str(PYLIBS))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import lightgbm as lgb  # noqa: E402

from mathrag.evaluate import aggregate, by_group, metrics_for_query  # noqa: E402
from mathrag.rerank import FEATURES  # noqa: E402
from mathrag.utils import save_json  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "step2_tune"
SEED = 42


def _offsets(meta):
    off = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        off[i + 1] = off[i] + len(m["ids"])
    return off


def _gather(X, y, meta, off, idx):
    xs = [X[off[i]:off[i + 1]] for i in idx]
    ys = [y[off[i]:off[i + 1]] for i in idx]
    return np.vstack(xs), np.concatenate(ys), [meta[i] for i in idx]


def _sample(meta, X, y, neg_per_query, rng):
    px, py, pg = [], [], []
    s = 0
    for m in meta:
        n = len(m["ids"])
        xx, yy = X[s:s + n], y[s:s + n]
        s += n
        pos = np.where(yy == 1)[0]
        neg = np.where(yy == 0)[0]
        if neg_per_query and len(neg) > neg_per_query:
            neg = rng.choice(neg, neg_per_query, replace=False)
        keep = np.sort(np.concatenate([pos, neg]))
        px.append(xx[keep])
        py.append(yy[keep])
        pg.append(len(keep))
    return np.vstack(px), np.concatenate(py), pg


def _eval(meta, scores):
    rows = []
    st = 0
    for m in meta:
        n = len(m["ids"])
        part = scores[st:st + n]
        st += n
        order = np.argsort(-part)
        ranked = [m["ids"][i] for i in order]
        grades = {d: 1.0 for d in m["gold"]}
        mm = metrics_for_query(ranked, list(m["gold"]), grades, [10, 100])
        mm["qid"] = str(m["qid"])
        mm["qtype"] = str(m["qtype"])
        rows.append(mm)
    return rows, float(np.mean([r["ndcg@10"] for r in rows]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0.joblib")
    offd = _offsets(md)
    rng = np.random.default_rng(SEED)
    qidx = rng.permutation(len(md))
    ntr = int(len(qidx) * 0.75)
    tr, va = np.sort(qidx[:ntr]), np.sort(qidx[ntr:])
    Xtr, ytr, mtr = _gather(Xd, yd, md, offd, tr)
    Xva, yva, mva = _gather(Xd, yd, md, offd, va)

    variants = [
        dict(name="base", lr=0.05, leaves=31, trunc=20, neg=200, trees=800),
        dict(name="slow", lr=0.03, leaves=31, trunc=30, neg=300, trees=2000),
        dict(name="wide", lr=0.05, leaves=63, trunc=50, neg=300, trees=1200),
        dict(name="neg600", lr=0.05, leaves=31, trunc=20, neg=600, trees=800),
    ]
    table = []
    for v in variants:
        t0 = time.time()
        Xs, ys, gs = _sample(mtr, Xtr, ytr, v["neg"], np.random.default_rng(SEED))
        params = dict(objective="lambdarank", metric="ndcg", eval_at=[10],
                      learning_rate=v["lr"], num_leaves=v["leaves"],
                      min_child_samples=40, feature_fraction=0.9, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=1.0,
                      lambdarank_truncation_level=v["trunc"], verbose=-1,
                      num_threads=4, seed=SEED)
        dtr = lgb.Dataset(Xs, label=ys, group=gs, feature_name=FEATURES, free_raw_data=False)
        dva = lgb.Dataset(Xva, label=yva, group=[len(m["ids"]) for m in mva],
                          feature_name=FEATURES, free_raw_data=False)
        booster = lgb.train(params, dtr, num_boost_round=v["trees"], valid_sets=[dva],
                            valid_names=["valid"],
                            callbacks=[lgb.early_stopping(80, verbose=False)])
        best = booster.best_iteration or v["trees"]
        # 回训全量 dev
        Xa, ya, ga = _sample(md, Xd, yd, v["neg"], np.random.default_rng(SEED + 1))
        dall = lgb.Dataset(Xa, label=ya, group=ga, feature_name=FEATURES, free_raw_data=False)
        final = lgb.train(params, dall, num_boost_round=max(50, int(best * 1.05)))
        scores = final.predict(Xt, num_threads=4)
        rows, ndcg = _eval(mt, scores)
        table.append({"variant": v["name"], "params": v, "best_iter": int(best),
                      "metrics": aggregate(rows, ["ndcg@10", "recall@10", "recall@100", "mrr@10"]),
                      "by_qtype": by_group(rows, "qtype", ["ndcg@10"]),
                      "sec": round(time.time() - t0, 1)})
        print(f"{v['name']:8s} best_iter={best:4d} nDCG@10={ndcg:.4f} "
              f"R@10={table[-1]['metrics']['recall@10']['mean']:.4f} "
              f"R@100={table[-1]['metrics']['recall@100']['mean']:.4f} "
              f"MRR={table[-1]['metrics']['mrr@10']['mean']:.4f} ({time.time()-t0:.0f}s)")
        save_json(OUT / "tune.json", {"table": table})
    print(json.dumps([{k: t[k] for k in ("variant", "best_iter", "sec")} for t in table], indent=2))


if __name__ == "__main__":
    main()
