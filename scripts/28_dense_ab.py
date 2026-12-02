"""步骤 28：dense 通道 A/B —— LSA（w=0）vs 稀疏 TF-IDF（w=0.3）。

同一批 300 条 test 查询、同 24 维特征、同训练协议，只换 dense 通道表示与权重。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

import lightgbm as lgb  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "dense_ab"
N_TEST = 300
LM = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
          num_leaves=31, min_child_samples=40, feature_fraction=0.9,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
          lambdarank_truncation_level=20, num_threads=8, seed=42, verbose=-1)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def sample(meta, o, y, neg=200, seed=42, w_pos=None):
    rng = np.random.default_rng(seed)
    xs, ys, gs, ws = [], [], [], []
    for i in range(len(meta)):
        s, e = o[i], o[i + 1]
        yy = y[s:e]
        pos = np.flatnonzero(yy == 1)
        negi = np.flatnonzero(yy == 0)
        if neg and len(negi) > neg:
            negi = rng.choice(negi, neg, replace=False)
        keep = np.concatenate([pos, negi])
        xs.append(None); ys.append(yy[keep]); gs.append(len(keep))
        w = np.ones(len(keep), dtype=np.float32)
        if w_pos:
            w[:len(pos)] = float(w_pos)
        ws.append(w)
        xs[-1] = keep
    return xs, np.concatenate(ys).astype(int), gs, np.concatenate(ws)


def evaluate(scores, meta, o):
    rows = []
    for i, m in enumerate(meta):
        s, e = o[i], o[i + 1]
        ranked = [m["ids"][j] for j in np.argsort(-scores[s:e])]
        g = set(m["gold"])
        r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, [10, 100])
        r["qid"] = m["qid"]
        rows.append(r)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "recall@100", "mrr@10")}
    return agg, rows


def load_test(name: str, n: int):
    for tag in ("n0", f"n{n}"):
        p = CACHE / f"test_d4000_p1500_{tag}_rrf_bm25_{name}_f24.joblib"
        if p.exists():
            return joblib.load(p)
    raise FileNotFoundError(name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    rows_store = {}
    for name in ("tfidf", "sparse"):
        Xd, yd, md = joblib.load(CACHE / f"dev_d4000_p1500_n0_rrf_bm25_{name}_f24.joblib")
        Xt, yt, mt = load_test(name, N_TEST)
        mt = mt[:N_TEST]
        ot = offs(mt)
        Xt = Xt[: int(ot[-1])]
        od = offs(md)

        keep, ytr, grp, _ = sample(md, od, yd, neg=200)
        Xtr = np.vstack([Xd[od[i] + keep[i]] for i in range(len(md))])
        lm = lgb.train(LM, lgb.Dataset(Xtr, label=ytr, group=grp), num_boost_round=150)
        keep2, ytr2, grp2, w2 = sample(md, od, yd, neg=300, w_pos=300)
        Xtr2 = np.vstack([Xd[od[i] + keep2[i]] for i in range(len(md))])
        gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=42,
                                            early_stopping=False)
        gb.fit(Xtr2, ytr2, sample_weight=w2)

        pool_recall = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in mt]))
        entry = {"pool_recall": pool_recall}
        for mname, sc in (("lambdamart", lm.predict(Xt)), ("gbdt_pointwise", gb.predict_proba(Xt)[:, 1])):
            agg, rows = evaluate(sc, mt, ot)
            entry[mname] = agg
            rows_store[f"{name}_{mname}"] = rows
        res[name] = entry
        log(f"{name:8s} pool_recall={pool_recall:.4f} "
            f"LambdaMART={entry['lambdamart']['ndcg@10']:.4f} "
            f"GBDT={entry['gbdt_pointwise']['ndcg@10']:.4f}")

    diffs = {}
    for mname in ("lambdamart", "gbdt_pointwise"):
        a = {r["qid"]: r for r in rows_store[f"tfidf_{mname}"]}
        b = {r["qid"]: r for r in rows_store[f"sparse_{mname}"]}
        ids = sorted(set(a) & set(b))
        log(f"{mname}: 共同查询 {len(ids)}")
        d, lo, hi = paired_bootstrap([b[q]["ndcg@10"] for q in ids], [a[q]["ndcg@10"] for q in ids],
                                     n_boot=5000, seed=42)
        diffs[mname] = {"diff": round(d, 4), "lo": round(lo, 4), "hi": round(hi, 4)}

    payload = {"n_test": N_TEST, "arms": res, "sparse_minus_lsa": diffs}
    json.dump(payload, open(OUT / "dense_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n== dense 通道 A/B（300 查询，24 维）==")
    print(f"{'arm':10s} {'pool_recall':>11s} {'LM nDCG':>8s} {'GBDT nDCG':>10s} {'LM R@10':>8s}")
    for name, v in res.items():
        print(f"{name:10s} {v['pool_recall']:11.4f} {v['lambdamart']['ndcg@10']:8.4f} "
              f"{v['gbdt_pointwise']['ndcg@10']:10.4f} {v['lambdamart']['recall@10']:8.4f}")
    print("\n== 稀疏 − LSA（配对 bootstrap 5000 次）==")
    for mname, d in diffs.items():
        sig = "显著" if d["lo"] > 0 else ("显著负" if d["hi"] < 0 else "不显著")
        print(f"{mname:16s} {d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]  {sig}")


if __name__ == "__main__":
    main()
