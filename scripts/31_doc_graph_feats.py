"""步骤 31：把"图"搬到文档语义层——doc–doc kNN 图特征实测（minilm 栈）。

概念图 PPR 已被证明被 tag 吸收（gain 0.8%）。这里换掉节点：
在**每条查询自己的 1500 候选内部**，用 MiniLM 向量建 kNN 图（k=10），提取 3 个
与标签无关的图特征，看它能否提升粗排质量、并把"BGE 前 K 的天花板"顶高。

    python scripts/31_doc_graph_feats.py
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
MINILM = ROOT / "diagnosis_out" / "minilm"
OUT = ROOT / "diagnosis_out" / "graph_doc"
DEV = CACHE / "dev_d4000_p1500_n0_rrf_bm25_minilm_f24.joblib"
TEST = CACHE / "test_d4000_p1500_n0_rrf_bm25_minilm_f24.joblib"
KNN = 10
DUP_T = 0.90
SEED = 42
NAMES = [f"f{i}" for i in range(24)] + ["g_density", "g_consensus", "g_dup"]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def build_graph_feats(X, meta, id2row, E):
    """每条查询内部建 kNN 图，输出 (rows, 3) 特征。"""
    o = offs(meta)
    G = np.zeros((len(X), 3), dtype=np.float32)
    for i, m in enumerate(meta):
        s, e = int(o[i]), int(o[i + 1])
        rows = np.array([id2row.get(d, -1) for d in m["ids"]], dtype=np.int64)
        feats = np.zeros((e - s, 3), dtype=np.float32)
        valid = rows >= 0
        if valid.sum() >= 3:
            idx = np.flatnonzero(valid)
            Ev = torch.from_numpy(np.asarray(E[rows[valid]], dtype=np.float32))
            S = Ev @ Ev.T
            S.fill_diagonal_(-1.0)
            k = min(KNN, len(idx) - 1)
            sims, nb = torch.topk(S, k, dim=1)
            f7 = torch.from_numpy(X[s:s + e, 7][idx])
            cons = f7[nb].mean(dim=1)
            dens = sims.mean(dim=1)
            dup = (sims > DUP_T).sum(dim=1).float()
            feats[idx, 0] = dens.numpy()
            feats[idx, 1] = cons.numpy()
            feats[idx, 2] = dup.numpy()
        G[s:e] = feats
        if i % 400 == 0:
            log(f"  graph {i}/{len(meta)}")
    return G


def sample(X, y, meta, neg, rng):
    px, py, pg = [], [], []
    start = 0
    for m in meta:
        n = len(m["ids"])
        xx, yy = X[start:start + n], y[start:start + n]
        start += n
        pos = np.flatnonzero(yy == 1)
        ng = np.flatnonzero(yy == 0)
        if neg and len(ng) > neg:
            ng = rng.choice(ng, neg, replace=False)
        keep = np.sort(np.concatenate([pos, ng]))
        px.append(xx[keep]); py.append(yy[keep]); pg.append(len(keep))
    return np.vstack(px), np.concatenate(py), pg


def per_query(meta, scores):
    rows, start = [], 0
    for m in meta:
        n = len(m["ids"])
        order = np.argsort(-scores[start:start + n])
        start += n
        ranked = [m["ids"][i] for i in order]
        g = set(m["gold"])
        r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, [10, 100])
        r["qid"] = m["qid"]
        rows.append(r)
    return rows


def coarse_ceiling(meta, scores, ks=(10, 25, 50)):
    out = {k: 0.0 for k in ks}
    start = 0
    for m in meta:
        n = len(m["ids"])
        order = np.argsort(-scores[start:start + n])[:max(ks)]
        start += n
        top = [m["ids"][i] for i in order]
        g = set(m["gold"])
        for k in ks:
            out[k] += 1.0 if g & set(top[:k]) else 0.0
    return {k: round(v / len(meta), 4) for k, v in out.items()}


def train_lm(X, y, meta):
    import lightgbm as lgb
    rng = np.random.default_rng(SEED)
    q = rng.permutation(len(meta))
    ntr = int(len(q) * 0.75)
    tr, va = np.sort(q[:ntr]), np.sort(q[ntr:])
    o = offs(meta)
    Xtr = np.vstack([X[o[i]:o[i + 1]] for i in tr])
    ytr = np.concatenate([y[o[i]:o[i + 1]] for i in tr])
    mtr = [meta[i] for i in tr]
    Xva = np.vstack([X[o[i]:o[i + 1]] for i in va])
    yva = np.concatenate([y[o[i]:o[i + 1]] for i in va])
    mva = [meta[i] for i in va]
    Xtr, ytr, gtr = sample(Xtr, ytr, mtr, 200, rng)
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10], boosting_type="gbdt",
                  learning_rate=0.05, num_leaves=31, min_child_samples=40, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  lambdarank_truncation_level=20, verbose=-1, num_threads=8, seed=SEED)
    ds = lgb.Dataset(Xtr, label=ytr, group=gtr, free_raw_data=False)
    dv = lgb.Dataset(Xva, label=yva, group=[len(m["ids"]) for m in mva], reference=ds, free_raw_data=False)
    b = lgb.train(params, ds, num_boost_round=500, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    best = b.best_iteration or 500
    Xa, ya, ga = sample(X, y, meta, 200, rng)
    dall = lgb.Dataset(Xa, label=ya, group=ga, free_raw_data=False)
    fin = lgb.train(params, dall, num_boost_round=max(60, int(best * 1.05)))
    return fin, int(best)


def train_gbdt(X, y, meta):
    rng = np.random.default_rng(SEED)
    px, py, pw = [], [], []
    o = offs(meta)
    for i in range(len(meta)):
        s, e = int(o[i]), int(o[i + 1])
        yy = y[s:e]
        pos = np.flatnonzero(yy == 1)
        ng = np.flatnonzero(yy == 0)
        if len(ng) > 300:
            ng = rng.choice(ng, 300, replace=False)
        keep = np.concatenate([pos, ng])
        w = np.ones(len(keep), dtype=np.float32)
        w[:len(pos)] = 300.0
        px.append(X[s + keep]); py.append(yy[keep]); pw.append(w)
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=SEED,
                                       early_stopping=False)
    m.fit(np.vstack(px), np.concatenate(py), sample_weight=np.concatenate(pw))
    return m


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    Xd, yd, md = joblib.load(DEV)
    Xt, yt, mt = joblib.load(TEST)
    log(f"dev {Xd.shape} / test {Xt.shape}")

    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])
    id2row = {d: i for i, d in enumerate(docs["doc_id"])}
    E = np.load(MINILM / "docs_300000.npy", mmap_mode="r")
    log(f"向量 {E.shape}，doc_id 映射 {len(id2row)}")

    t0 = time.time()
    log("dev 上建候选内 kNN 图特征")
    Gd = build_graph_feats(Xd, md, id2row, E)
    log(f"dev 图特征完成 {time.time()-t0:.0f}s")
    log("test 上建候选内 kNN 图特征")
    Gt = build_graph_feats(Xt, mt, id2row, E)
    log(f"全部完成 {time.time()-t0:.0f}s")
    np.save(OUT / "G_dev.npy", Gd)
    np.save(OUT / "G_test.npy", Gt)

    rng = np.random.default_rng(SEED)
    res = {}
    rows_store = {}

    # --- 基线：24 维 ---
    lm24, bi24 = train_lm(Xd, yd, md)
    rows24 = per_query(mt, lm24.predict(Xt, num_threads=8))
    agg24 = {k: float(np.mean([r[k] for r in rows24])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    res["base24"] = {"metrics": agg24, "best_iter": bi24}
    rows_store["base24"] = rows24
    log(f"base24 nDCG@10={agg24['ndcg@10']:.4f} best_iter={bi24}")

    # --- 加图特征：27 维 ---
    Xd27 = np.hstack([Xd, Gd])
    Xt27 = np.hstack([Xt, Gt])
    lm27, bi27 = train_lm(Xd27, yd, md)
    rows27 = per_query(mt, lm27.predict(Xt27, num_threads=8))
    agg27 = {k: float(np.mean([r[k] for r in rows27])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    res["graph27"] = {"metrics": agg27, "best_iter": bi27}
    rows_store["graph27"] = rows27
    d, lo, hi = paired_bootstrap([r["ndcg@10"] for r in rows27], [r["ndcg@10"] for r in rows24],
                                 n_boot=5000, seed=SEED)
    res["graph_minus_base"] = {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    log(f"graph27 nDCG@10={agg27['ndcg@10']:.4f} ({d:+.4f} [{lo:+.4f},{hi:+.4f}]) best_iter={bi27}")

    # --- 粗排天花板（BGE 只能重排 K 内，所以这是关键 KPI）---
    for name, X in (("base24", Xd), ("graph27", Xd27)):
        g = train_gbdt(X, yd, md)
        s = g.predict_proba((Xt if name == "base24" else Xt27))[:, 1]
        res[f"ceiling_{name}"] = coarse_ceiling(mt, s)
    log(f"天花板 base24={res['ceiling_base24']} graph27={res['ceiling_graph27']}")

    # --- 图特征的区分力（单特征 AUC）---
    from sklearn.metrics import roc_auc_score
    auc, o = {}, offs(mt)
    for j, nm in ((0, "g_density"), (1, "g_consensus"), (2, "g_dup")):
        vals = []
        for i in range(len(mt)):
            s, e = int(o[i]), int(o[i + 1])
            yy = yt[s:e]
            if 0 < int(yy.sum()) < (e - s):
                vals.append(roc_auc_score(yy, Gt[s:e, j]))
        auc[nm] = round(float(np.mean(vals)), 4)
    log(f"图特征单特征 AUC {auc}")

    json.dump({"n": len(mt), "knn": KNN, "features": NAMES[24:], "auc": auc, **res},
              open(OUT / "doc_graph.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n== doc–doc 语义 kNN 图特征（minilm 24 维 + 3 图特征）==")
    print(f"{'variant':12s} {'nDCG@10':>8s} {'R@10':>7s} {'MRR@10':>7s} {'best_iter':>9s}")
    for k in ("base24", "graph27"):
        v = res[k]["metrics"]
        print(f"{k:12s} {v['ndcg@10']:8.4f} {v['recall@10']:7.4f} {v['mrr@10']:7.4f} {res[k]['best_iter']:9d}")
    print(f"Δ(graph27 − base24) = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print("\n粗排前 K 金标覆盖率（BGE 天花板）:")
    print(f"{'coarse':12s} {'@10':>7s} {'@25':>7s} {'@50':>7s}")
    for name in ("base24", "graph27"):
        c = res[f"ceiling_{name}"]
        print(f"{name:12s} {c[10]:7.4f} {c[25]:7.4f} {c[50]:7.4f}")


if __name__ == "__main__":
    main()
