"""步骤 30：PPR 特征的两种"收拾"方案实测（minilm 24 维缓存，离线）。

方案 A  残差化：ppr_* 对 tag_jaccard（或全部 4 个 tag 特征）线性回归，取残差当特征；
方案 B  条件启用：tag 存在（all_tags>0）时把 ppr_* 置零，只在 tag 缺失文档上生效；
参照    no_tag（去掉 tag 4 维、留 PPR，复现 +6.7pt）、no_ppr（去掉 PPR）。

    python scripts/30_ppr_resid_gate.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "ppr_fix"
DEV = CACHE / "dev_d4000_p1500_n0_rrf_bm25_minilm_f24.joblib"
TEST = CACHE / "test_d4000_p1500_n0_rrf_bm25_minilm_f24.joblib"

TAG = [9, 10, 11, 12]
PPR = [21, 22, 23]
NEG = 200
SEED = 42
NAMES = [f"f{i}" for i in range(24)]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def gather(X, y, meta, o, idx):
    px, py, pm = [], [], []
    for i in idx:
        px.append(X[o[i]:o[i + 1]])
        py.append(y[o[i]:o[i + 1]])
        pm.append(meta[i])
    return np.vstack(px), np.concatenate(py), pm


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


PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[10], boosting_type="gbdt",
              learning_rate=0.05, num_leaves=31, min_child_samples=40, feature_fraction=0.9,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              lambdarank_truncation_level=20, verbose=-1, num_threads=8, seed=SEED)


def train_eval(X_dev, y_dev, meta_dev, X_test, meta_test):
    o = offs(meta_dev)
    rng = np.random.default_rng(SEED)
    qidx = rng.permutation(len(meta_dev))
    n_tr = int(len(qidx) * 0.75)
    tr, va = np.sort(qidx[:n_tr]), np.sort(qidx[n_tr:])
    Xtr, ytr, mtr = gather(X_dev, y_dev, meta_dev, o, tr)
    Xva, yva, mva = gather(X_dev, y_dev, meta_dev, o, va)
    Xtr, ytr, gtr = sample(Xtr, ytr, mtr, NEG, rng)
    ds = lgb.Dataset(Xtr, label=ytr, group=gtr, feature_name=NAMES, free_raw_data=False)
    dv = lgb.Dataset(Xva, label=yva, group=[len(m["ids"]) for m in mva], reference=ds,
                     feature_name=NAMES, free_raw_data=False)
    b = lgb.train(PARAMS, ds, num_boost_round=800, valid_sets=[dv], valid_names=["valid"],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    best = b.best_iteration or 800
    Xa, ya, ga = sample(X_dev, y_dev, meta_dev, NEG, rng)
    dall = lgb.Dataset(Xa, label=ya, group=ga, feature_name=NAMES, free_raw_data=False)
    booster = lgb.train(PARAMS, dall, num_boost_round=max(50, int(best * 1.05)))

    sc = booster.predict(X_test, num_threads=8)
    rows, start = [], 0
    for m in meta_test:
        n = len(m["ids"])
        order = np.argsort(-sc[start:start + n])
        start += n
        ranked = [m["ids"][i] for i in order]
        g = set(m["gold"])
        r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, [10, 100])
        r["qid"] = m["qid"]
        rows.append(r)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    gain = booster.feature_importance(importance_type="gain")
    return agg, rows, best, gain


def make_resid(X_fit, pred_cols, tgt_cols):
    sub = X_fit if len(X_fit) <= 300000 else X_fit[np.random.default_rng(7).choice(len(X_fit), 300000, replace=False)]
    A = np.hstack([sub[:, pred_cols].astype(np.float64), np.ones((len(sub), 1))])
    coefs = {}
    for c in tgt_cols:
        b, *_ = np.linalg.lstsq(A, sub[:, c].astype(np.float64), rcond=None)
        coefs[c] = b
        pred = A @ b
        r2 = 1 - float(np.var(sub[:, c] - pred)) / max(1e-12, float(np.var(sub[:, c])))
        coefs[("r2", c)] = r2
    return coefs


def apply_resid(X, coefs, pred_cols, tgt_cols):
    Y = X.copy()
    A = np.hstack([X[:, pred_cols].astype(np.float64), np.ones((len(X), 1))])
    for c in tgt_cols:
        Y[:, c] = (X[:, c].astype(np.float64) - A @ coefs[c]).astype(np.float32)
    return Y


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    Xd, yd, md = joblib.load(DEV)
    Xt, yt, mt = joblib.load(TEST)
    log(f"dev {Xd.shape} / test {Xt.shape}，查询 {len(md)}/{len(mt)}（minilm 24 维）")
    ot = offs(mt)

    # ---- 共线性与结构统计 ----
    tj = Xd[:, 10].astype(np.float64)
    corr = {}
    for c in PPR:
        corr[NAMES[c]] = round(float(np.corrcoef(tj, Xd[:, c].astype(np.float64))[0, 1]), 4)
    r2_single = {}
    A1 = np.hstack([Xd[:, [10]].astype(np.float64), np.ones((len(Xd), 1))])
    for c in PPR:
        b, *_ = np.linalg.lstsq(A1[::50], Xd[::50, c].astype(np.float64), rcond=None)
        pred = A1 @ b
        r2_single[NAMES[c]] = round(1 - float(np.var(Xd[:, c] - pred)) / max(1e-12, float(np.var(Xd[:, c]))), 4)
    tagless_frac = float(np.mean(Xd[:, 11] == 0))
    zerop_pr = {NAMES[c]: round(float(np.mean(Xd[:, c] == 0)), 4) for c in PPR}
    # 逐查询：金标行是否 tag 缺失
    gold_tagless = []
    s = 0
    for m in mt:
        n = len(m["ids"])
        pos = np.flatnonzero(yt[s:s + n] == 1)
        gold_tagless.append(bool(len(pos) and np.min(Xt[s + pos, 11]) == 0))
        s += n
    log(f"候选行 all_tags==0 占比 {tagless_frac:.4f}；金标全为 tag 缺失的查询 {int(np.sum(gold_tagless))}/{len(mt)}")
    log(f"PPR 与 tag_jaccard 相关系数 {corr}；单变量回归 R² {r2_single}；PPR 稀疏零占比 {zerop_pr}")

    # ---- 单特征区分力（逐查询 AUC 再平均）----
    from sklearn.metrics import roc_auc_score
    auc = {}
    for c in (3, 9, 10, 11, 12, 15, 21, 22, 23):
        vals, s = [], 0
        for m in mt:
            n = len(m["ids"])
            yy = yt[s:s + n]
            if 0 < int(yy.sum()) < n:
                vals.append(roc_auc_score(yy, Xt[s:s + n, c]))
            s += n
        auc[NAMES[c]] = round(float(np.mean(vals)), 4)
    log(f"单特征 AUC {auc}")

    # ---- 变体 ----
    variants = {}

    def add(name, Xd_v, Xt_v):
        t0 = time.time()
        agg, rows, best, gain = train_eval(Xd_v, yd, md, Xt_v, mt)
        variants[name] = {"agg": agg, "rows": rows, "best_iter": int(best), "gain": gain.tolist()}
        log(f"{name:18s} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f} "
            f"MRR={agg['mrr@10']:.4f} best_iter={best} ({time.time()-t0:.0f}s)")

    add("base24", Xd, Xt)

    c1 = make_resid(Xd, [10], PPR)
    add("resid_tagjaccard", apply_resid(Xd, c1, [10], PPR), apply_resid(Xt, c1, [10], PPR))

    c2 = make_resid(Xd, TAG, PPR)
    add("resid_tagblock", apply_resid(Xd, c2, TAG, PPR), apply_resid(Xt, c2, TAG, PPR))

    Xd_g, Xt_g = Xd.copy(), Xt.copy()
    for c in PPR:
        Xd_g[:, c] = np.where(Xd[:, 11] > 0, 0.0, Xd[:, c])
        Xt_g[:, c] = np.where(Xt[:, 11] > 0, 0.0, Xt[:, c])
    add("gate_tagless", Xd_g, Xt_g)

    Xd_nt, Xt_nt = Xd.copy(), Xt.copy()
    Xd_nt[:, TAG] = 0.0
    Xt_nt[:, TAG] = 0.0
    add("no_tag", Xd_nt, Xt_nt)

    Xd_np, Xt_np = Xd.copy(), Xt.copy()
    Xd_np[:, PPR] = 0.0
    Xt_np[:, PPR] = 0.0
    add("no_ppr", Xd_np, Xt_np)

    Xd_nn, Xt_nn = Xd.copy(), Xt.copy()
    for c in TAG + PPR:
        Xd_nn[:, c] = 0.0
        Xt_nn[:, c] = 0.0
    add("no_tag_no_ppr", Xd_nn, Xt_nn)

    # ---- 显著性（vs base24）----
    base = {r["qid"]: r for r in variants["base24"]["rows"]}
    diffs = {}
    for name, v in variants.items():
        if name == "base24":
            continue
        cur = {r["qid"]: r for r in v["rows"]}
        ids = sorted(set(base) & set(cur))
        d, lo, hi = paired_bootstrap([cur[q]["ndcg@10"] for q in ids],
                                     [base[q]["ndcg@10"] for q in ids], n_boot=5000, seed=SEED)
        diffs[name] = {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

    # ---- 分组：金标 tag 缺失 vs 有 tag ----
    groups = {}
    for gname, flag in (("gold_tagless", True), ("gold_tagged", False)):
        idxs = [i for i, f in enumerate(gold_tagless) if f == flag]
        groups[gname] = {"n_queries": len(idxs)}
        for name, v in variants.items():
            vals = [v["rows"][i]["ndcg@10"] for i in idxs]
            groups[gname][name] = round(float(np.mean(vals)) if vals else float("nan"), 4)
        for name in ("no_ppr", "gate_tagless", "resid_tagjaccard"):
            cur = [variants[name]["rows"][i]["ndcg@10"] for i in idxs]
            b = [variants["base24"]["rows"][i]["ndcg@10"] for i in idxs]
            if len(idxs) >= 10:
                d, lo, hi = paired_bootstrap(cur, b, n_boot=3000, seed=SEED)
                groups[gname][f"d_{name}"] = [round(float(d), 4), round(float(lo), 4), round(float(hi), 4)]

    payload = {"n_queries": len(mt), "stack": "minilm_24", "neg_per_query": NEG,
               "collinearity": {"pearson": corr, "r2_single_tag_jaccard": r2_single},
               "single_feature_auc": auc,
               "tagless_candidate_fraction": round(tagless_frac, 4),
               "ppr_zero_fraction": zerop_pr,
               "variants": {k: {"metrics": v["agg"], "best_iter": v["best_iter"]} for k, v in variants.items()},
               "diff_vs_base24": diffs, "subgroup": groups,
               "gain_base24": {NAMES[i]: round(float(g), 1) for i, g in enumerate(variants["base24"]["gain"])},
               "gain_no_tag": {NAMES[i]: round(float(g), 1) for i, g in enumerate(variants["no_tag"]["gain"])}}
    json.dump(payload, open(OUT / "ppr_fix.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n== PPR 收拾方案（minilm 24 维，2000 查询）==")
    print(f"{'variant':18s} {'nDCG@10':>8s} {'R@10':>7s} {'MRR@10':>7s} {'best_iter':>9s}   Δ vs base24")
    for name, v in variants.items():
        dd = diffs.get(name)
        tail = "-" if dd is None else (f"{dd['diff']:+.4f} [{dd['lo']:+.4f},{dd['hi']:+.4f}]")
        print(f"{name:18s} {v['agg']['ndcg@10']:8.4f} {v['agg']['recall@10']:7.4f} "
              f"{v['agg']['mrr@10']:7.4f} {v['best_iter']:9d}   {tail}")
    print("\n== 分组 nDCG@10 ==")
    for gname, g in groups.items():
        print(f"{gname} (n={g['n_queries']}): " + ", ".join(f"{k}={v}" for k, v in g.items()
                                                            if k != "n_queries" and not k.startswith("d_")))


if __name__ == "__main__":
    main()
