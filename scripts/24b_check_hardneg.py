"""步骤 24b：核验难负例变体（采样集合是否不同 / 预测是否真的一致）+ 特征重要性。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

import lightgbm as lgb  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "semantic"
PARAMS = dict(
    objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
    num_leaves=31, min_child_samples=40, feature_fraction=0.9,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    lambdarank_truncation_level=20, num_threads=4, seed=42, verbose=-1,
)


def sample(meta, off, y, X, neg=200, hard_scores=None, hard_n=50, seed=42):
    rng = np.random.default_rng(seed)
    xs, ys, gs, sets = [], [], [], []
    for qi, m in enumerate(meta):
        s, e = off[qi], off[qi + 1]
        yy = y[s:e]
        pos = list(np.flatnonzero(yy == 1))
        negi = list(np.flatnonzero(yy == 0))
        if hard_scores is not None:
            sc = hard_scores[s:e]
            hard = sorted(negi, key=lambda i: -sc[i])[:hard_n]
            hs = set(hard)
            rest = [i for i in negi if i not in hs]
            keep = hard + list(rng.choice(rest, min(len(rest), neg - len(hard)), replace=False))
        else:
            keep = list(rng.choice(negi, min(len(negi), neg), replace=False))
        idx = np.array(sorted(pos + keep))
        xs.append(X[s + idx]); ys.append(yy[idx]); gs.append(len(idx))
        sets.append(idx.tolist())
    return np.vstack(xs), np.concatenate(ys).astype(int), gs, sets


def offs_of(meta):
    off = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        off[i + 1] = off[i] + len(m["ids"])
    return off


def main() -> None:
    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf.joblib")
    Xd, yd, md = Xd[:500 * 1500], yd[:500 * 1500], md[:500]
    Xt, yt, mt = Xt[:200 * 1500], yt[:200 * 1500], mt[:200]
    od, ot = offs_of(md), offs_of(mt)

    Xa, ya, ga, sa = sample(md, od, yd, Xd, seed=42)
    m_a = lgb.train(PARAMS, lgb.Dataset(Xa, label=ya, group=ga), num_boost_round=150)
    hs = m_a.predict(Xd)
    Xb, yb, gb, sb = sample(md, od, yd, Xd, hard_scores=hs, seed=42)
    print(f"采样集合差异：baseline {len(Xa)} 行, hard {len(Xb)} 行")
    diff_q = sum(1 for a, b in zip(sa, sb) if a != b)
    print(f"200 查询中采样集合不同的查询数: {diff_q}/{len(md)}；"
          f"样本差异行数 ≈ {sum(len(set(a) ^ set(b)) for a, b in zip(sa, sb))}")

    m_b = lgb.train(PARAMS, lgb.Dataset(Xb, label=yb, group=gb), num_boost_round=150)
    pa, pb = m_a.predict(Xt), m_b.predict(Xt)
    print(f"两模型预测相关系数: {np.corrcoef(pa, pb)[0,1]:.6f}")
    print(f"最大绝对差: {np.abs(pa-pb).max():.4f}；完全相等的行占比: {(pa==pb).mean():.4f}")
    nd = 0
    for qi in range(len(mt)):
        s, e = ot[qi], ot[qi + 1]
        if not np.array_equal(np.argsort(-pa[s:e]), np.argsort(-pb[s:e])):
            nd += 1
    print(f"top-1500 排序不同的查询数: {nd}/{len(mt)}")

    # 特征重要性
    print("\n== semantic 模型特征重要性（gain，前 12 维）==")
    Xs_, ys_, gs3 = None, None, None
    Z = np.load(OUT / "extra_dev.npy")
    Xall = np.hstack([Xd, Z[:len(Xd)]])
    names = [f"f{i:02d}" for i in range(21)] + ["sem_cos", "sem_rank_inv", "sem_top5", "sem_margin",
                                               "tag_sib", "tag_idf_ratio", "g_dist_inv", "g_same_comm", "g_nbr_hits"]
    Xa2, ya2, ga2, _ = sample(md, od, yd, Xall, seed=42)
    m2 = lgb.train(PARAMS, lgb.Dataset(Xa2, label=ya2, group=ga2), num_boost_round=150)
    imp = m2.feature_importance("gain")
    for i in np.argsort(-imp)[:14]:
        print(f"  {names[i]:14s} gain={imp[i]:12.1f}")


if __name__ == "__main__":
    main()
