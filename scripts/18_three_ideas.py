"""三个候选方法的离线对照（复用 RRF-1500 特征缓存，全量 dev 训练 / test 评测）。

1) GBDT 分数与通道分数融合：重排分与 fused_score 的线性/RRF 混合
2) 同帖兄弟答案不作为负例：训练时剔除 / 标为正例
3) 难负例挖掘：用一阶段模型分数或 fused 名次选 hard negatives，再训二阶段

用法：
    python scripts/18_three_ideas.py
输出：diagnosis_out/ideas/three_ideas.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import lightgbm as lgb  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.rerank import FEATURES  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "ideas"
KS = [10, 100]
FUSED = FEATURES.index("fused_score_norm")
PARAMS = dict(
    objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
    num_leaves=31, min_child_samples=40, feature_fraction=0.9,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    lambdarank_truncation_level=20, num_threads=4, seed=42, verbose=-1,
)
ROUNDS = 150

Xdev, ydev, mdev = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf.joblib")
Xte, yte, mte = joblib.load(CACHE / "test_d4000_p1500_n0_rrf.joblib")


def offsets(meta: list[dict]) -> np.ndarray:
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


ODEV, OTE = offsets(mdev), offsets(mte)


def eval_scores(scores: np.ndarray, meta: list[dict], off: np.ndarray) -> dict:
    rows = []
    for qi, m in enumerate(meta):
        s, e = off[qi], off[qi + 1]
        order = np.argsort(-scores[s:e])
        ids = [m["ids"][i] for i in order]
        g = set(m["gold"])
        r = metrics_for_query(ids, list(g), {d: 1.0 for d in g}, KS)
        r["qid"] = m["qid"]
        rows.append(r)
    return {f"{k}": float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "recall@100")}, rows


def sample_rows(meta: list[dict], off: np.ndarray, y: np.ndarray,
                X: np.ndarray, neg: int = 200, exclude: list[set[str]] | None = None,
                hard_scores: np.ndarray | None = None, hard_n: int = 50,
                labels: np.ndarray | None = None, seed: int = 42):
    rng = np.random.default_rng(seed)
    xs, ys, gs = [], [], []
    for qi, m in enumerate(meta):
        s, e = off[qi], off[qi + 1]
        yy = labels[s:e] if labels is not None else y[s:e]
        ex = exclude[qi] if exclude is not None else set()
        pos = list(np.flatnonzero(yy == 1))
        negi = [i for i in np.flatnonzero(yy == 0) if m["ids"][i] not in ex]
        if hard_scores is not None:
            sc = hard_scores[s:e]
            hard = sorted(negi, key=lambda i: -sc[i])[:hard_n]
            hard_set = set(hard)
            rest = [i for i in negi if i not in hard_set]
            keep = hard + list(rng.choice(rest, min(len(rest), neg - len(hard)), replace=False))
        else:
            keep = list(rng.choice(negi, min(len(negi), neg), replace=False))
        idx = np.array(sorted(pos + keep), dtype=np.int64)
        xs.append(X[s + idx]); ys.append(yy[idx]); gs.append(len(idx))
    return np.vstack(xs), np.concatenate(ys), gs


def train(Xtr, ytr, gtr) -> lgb.Booster:
    return lgb.train(PARAMS, lgb.Dataset(Xtr, label=ytr, group=gtr), num_boost_round=ROUNDS)


def siblings(meta: list[dict], titles: dict[str, str]) -> list[set[str]]:
    out = []
    for m in meta:
        ts = {titles.get(g, "") for g in m["gold"]}
        ts.discard("")
        gold = set(m["gold"])
        out.append({d for d in m["ids"] if titles.get(d, "") in ts and d not in gold})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    docs = pd.read_parquet(ROOT / "data" / "processed" / "mse" / "docs.parquet", columns=["doc_id", "title"])
    titles = {}
    for d, t in zip(docs["doc_id"].tolist(), docs["title"].tolist()):
        t = (t or "").strip().lower()
        if t:
            titles[d] = t

    sib_dev, sib_te = siblings(mdev, titles), siblings(mte, titles)
    sib_stat = {
        "dev_queries_with_sib": sum(1 for s in sib_dev if s),
        "dev_sib_docs": sum(len(s) for s in sib_dev),
        "test_queries_with_sib": sum(1 for s in sib_te if s),
        "test_sib_docs": sum(len(s) for s in sib_te),
    }

    variants: dict[str, dict] = {}
    rows_by: dict[str, list[dict]] = {}

    def record(name: str, scores: np.ndarray) -> None:
        agg, rows = eval_scores(scores, mte, OTE)
        variants[name] = agg
        rows_by[name] = rows

    # 基线
    Xtr, ytr, gtr = sample_rows(mdev, ODEV, ydev, Xdev, 200)
    base = train(Xtr, ytr, gtr)
    record("baseline", base.predict(Xte))

    # A. GBDT 分数与通道分数融合
    def norm_per_query(v: np.ndarray, off: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v, dtype=np.float64)
        for qi in range(len(off) - 1):
            s, e = off[qi], off[qi + 1]
            lo, hi = v[s:e].min(), v[s:e].max()
            out[s:e] = (v[s:e] - lo) / (hi - lo) if hi - lo > 1e-9 else 0.5
        return out

    ms = norm_per_query(base_scores := base.predict(Xte), OTE)
    fs = Xte[:, FUSED].astype(np.float64)
    for lam in (0.7, 0.85):
        record(f"blend_lam{lam}", lam * ms + (1 - lam) * fs)

    rrf = np.zeros(len(Xte))
    for qi in range(len(OTE) - 1):
        s, e = OTE[qi], OTE[qi + 1]
        rm = np.argsort(np.argsort(-base_scores[s:e])) + 1
        rf = np.argsort(np.argsort(-fs[s:e])) + 1
        rrf[s:e] = 1.0 / (60 + rm) + 1.0 / (60 + rf)
    record("rrf_model_fused", rrf)

    # B. 同帖兄弟
    Xtr, ytr, gtr = sample_rows(mdev, ODEV, ydev, Xdev, 200, exclude=sib_dev)
    record("sib_drop_neg", train(Xtr, ytr, gtr).predict(Xte))

    ysib = ydev.copy()
    for qi, ss in enumerate(sib_dev):
        s, e = ODEV[qi], ODEV[qi + 1]
        for i in range(s, e):
            if mdev[qi]["ids"][i - s] in ss:
                ysib[i] = 1
    Xtr, ytr, gtr = sample_rows(mdev, ODEV, ydev, Xdev, 200, labels=ysib)
    record("sib_as_pos", train(Xtr, ytr, gtr).predict(Xte))

    # C. 难负例
    hard_model = base.predict(Xdev)
    Xtr, ytr, gtr = sample_rows(mdev, ODEV, ydev, Xdev, 200, hard_scores=hard_model, hard_n=50)
    record("hard_neg_model", train(Xtr, ytr, gtr).predict(Xte))

    hard_fused = -Xdev[:, FUSED]
    Xtr, ytr, gtr = sample_rows(mdev, ODEV, ydev, Xdev, 200, hard_scores=hard_fused, hard_n=50)
    record("hard_neg_fused", train(Xtr, ytr, gtr).predict(Xte))

    # 配对 bootstrap vs baseline
    base_rows = {r["qid"]: r for r in rows_by["baseline"]}
    diffs = {}
    for name, rows in rows_by.items():
        if name == "baseline":
            continue
        cur = {r["qid"]: r for r in rows}
        qids = sorted(set(base_rows) & set(cur))
        diffs[name] = {}
        for metric in ("ndcg@10", "recall@10", "recall@100"):
            d, lo, hi = paired_bootstrap([cur[q][metric] for q in qids],
                                         [base_rows[q][metric] for q in qids], n_boot=2000, seed=42)
            diffs[name][metric] = {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

    result = {"sibling_stats": sib_stat, "variants": variants, "diff_vs_baseline": diffs}
    json.dump(result, open(OUT / "three_ideas.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"{'variant':18s} {'nDCG@10':>8s} {'R@10':>7s} {'R@100':>7s}")
    for name, v in variants.items():
        print(f"{name:18s} {v['ndcg@10']:8.4f} {v['recall@10']:7.4f} {v['recall@100']:7.4f}")
    print("siblings:", sib_stat)
    for name, d in diffs.items():
        print(f"{name:18s} dNDCG={d['ndcg@10']['diff']:+.4f} [{d['ndcg@10']['lo']:+.4f},{d['ndcg@10']['hi']:+.4f}]")


if __name__ == "__main__":
    main()
