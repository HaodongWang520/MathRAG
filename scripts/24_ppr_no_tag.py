"""PPR 特征消融：去掉 tag 特征后，PPR 能否补回一部分排序信号。

复用 15_lambdamart 的特征缓存（21 维基线 / 24 维含 PPR），
只做训练与评测，不重建特征。固定 150 棵树，两个变体同协议。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

from mathrag.evaluate import metrics_for_query  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "minilm"
BASE_21 = f"d4000_p1500_n0_rrf_bm25_{BACKEND}"
BASE_24 = f"d4000_p1500_n0_rrf_bm25_{BACKEND}_f24"
TAG_IDX = [9, 10, 11, 12]  # tag_overlap/tag_jaccard/all_tags/tag_idf_sum
KS = [10, 100]


def rank_all(scores: np.ndarray, meta: list[dict]):
    out = []
    start = 0
    for m in meta:
        n = len(m["ids"])
        s = scores[start:start + n]
        start += n
        order = np.argsort(-s)
        out.append(([m["ids"][i] for i in order], list(m["gold"])))
    return out


def evaluate(scores: np.ndarray, meta: list[dict]) -> dict:
    acc = {"ndcg@10": [], "recall@10": [], "recall@100": [], "mrr@10": []}
    for ranked, gold in rank_all(scores, meta):
        grades = {doc: 1.0 for doc in gold}
        m = metrics_for_query(ranked, gold, grades, KS)
        for k in acc:
            acc[k].append(float(m[k]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def train_predict(Xd, yd, metad, Xt, drop: list[int]):
    keep = [i for i in range(Xd.shape[1]) if i not in drop]
    group = [len(m["ids"]) for m in metad]
    model = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", eval_at=[10],
        n_estimators=150, learning_rate=0.05, num_leaves=31,
        min_child_samples=40, feature_fraction=0.9, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=20,
        num_threads=8, seed=42, verbose=-1,
    )
    model.fit(Xd[:, keep], yd, group=group)
    return model.predict(Xt[:, keep])


def main() -> None:
    p21 = CACHE / f"dev_{BASE_21}.joblib"
    p24 = CACHE / f"dev_{BASE_24}.joblib"
    Xd24, yd, metad = joblib.load(p24)
    Xt24, _, metat = joblib.load(CACHE / f"test_{BASE_24}.joblib")
    print("backend", BACKEND, "dev rows", Xd24.shape)

    variants = {"24feat_all": (Xd24, Xt24, []), "24feat_no_tag": (Xd24, Xt24, TAG_IDX)}
    if p21.exists():
        Xd21, _, metad21 = joblib.load(p21)
        Xt21, _, metat21 = joblib.load(CACHE / f"test_{BASE_21}.joblib")
        variants = {
            "21feat_all": (Xd21, Xt21, []),
            "21feat_no_tag": (Xd21, Xt21, TAG_IDX),
            **variants,
        }
    out = {}
    for name, (Xd, Xt, drop) in variants.items():
        scores = train_predict(Xd, yd, metad, Xt, drop)
        m = evaluate(scores, metat)
        out[name] = {k: round(v, 4) for k, v in m.items()}
        print(name, out[name])

    (ROOT / "diagnosis_out" / f"step5_ppr_no_tag_{BACKEND}.json").write_text(
        __import__("json").dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
