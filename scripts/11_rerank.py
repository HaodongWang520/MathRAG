"""步骤 11：三路召回并集候选池 + 梯度提升树重排（learning-to-rank）。

    python scripts/11_rerank.py

在 dev 上采样负例训练（可选先做超参小网格，只用 dev 内部切分，不碰 test），
在 test 上评测；结果写成 results/mse_hybrid_rerank_test.json，07_report.py
会自动把它并进主表。消融：去掉标签特征、去掉排名/分数特征。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import aggregate, by_group, metrics_for_query  # noqa: E402
from mathrag.rerank import FEATURES, RANK_FEATURES, TAG_FEATURES, build_dataset  # noqa: E402
from mathrag.retrieve import Retriever  # noqa: E402
from mathrag.utils import get_logger, save_json, set_seed  # noqa: E402

log = get_logger("11_rerank")

MEASURES = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]


def _per_query(meta: list[dict], order: list[list[str]]) -> list[dict]:
    rows = []
    for m, ranked in zip(meta, order):
        gold = list(m["gold"])
        grades = {d: 1.0 for d in gold}
        metrics = metrics_for_query(ranked, gold, grades, [10, 100])
        metrics["qid"] = str(m["qid"])
        metrics["qtype"] = str(m["qtype"])
        metrics["top10"] = ranked[:10]
        metrics["hit"] = any(d in grades for d in ranked[:10])
        rows.append(metrics)
    return rows


def _order_from_scores(meta: list[dict], scores: np.ndarray) -> list[list[str]]:
    order, start = [], 0
    for m in meta:
        n = len(m["ids"])
        part = scores[start:start + n]
        start += n
        idx = np.argsort(-part)
        order.append([m["ids"][i] for i in idx])
    return order


def _ndcg(rows: list[dict]) -> float:
    return float(np.mean([r["ndcg@10"] for r in rows])) if rows else 0.0


def _pool_recall(meta: list[dict]) -> float:
    hits = sum(1 for m in meta if any(g in m["ids"] for g in m["gold"]))
    return round(hits / max(1, len(meta)), 4)


def _sample_rows(X: np.ndarray, y: np.ndarray, meta: list[dict],
                 neg_per_query: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每条查询保留全部正例 + 采样 neg_per_query 个负例，正例按负例数加权。"""
    parts_x, parts_y, parts_w = [], [], []
    start = 0
    for m in meta:
        n = len(m["ids"])
        xx, yy = X[start:start + n], y[start:start + n]
        start += n
        pos = np.where(yy == 1)[0]
        neg = np.where(yy == 0)[0]
        if neg_per_query > 0 and len(neg) > neg_per_query:
            neg = rng.choice(neg, neg_per_query, replace=False)
        keep = np.concatenate([pos, neg])
        w = np.ones(len(keep), dtype=np.float32)
        w[: len(pos)] = float(max(1, neg_per_query))
        parts_x.append(xx[keep])
        parts_y.append(yy[keep])
        parts_w.append(w)
    return np.vstack(parts_x), np.concatenate(parts_y), np.concatenate(parts_w)


def _fit(params: dict, X: np.ndarray, y: np.ndarray, w: np.ndarray,
         seed: int) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        random_state=seed, early_stopping=False, **params
    )
    model.fit(X, y, sample_weight=w)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--train-n", type=int, default=0, help="dev 训练查询数，0 表示全部")
    parser.add_argument("--test-n", type=int, default=0, help="test 查询数，0 表示全部")
    parser.add_argument("--depth", type=int, default=0, help="每路召回深度，0 表示用配置")
    parser.add_argument("--pool", type=int, default=0, help="重排候选池大小，0 表示用配置")
    parser.add_argument("--neg-per-query", type=int, default=0, help="负例采样数，0 表示用配置")
    parser.add_argument("--no-tune", action="store_true", help="跳过超参小网格")
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--out-dir", default="", help="结果目录，默认 results")
    parser.add_argument("--model-out", default="", help="模型输出路径，默认 processed/mse/rerank_model.pkl")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    out_dir = Path(args.out_dir) if args.out_dir else cfg.path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("dataset.name", "mse") != "mse":
        raise SystemExit("重排只对 mse 实现了")
    depth = args.depth or int(cfg.get("retrieve.depth", 2000))
    pool = args.pool or int(cfg.get("rerank.pool", 500))
    neg_per_query = args.neg_per_query if args.neg_per_query > 0 else int(cfg.get("rerank.neg_per_query", 150))
    retriever = Retriever(cfg)
    log.info("depth=%d pool=%d neg_per_query=%d", depth, pool, neg_per_query)

    log.info("构建 dev 训练集 ...")
    X_dev, y_dev, meta_dev = build_dataset(
        cfg, retriever, "dev", n=(args.train_n or None), depth=depth, pool=pool
    )
    if len(y_dev) == 0 or y_dev.sum() == 0:
        raise SystemExit("训练集没有正例，检查 dev 查询与索引是否匹配")
    log.info("dev 候选池含金标比例 pool_recall=%.4f", _pool_recall(meta_dev))

    rng = np.random.default_rng(seed)
    grid = [
        dict(max_iter=150, learning_rate=0.06, max_depth=None),
        dict(max_iter=150, learning_rate=0.1, max_depth=None),
        dict(max_iter=300, learning_rate=0.08, max_depth=None),
        dict(max_iter=300, learning_rate=0.1, max_depth=None),
        dict(max_iter=150, learning_rate=0.1, max_depth=4),
        dict(max_iter=300, learning_rate=0.1, max_depth=4),
    ]
    best_params = dict(max_iter=300, learning_rate=0.08, max_depth=None)

    if not args.no_tune and len(meta_dev) >= 400:
        slices = []
        start = 0
        for m in meta_dev:
            n = len(m["ids"])
            slices.append((start, start + n))
            start += n
        qidx = rng.permutation(len(meta_dev))
        n_train = int(len(qidx) * 0.75)
        idx_tr, idx_va = qidx[:n_train], qidx[n_train:]
        meta_tr = [meta_dev[i] for i in idx_tr]
        meta_va = [meta_dev[i] for i in idx_va]

        def _gather(idxs):
            xs, ys = [], []
            for i in idxs:
                s, e = slices[i]
                xs.append(X_dev[s:e])
                ys.append(y_dev[s:e])
            return np.vstack(xs), np.concatenate(ys)

        X_tr, y_tr = _gather(idx_tr)
        X_tr, y_tr, w_tr = _sample_rows(X_tr, y_tr, meta_tr, neg_per_query, rng)
        X_va, _ = _gather(idx_va)

        best = (-1.0, None)
        for params in grid:
            model = _fit(params, X_tr, y_tr, w_tr, seed)
            probs = model.predict_proba(X_va)[:, 1]
            rows = _per_query(meta_va, _order_from_scores(meta_va, probs))
            ndcg = _ndcg(rows)
            log.info("params=%s dev-valid nDCG@10=%.4f", params, ndcg)
            if ndcg > best[0]:
                best = (ndcg, params)
        best_params = best[1]
        log.info("最佳超参 %s（dev-valid nDCG@10=%.4f）", best_params, best[0])

    X_train, y_train, w_train = _sample_rows(X_dev, y_dev, meta_dev, neg_per_query, rng)
    model = _fit(best_params, X_train, y_train, w_train, seed)
    log.info("重排模型训练完成（%d 行，%d 正例）", len(y_train), int(y_train.sum()))

    log.info("构建 test 评测集 ...")
    X_test, _, meta_test = build_dataset(
        cfg, retriever, "test", n=(args.test_n or None), depth=depth, pool=pool
    )
    pool_recall = _pool_recall(meta_test)
    baseline_rows = _per_query(meta_test, [m["ids"] for m in meta_test])
    probs = model.predict_proba(X_test)[:, 1]
    rerank_rows = _per_query(meta_test, _order_from_scores(meta_test, probs))

    ablation = {
        "baseline_pool": round(_ndcg(baseline_rows), 4),
        "rerank_all": round(_ndcg(rerank_rows), 4),
    }
    log.info("pool 基线 nDCG@10=%.4f -> 重排 nDCG@10=%.4f（pool_recall=%.4f）",
             ablation["baseline_pool"], ablation["rerank_all"], pool_recall)

    model_path = Path(args.model_out) if args.model_out else cfg.path("processed") / "mse" / "rerank_model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "depth": depth, "pool": pool,
                 "params": best_params, "neg_per_query": neg_per_query}, model_path)

    if not args.no_ablation:
        keep_tag = [i for i, name in enumerate(FEATURES) if name not in TAG_FEATURES]
        m_tag = _fit(best_params, X_train[:, keep_tag], y_train, w_train, seed)
        rows_tag = _per_query(meta_test, _order_from_scores(meta_test, m_tag.predict_proba(X_test[:, keep_tag])[:, 1]))
        ablation["rerank_no_tag"] = round(_ndcg(rows_tag), 4)

        keep_rank = [i for i, name in enumerate(FEATURES) if name not in RANK_FEATURES]
        m_rank = _fit(best_params, X_train[:, keep_rank], y_train, w_train, seed)
        rows_rank = _per_query(meta_test, _order_from_scores(meta_test, m_rank.predict_proba(X_test[:, keep_rank])[:, 1]))
        ablation["rerank_no_rank"] = round(_ndcg(rows_rank), 4)

        log.info("消融: 去标签特征 %.4f / 去排名分数特征 %.4f",
                 ablation["rerank_no_tag"], ablation["rerank_no_rank"])

    out = {
        "dataset": "mse",
        "split": "test",
        "run": "hybrid_rerank",
        "n_queries": len(rerank_rows),
        "fusion": "union_pool_gbdt",
        "weights": retriever.weights,
        "features": FEATURES,
        "depth": depth,
        "pool": pool,
        "neg_per_query": neg_per_query,
        "params": best_params,
        "n_train_queries": len(meta_dev),
        "pool_recall": pool_recall,
        "metrics": aggregate(rerank_rows, MEASURES),
        "by_qtype": by_group(rerank_rows, "qtype", MEASURES),
        "ablation": ablation,
        "per_query": rerank_rows,
    }
    save_json(out_dir / "mse_hybrid_rerank_test.json", out)

    print(f"{'run':14s} {'nDCG@10':>8s}")
    print(f"{'pool_baseline':14s} {ablation['baseline_pool']:8.4f}")
    print(f"{'rerank':14s} {ablation['rerank_all']:8.4f}")
    if "rerank_no_tag" in ablation:
        print(f"{'no-tag':14s} {ablation['rerank_no_tag']:8.4f}")
    if "rerank_no_rank" in ablation:
        print(f"{'no-rank':14s} {ablation['rerank_no_rank']:8.4f}")
    log.info("结果已写入 %s", out_dir / "mse_hybrid_rerank_test.json")


if __name__ == "__main__":
    main()
