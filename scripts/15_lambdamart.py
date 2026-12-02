"""步骤 15：LambdaMART（LightGBM lambdarank）替代 pointwise GBDT 重排。

    python scripts/15_lambdamart.py                 # 全量 dev 训练 + test 评测
    python scripts/15_lambdamart.py --n-dev 200 --n-test 100 --trees 200

与 11_rerank.py 使用完全相同的候选池（depth=4000, pool=1500）和 21 维特征，
唯一区别是训练目标：pointwise 二分类 vs listwise lambdarank。因此差值就是
“损失函数”的净收益。

特征会缓存到 diagnosis_out/cache/，重跑不再重建。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PYLIBS = ROOT / "diagnosis_out" / "pylibs"
if PYLIBS.exists():
    sys.path.insert(0, str(PYLIBS))

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import lightgbm as lgb  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import aggregate, by_group, metrics_for_query  # noqa: E402
from mathrag.rerank import FEATURES, FeatureBuilder  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, save_json, set_seed  # noqa: E402

log = get_logger("15_lambdamart")

MEASURES = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]


def _per_query(meta: list[dict], scores: np.ndarray) -> list[dict]:
    rows, start = [], 0
    for m in meta:
        n = len(m["ids"])
        part = scores[start:start + n]
        start += n
        order = np.argsort(-part)
        ranked = [m["ids"][i] for i in order]
        grades = {d: 1.0 for d in m["gold"]}
        metrics = metrics_for_query(ranked, list(m["gold"]), grades, [10, 100])
        metrics["qid"] = str(m["qid"])
        metrics["qtype"] = str(m["qtype"])
        metrics["hit"] = any(d in grades for d in ranked[:10])
        rows.append(metrics)
    return rows


def _ndcg(rows: list[dict]) -> float:
    return float(np.mean([r["ndcg@10"] for r in rows])) if rows else 0.0


def _pool_recall(meta: list[dict]) -> float:
    return round(sum(1 for m in meta if any(g in m["ids"] for g in m["gold"])) / max(1, len(meta)), 4)


def _build_split(cfg: Config, retriever: Retriever, split: str, n: int, depth: int,
                 pool: int, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    bm25_file = str(cfg.get("retrieve.bm25_file", "bm25.pkl")).replace(".pkl", "")
    dense_backend = str(cfg.get("index.dense.backend", "tfidf"))
    cache = cache_dir / (
        f"{split}_d{depth}_p{pool}_n{n}_{cfg.get('rerank.pool_mode', 'rrf')}_{bm25_file}_{dense_backend}_f{len(FEATURES)}.joblib"
    )
    if cache.exists():
        log.info("加载特征缓存 %s", cache)
        return joblib.load(cache)
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    queries = pd.read_parquet(processed / f"queries_{split}.parquet")
    if n and len(queries) > n:
        queries = queries.sample(n=n, random_state=int(cfg.get("seed", 42)))
    builder = FeatureBuilder(cfg, retriever, depth=depth, pool=pool)
    X_parts, y_parts, meta = [], [], []
    t0 = time.time()
    for i, row in enumerate(queries.itertuples(index=False), 1):
        X, y, ids, gold = builder.build(row)
        if len(ids) == 0:
            continue
        X_parts.append(X)
        y_parts.append(y)
        meta.append({"qid": row.qid, "qtype": getattr(row, "qtype", "unknown"), "ids": ids, "gold": gold})
        if i % 200 == 0:
            log.info("%s: %d/%d 查询, %.0fs", split, i, len(queries), time.time() - t0)
    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int8)
    cache_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump((X, y, meta), cache, compress=0)
    log.info("%s 特征完成: %d 查询 %d 行, %.0fs", split, len(meta), len(y), time.time() - t0)
    return X, y, meta


def _groups(meta: list[dict]) -> list[int]:
    return [len(m["ids"]) for m in meta]


def _sample_train(X: np.ndarray, y: np.ndarray, meta: list[dict], neg_per_query: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, list[int]]:
    parts_x, parts_y, parts_g = [], [], []
    start = 0
    for m in meta:
        n = len(m["ids"])
        xx, yy = X[start:start + n], y[start:start + n]
        start += n
        pos = np.where(yy == 1)[0]
        neg = np.where(yy == 0)[0]
        if neg_per_query > 0 and len(neg) > neg_per_query:
            neg = rng.choice(neg, neg_per_query, replace=False)
        keep = np.sort(np.concatenate([pos, neg]))
        parts_x.append(xx[keep])
        parts_y.append(yy[keep])
        parts_g.append(len(keep))
    return np.vstack(parts_x), np.concatenate(parts_y), parts_g


def _evaluate(model: lgb.Booster, X: np.ndarray, meta: list[dict]) -> tuple[list[dict], float]:
    scores = model.predict(X, num_threads=4)
    rows = _per_query(meta, scores)
    return rows, _ndcg(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--n-dev", type=int, default=0)
    parser.add_argument("--n-test", type=int, default=0)
    parser.add_argument("--depth", type=int, default=4000)
    parser.add_argument("--pool", type=int, default=1500)
    parser.add_argument("--pool-mode", default="", help="rrf | max，空 = 用配置")
    parser.add_argument(
        "--use-question",
        action="store_true",
        help="用 question+answer 融合 BM25 索引（bm25_question.pkl）构建候选池与特征",
    )
    parser.add_argument("--bm25-file", default="", help="直接指定 index 下的 BM25 文件名")
    parser.add_argument("--neg-per-query", type=int, default=200)
    parser.add_argument("--trees", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-refit", action="store_true", help="不把最优轮数回训到全量 dev")
    parser.add_argument("--out-dir", default="diagnosis_out/step2")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    if args.pool_mode:
        cfg.set("rerank.pool_mode", args.pool_mode)
    if args.use_question:
        cfg.set("retrieve.bm25_file", "bm25_question.pkl")
    if args.bm25_file:
        cfg.set("retrieve.bm25_file", args.bm25_file)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "diagnosis_out" / "cache"

    t0 = time.time()
    retriever = Retriever(cfg)
    log.info("索引加载完成 %.1fs", time.time() - t0)

    X_dev, y_dev, meta_dev = _build_split(cfg, retriever, "dev", args.n_dev, args.depth,
                                          args.pool, cache_dir)
    log.info("dev: %d 查询 %d 行 pool_recall=%.4f", len(meta_dev), len(y_dev), _pool_recall(meta_dev))

    rng = np.random.default_rng(seed)
    qidx = rng.permutation(len(meta_dev))
    n_train = int(len(qidx) * 0.75)
    tr_idx, va_idx = np.sort(qidx[:n_train]), np.sort(qidx[n_train:])

    def _offsets(meta):
        off = np.zeros(len(meta) + 1, dtype=np.int64)
        for i, m in enumerate(meta):
            off[i + 1] = off[i] + len(m["ids"])
        return off

    dev_off = _offsets(meta_dev)

    def _gather(idx):
        parts_x, parts_y, parts_m = [], [], []
        for i in idx:
            s, e = dev_off[i], dev_off[i + 1]
            parts_x.append(X_dev[s:e])
            parts_y.append(y_dev[s:e])
            parts_m.append(meta_dev[i])
        return np.vstack(parts_x), np.concatenate(parts_y), parts_m

    X_tr, y_tr, meta_tr = _gather(tr_idx)
    X_va, y_va, meta_va = _gather(va_idx)
    X_tr, y_tr, g_tr = _sample_train(X_tr, y_tr, meta_tr, args.neg_per_query, rng)
    log.info("训练集 %d 行 %d 查询；验证集 %d 行 %d 查询", len(y_tr), len(meta_tr), len(y_va), len(meta_va))

    params = dict(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[10],
        boosting_type="gbdt",
        learning_rate=args.lr,
        num_leaves=args.leaves,
        min_child_samples=40,
        feature_fraction=0.9,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        lambdarank_truncation_level=20,
        verbose=-1,
        num_threads=args.threads,
        seed=seed,
    )
    dtrain = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=FEATURES, free_raw_data=False)
    dvalid = lgb.Dataset(X_va, label=y_va, group=_groups(meta_va), reference=dtrain,
                         feature_name=FEATURES, free_raw_data=False)
    log.info("开始训练 LambdaMART: trees=%d lr=%.2f leaves=%d neg=%d",
             args.trees, args.lr, args.leaves, args.neg_per_query)
    booster = lgb.train(
        params, dtrain, num_boost_round=args.trees, valid_sets=[dvalid], valid_names=["valid"],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)],
    )
    best_iter = booster.best_iteration or args.trees
    valid_ndcg = float(booster.best_score["valid"]["ndcg@10"]) if booster.best_score else float("nan")
    log.info("训练完成: best_iter=%d valid nDCG@10=%.4f", best_iter, valid_ndcg)

    if not args.no_refit:
        X_all, y_all, g_all = _sample_train(X_dev, y_dev, meta_dev, args.neg_per_query, rng)
        log.info("回训全量 dev: %d 行, %d 轮", len(y_all), best_iter)
        dall = lgb.Dataset(X_all, label=y_all, group=g_all, feature_name=FEATURES, free_raw_data=False)
        booster = lgb.train(params, dall, num_boost_round=max(50, int(best_iter * 1.05)))
        log.info("回训完成")

    X_test, y_test, meta_test = _build_split(cfg, retriever, "test", args.n_test, args.depth,
                                             args.pool, cache_dir)
    pool_recall = _pool_recall(meta_test)
    base_rows = _per_query(meta_test, np.zeros(len(y_test)))
    base_ndcg = _ndcg(base_rows)
    rerank_rows, rerank_ndcg = _evaluate(booster, X_test, meta_test)
    log.info("test: pool 基线 %.4f -> LambdaMART %.4f（pool_recall=%.4f）",
             base_ndcg, rerank_ndcg, pool_recall)

    model_path = out_dir / "lambdamart.txt"
    booster.save_model(str(model_path), num_iteration=booster.best_iteration or 0)
    out = {
        "dataset": "mse",
        "split": "test",
        "run": "hybrid_lambdamart",
        "n_queries": len(meta_test),
        "features": FEATURES,
        "depth": args.depth,
        "pool": args.pool,
        "neg_per_query": args.neg_per_query,
        "params": {k: v for k, v in params.items() if k not in ("verbose",)},
        "best_iter": int(best_iter),
        "valid_ndcg10": round(valid_ndcg, 4),
        "n_train_queries": len(meta_dev),
        "pool_recall": pool_recall,
        "baseline_pool_ndcg10": round(base_ndcg, 4),
        "metrics": aggregate(rerank_rows, MEASURES),
        "by_qtype": by_group(rerank_rows, "qtype", MEASURES),
        "per_query": rerank_rows,
    }
    save_json(out_dir / "lambdamart_test.json", out)
    log.info("结果已写入 %s", out_dir / "lambdamart_test.json")
    print(f"{'run':16s} {'nDCG@10':>8s}")
    print(f"{'pool_baseline':16s} {base_ndcg:8.4f}")
    print(f"{'lambdamart':16s} {rerank_ndcg:8.4f}")


if __name__ == "__main__":
    main()
