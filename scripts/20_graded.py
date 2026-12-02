"""Graded relevance experiment.

Builds 0/1/2 labels (gold=2, accepted same-thread answer=1) from the raw MSE
dump, retrains LambdaMART with `label_gain=[0,1,3]` on the RRF-1500 pool and
compares against the existing binary-label model on both graded and binary
nDCG.  Run:

    python scripts/20_graded.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.graded import build_doc_accepted, build_grades, grade_stats  # noqa: E402
from mathrag.utils import get_logger, save_json  # noqa: E402

log = get_logger("graded_exp")
KS = [10, 100]


def load_split(split: str, depth: int, pool: int):
    path = ROOT / "diagnosis_out" / "cache" / f"{split}_d{depth}_p{pool}_n0_rrf.joblib"
    X, y, meta = joblib.load(path)
    return X, y, meta


def prepare_grades(cfg: Config, scope: str):
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    docs = pd.read_parquet(processed / "docs.parquet", columns=["doc_id", "title", "text"])
    accepted = build_doc_accepted(
        ROOT / "data" / "raw" / "mse", docs, processed / "doc_accepted.parquet"
    )
    doc_title = dict(zip(docs["doc_id"], docs["title"]))
    qdev = pd.read_parquet(processed / "queries_dev.parquet")
    qtest = pd.read_parquet(processed / "queries_test.parquet")
    return (
        build_grades(qdev, doc_title, accepted, scope=scope),
        build_grades(qtest, doc_title, accepted, scope=scope),
    )


def make_labels(meta: list[dict], grades: dict[str, dict[str, float]]) -> list[np.ndarray]:
    out = []
    for m in meta:
        gmap = grades[m["qid"]]
        out.append(np.asarray([gmap.get(doc, 0.0) for doc in m["ids"]], dtype=np.float32))
    return out


def sample_rows(X: np.ndarray, meta, ys, neg_per_query: int, seed: int):
    """Sample per query and return globally-indexed rows (relative idx + offset)."""
    rng = np.random.default_rng(seed)
    parts_x, labs, groups = [], [], []
    start = 0
    for m, y in zip(meta, ys):
        n = len(y)
        pos = np.flatnonzero(y > 0)
        neg = np.flatnonzero(y == 0)
        if len(pos) == 0:
            start += n
            continue
        sel = neg if len(neg) <= neg_per_query else rng.choice(neg, size=neg_per_query, replace=False)
        take = np.concatenate([pos, sel]).astype(np.int64)
        parts_x.append(X[start + take])
        labs.append(y[take])
        groups.append(len(take))
        start += n
    return np.vstack(parts_x), np.concatenate(labs), groups


def rank_all(meta: list[dict], scores: np.ndarray) -> list[list[str]]:
    ranked = []
    off = 0
    for m in meta:
        n = len(m["ids"])
        s = scores[off:off + n]
        off += n
        order = np.argsort(-s)
        ranked.append([m["ids"][i] for i in order])
    return ranked


def evaluate(ranked: list[list[str]], meta: list[dict], grades) -> dict[str, list[float]]:
    rows: dict[str, list[float]] = {}
    for ids, m in zip(ranked, meta):
        gold = m["gold"]
        binary = {gold[0]: 1.0} if gold else {}
        b = metrics_for_query(ids, gold, binary, KS)
        g = metrics_for_query(ids, gold, grades[m["qid"]], KS)
        for k, v in b.items():
            rows.setdefault("binary_" + k, []).append(v)
        for k, v in g.items():
            rows.setdefault("graded_" + k, []).append(v)
    return rows


def mean(rows, key):
    xs = rows.get(key, [])
    return float(np.mean(xs)) if xs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=4000)
    ap.add_argument("--pool", type=int, default=1500)
    ap.add_argument("--neg", type=int, default=200)
    ap.add_argument("--trees", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--sibling-scope", choices=["accepted", "all"], default="accepted")
    ap.add_argument("--out-dir", default="diagnosis_out/graded")
    args = ap.parse_args()

    cfg = Config.load(args.config, ROOT)
    t0 = time.time()
    grades_dev, grades_test = prepare_grades(cfg, args.sibling_scope)
    log.info("grades dev: %s", grade_stats(grades_dev))
    log.info("grades test: %s", grade_stats(grades_test))

    X_dev, _, meta_dev = load_split("dev", args.depth, args.pool)
    X_test, _, meta_test = load_split("test", args.depth, args.pool)
    ys_dev = make_labels(meta_dev, grades_dev)

    n_missing = sum(1 for m, y in zip(meta_dev, ys_dev) if y.max() < 2.0)
    log.info("dev 查询 %d, 池内无 grade-2 的查询 %d", len(meta_dev), n_missing)

    X_train, y_train, groups = sample_rows(X_dev, meta_dev, ys_dev, args.neg, args.seed)
    log.info("训练行 %d, 组 %d, 平均组大小 %.1f, 正例率 %.3f",
             len(y_train), len(groups), len(y_train) / len(groups), float(y_train.mean()))

    params = dict(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=20,
        lambdarank_truncation_level=20,
        label_gain=[0.0, 1.0, 3.0],
        verbose=-1,
        num_threads=2,
        seed=args.seed,
    )
    ds = lgb.Dataset(X_train, label=y_train, group=groups, free_raw_data=False)
    booster = lgb.train(params, ds, num_boost_round=args.trees)
    log.info("graded 模型训练完成 (%.0fs)", time.time() - t0)

    # Binary-label baseline: the deployed step3_rrf LambdaMART.
    binary_path = ROOT / "diagnosis_out" / "step3_rrf" / "lambdamart.txt"
    binary_model = lgb.Booster(model_str=binary_path.read_text(encoding="utf-8"))

    scores_bin = binary_model.predict(X_test)
    scores_grd = booster.predict(X_test)
    rows_bin = evaluate(rank_all(meta_test, scores_bin), meta_test, grades_test)
    rows_grd = evaluate(rank_all(meta_test, scores_grd), meta_test, grades_test)

    table = {
        "binary_model": {k: mean(rows_bin, k) for k in rows_bin},
        "graded_model": {k: mean(rows_grd, k) for k in rows_grd},
    }
    d_graded, lo, hi = paired_bootstrap(rows_grd["graded_ndcg@10"], rows_bin["graded_ndcg@10"])
    d_binary, blo, bhi = paired_bootstrap(rows_grd["binary_ndcg@10"], rows_bin["binary_ndcg@10"])

    result = {
        "n_queries": len(meta_test),
        "sibling_scope": args.sibling_scope,
        "grade_stats_test": grade_stats(grades_test),
        "table": table,
        "paired_graded_ndcg@10": {"diff": d_graded, "lo": lo, "hi": hi},
        "paired_binary_ndcg@10": {"diff": d_binary, "lo": blo, "hi": bhi},
    }
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "graded_test.json", result)

    print("\n| model | binary nDCG@10 | graded nDCG@10 | binary R@10 | binary R@100 | binary MRR@10 |")
    print("|---|---|---|---|---|---|")
    for name, r in table.items():
        print(f"| {name} | {r['binary_ndcg@10']:.4f} | {r['graded_ndcg@10']:.4f} | "
              f"{r['binary_recall@10']:.4f} | {r['binary_recall@100']:.4f} | {r['binary_mrr@10']:.4f} |")
    print(f"\n graded nDCG@10 delta (graded - binary model): {d_graded:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f" binary nDCG@10 delta (graded - binary model): {d_binary:+.4f} [{blo:+.4f}, {bhi:+.4f}]")
    log.info("结果 -> %s", out / "graded_test.json")


if __name__ == "__main__":
    main()
