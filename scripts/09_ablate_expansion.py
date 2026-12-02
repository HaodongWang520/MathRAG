"""步骤 9：图扩展参数消融（预算 / 邻居数 / 是否限制同社区）。

用法：
    python scripts/09_ablate_expansion.py --split dev --n 400
    python scripts/09_ablate_expansion.py --split test --n 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, save_json, set_seed  # noqa: E402

log = get_logger("09_ablate")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    set_seed(int(cfg.get("seed", 42)))
    dataset = cfg.get("dataset.name", "mse")
    if dataset != "mse":
        raise SystemExit("扩展消融只对 mse 有意义")

    processed = cfg.path("processed") / dataset
    queries = pd.read_parquet(processed / f"queries_{args.split}.parquet")
    if args.n and len(queries) > args.n:
        queries = queries.sample(n=args.n, random_state=int(cfg.get("seed", 42)))

    retriever = Retriever(cfg)
    weights = dict(retriever.weights)
    weights["dense"] = 0.0  # 消融只关心 bm25 + concept 两路
    retriever.weights = weights
    log.info("使用权重 %s，查询 %d 条", weights, len(queries))

    base = []
    for row in queries.itertuples(index=False):
        base.append(
            {
                "row": row,
                "bm25": retriever.bm25.search(row.text, retriever.depth),
                "concept": retriever.concept.search(
                    retriever.concept_weights(row.text, _as_list(row.tags), expand=False),
                    retriever.depth,
                ),
            }
        )

    def evaluate(budget: float, top_n: int, same_comm: bool) -> tuple[float, float, list[float]]:
        retriever.expand_budget = budget
        retriever.top_neighbors = top_n
        retriever.same_community = same_comm
        ndcgs, recalls = [], []
        for item in base:
            row = item["row"]
            if budget > 0:
                concept_run = retriever.concept.search(
                    retriever.concept_weights(row.text, _as_list(row.tags), expand=True),
                    retriever.depth,
                )
            else:
                concept_run = item["concept"]
            ranked = [
                doc for doc, _ in retriever.fuse(
                    {"bm25": item["bm25"], "concept": concept_run}, ["bm25", "concept"]
                )
            ][: retriever.depth]
            gold = _as_list(row.gold)
            grades = {doc: 1.0 for doc in gold}
            m = metrics_for_query(ranked, gold, grades, [10, 100])
            ndcgs.append(m["ndcg@10"])
            recalls.append(m["recall@100"])
        return float(np.mean(ndcgs)), float(np.mean(recalls)), ndcgs

    baseline_ndcg, baseline_recall, baseline_series = evaluate(0.0, 0, False)
    rows = [{
        "budget": 0.0, "top_neighbors": 0, "same_community": False,
        "ndcg@10": round(baseline_ndcg, 4), "recall@100": round(baseline_recall, 4),
        "delta_ndcg": 0.0, "ci_low": 0.0, "ci_high": 0.0, "significant": False,
    }]

    for budget in (0.05, 0.1, 0.2, 0.3, 0.5):
        for top_n in (3, 5):
            for same_comm in (True, False):
                ndcg, recall, series = evaluate(budget, top_n, same_comm)
                diff, lo, hi = paired_bootstrap(series, baseline_series)
                rows.append({
                    "budget": budget, "top_neighbors": top_n, "same_community": same_comm,
                    "ndcg@10": round(ndcg, 4), "recall@100": round(recall, 4),
                    "delta_ndcg": round(diff, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                    "significant": bool(lo > 0 or hi < 0),
                })

    out_path = Path(args.out) if args.out else cfg.path("results") / f"expansion_ablation_{args.split}.json"
    save_json(out_path, {
        "dataset": dataset, "split": args.split, "n_queries": len(queries),
        "weights": weights, "rows": rows,
        "note": "budget = 邻居概念总权重 / 原查询概念总权重",
    })

    df = pd.DataFrame(rows).sort_values("ndcg@10", ascending=False)
    headers = list(df.columns)
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for _, item in df.iterrows():
        print("| " + " | ".join(str(item[h]) for h in headers) + " |")
    best = df.iloc[0]
    log.info(
        "最佳: budget=%.2f top_neighbors=%d same_community=%s nDCG@10=%.4f (baseline %.4f)",
        best.budget, best.top_neighbors, best.same_community, best["ndcg@10"], baseline_ndcg,
    )
    log.info("结果已写入 %s", out_path)


if __name__ == "__main__":
    main()
