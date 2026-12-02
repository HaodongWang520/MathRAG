"""步骤 22：对比"原模式"与"question+answer 融合模式"的检索结果。

读取两个 06_retrieve 输出目录下的 mse_{run}_test.json，
打印 nDCG@10 / Recall@100 对照，并对 hybrid_all 做逐查询配对 bootstrap。

    python scripts/22_compare_modes.py \
        --orig diagnosis_out/ablation_orig --q diagnosis_out/ablation_q
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.evaluate import paired_bootstrap  # noqa: E402

RUNS = ["bm25", "dense", "concept", "concept_graph", "hybrid_bd", "hybrid_all", "hybrid_all_graph"]
METRICS = ["ndcg@10", "recall@100", "mrr@10"]


def _load(directory: Path, run: str) -> dict | None:
    path = directory / f"mse_{run}_test.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(obj: dict, metric: str) -> float:
    return float(obj["metrics"].get(metric, {}).get("mean", 0.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig", default="diagnosis_out/ablation_orig")
    parser.add_argument("--q", default="diagnosis_out/ablation_q")
    parser.add_argument("--run", default="hybrid_all")
    args = parser.parse_args()

    orig_dir = ROOT / args.orig
    q_dir = ROOT / args.q

    print(f"{'run':18s} {'nDCG@10(orig)':>14s} {'nDCG@10(q)':>11s} {'Δ':>8s} "
          f"{'R@100(orig)':>12s} {'R@100(q)':>9s} {'Δ':>8s}")
    for run in RUNS:
        o, q = _load(orig_dir, run), _load(q_dir, run)
        if not o or not q:
            continue
        d1 = _mean(q, "ndcg@10") - _mean(o, "ndcg@10")
        d2 = _mean(q, "recall@100") - _mean(o, "recall@100")
        print(f"{run:18s} {_mean(o, 'ndcg@10'):14.4f} {_mean(q, 'ndcg@10'):11.4f} {d1:+8.4f} "
              f"{_mean(o, 'recall@100'):12.4f} {_mean(q, 'recall@100'):9.4f} {d2:+8.4f}")

    o, q = _load(orig_dir, args.run), _load(q_dir, args.run)
    if o and q:
        for metric in METRICS:
            a = [float(r[metric]) for r in o["per_query"]]
            b = [float(r[metric]) for r in q["per_query"]]
            diff, lo, hi = paired_bootstrap(b, a)
            print(f"paired {metric:12s} Δ={diff:+.4f} 95% CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
