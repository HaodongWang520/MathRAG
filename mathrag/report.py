from __future__ import annotations

from pathlib import Path

from .evaluate import paired_bootstrap
from .utils import load_json

METRICS = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]


def _fmt(cell: dict) -> str:
    if not cell:
        return "-"
    return f"{cell['mean']:.4f} [{cell['ci_low']:.4f}, {cell['ci_high']:.4f}]"


def _metric_columns(runs: dict[str, dict]) -> list[str]:
    available = set()
    for data in runs.values():
        available.update(data.get("metrics", {}).keys())
    return [m for m in METRICS if m in available]


def load_runs(results_dir: Path, dataset: str, split: str) -> dict[str, dict]:
    runs = {}
    for path in sorted(Path(results_dir).glob(f"{dataset}_*_{split}.json")):
        data = load_json(path)
        runs[data["run"]] = data
    return runs


def markdown_table(runs: dict[str, dict]) -> str:
    metrics = _metric_columns(runs)
    header = "| run | " + " | ".join(metrics) + " | 查询数 |"
    sep = "|" + "---|" * (len(metrics) + 2)
    lines = [header, sep]
    for name, data in runs.items():
        cells = [_fmt(data["metrics"].get(m, {})) for m in metrics]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {data['n_queries']} |")
    return "\n".join(lines)


def qtype_table(runs: dict[str, dict], run_names: list[str] | None = None,
                metric: str = "ndcg@10") -> str:
    """按查询类型横向比较多个 run，看概念路到底在哪类查询上起作用。"""
    names = [name for name in (run_names or ["bm25", "concept", "hybrid_all"]) if name in runs]
    if not names:
        return ""
    qtypes = sorted({qt for name in names for qt in runs[name].get("by_qtype", {})})
    header = "| qtype | " + " | ".join(names) + " |"
    lines = [header, "|" + "---|" * (len(names) + 1)]
    for qtype in qtypes:
        cells = []
        for name in names:
            cell = runs[name].get("by_qtype", {}).get(qtype, {}).get(metric, {})
            cells.append(f"{cell['mean']:.4f}" if cell else "-")
        lines.append(f"| {qtype} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_comparison(runs: dict[str, dict], a: str, b: str, metric: str = "ndcg@10") -> str:
    if a not in runs or b not in runs:
        return ""
    qa = {row["qid"]: row.get(metric, 0.0) for row in runs[a]["per_query"]}
    qb = {row["qid"]: row.get(metric, 0.0) for row in runs[b]["per_query"]}
    shared = [qid for qid in qa if qid in qb]
    if not shared:
        return ""
    mean, lo, hi = paired_bootstrap([qa[q] for q in shared], [qb[q] for q in shared])
    sig = "显著" if lo > 0 or hi < 0 else "不显著"
    return (
        f"{a} - {b} 的 {metric} 差值: {mean:+.4f}，"
        f"95% CI [{lo:+.4f}, {hi:+.4f}]，{sig}"
    )
