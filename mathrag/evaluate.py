from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 0.0
    top = set(ranked[:k])
    return len(top & set(gold)) / len(gold)


def mrr_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    gold_set = set(gold)
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in gold_set:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], grades: dict[str, float], k: int) -> float:
    if not grades:
        return 0.0

    def dcg(items: Iterable[float]) -> float:
        return sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(items))

    gains = [grades.get(doc, 0.0) for doc in ranked[:k]]
    ideal = sorted(grades.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    return dcg(gains) / ideal_dcg if ideal_dcg > 0 else 0.0


def metrics_for_query(ranked: list[str], gold: list[str], grades: dict[str, float],
                      ks: list[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, grades, k)
        out[f"mrr@{k}"] = mrr_at_k(ranked, gold, k)
    return out


def bootstrap_ci(values: list[float], n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def aggregate(per_query: list[dict], metric_names: list[str]) -> dict:
    out = {}
    for name in metric_names:
        values = [q[name] for q in per_query if name in q]
        mean, lo, hi = bootstrap_ci(values)
        out[name] = {"mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": len(values)}
    return out


def by_group(per_query: list[dict], group_key: str, metric_names: list[str]) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in per_query:
        groups.setdefault(str(row.get(group_key, "unknown")), []).append(row)
    return {g: aggregate(rows, metric_names) for g, rows in groups.items()}


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """两条 run 的逐查询差值均值及其 95% CI。"""
    da = np.asarray(a, dtype=np.float64)
    db = np.asarray(b, dtype=np.float64)
    n = min(len(da), len(db))
    if n == 0:
        return 0.0, 0.0
    diff = da[:n] - db[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi)
