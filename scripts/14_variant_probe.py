"""步骤 14：五个候选改进的可行性探针。

    python scripts/14_variant_probe.py --task bm25

任务：
  bm25   在 dev 查询上网格调 k1/b（只评 BM25 单路，复用已保存的词表）
  rrf    在 test 上对比加权 min-max 与 RRF（含 tie-break 后的新 concept 顺序）
  quota  候选池“按通道配额” vs 当前“最大归一化分数”的 pool_recall / 组成
  fn     用 title 近似同帖，统计池内“假负例”规模及其排名
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, save_json, set_seed  # noqa: E402

log = get_logger("14_variant")


def _gold_rank(ranked: list[str], gold: list[str]) -> int:
    for i, d in enumerate(ranked):
        if d in gold:
            return i + 1
    return 0


def _ndcg10(rank: int) -> float:
    return 1.0 / np.log2(rank + 1) if 1 <= rank <= 10 else 0.0


def task_bm25(cfg: Config, n: int) -> dict:
    retriever = Retriever(cfg)
    bm = retriever.bm25
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    docs = pd.read_parquet(processed / "docs.parquet", columns=["text"])
    t0 = time.time()
    tf = bm.vectorizer.transform(docs["text"].tolist()).tocsr()
    log.info("重建词频矩阵: %s，%.1fs", tf.shape, time.time() - t0)

    n_docs, n_terms = tf.shape
    df = np.bincount(tf.indices, minlength=n_terms).astype(np.float32)
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
    avgdl = float(dl.mean())
    rows = np.repeat(np.arange(n_docs, dtype=np.int32), np.diff(tf.indptr))

    queries = pd.read_parquet(processed / "queries_dev.parquet")
    queries = queries.sample(n=min(n, len(queries)), random_state=int(cfg.get("seed", 42)))
    qmat = bm.vectorizer.transform(queries["text"].tolist())
    doc_index = {d: i for i, d in enumerate(bm.doc_ids)}
    gold_idx = [[doc_index[d] for d in _as_list(g) if d in doc_index] for g in queries["gold"]]

    grid = [(0.9, 0.85), (1.2, 0.75), (1.2, 0.85), (1.2, 0.9), (1.2, 0.95), (1.2, 1.0),
            (1.5, 0.9), (1.5, 0.95)]
    records = []
    for k1, b in grid:
        denom = tf.data + k1 * (1.0 - b + b * dl[rows] / avgdl)
        vals = idf[tf.indices] * tf.data * (k1 + 1.0) / np.maximum(denom, 1e-9)
        M = sparse.csr_matrix((vals.astype(np.float32), tf.indices.copy(), tf.indptr.copy()), shape=tf.shape)
        scores = np.asarray((M @ qmat.T).todense())  # (n_docs, n_queries)
        ndcgs, r100 = [], []
        for qi, gidx in enumerate(gold_idx):
            col = scores[:, qi]
            top = np.argpartition(-col, 100)[:100]
            order = top[np.argsort(-col[top])]
            rank = next((r + 1 for r, i in enumerate(order) if i in gidx), 0)
            ndcgs.append(_ndcg10(rank))
            r100.append(1.0 if rank and rank <= 100 else 0.0)
        rec = {"k1": k1, "b": b, "ndcg@10": round(float(np.mean(ndcgs)), 4),
               "recall@100": round(float(np.mean(r100)), 4)}
        log.info("k1=%.1f b=%.2f -> nDCG@10=%.4f R@100=%.4f", k1, b, rec["ndcg@10"], rec["recall@100"])
        records.append(rec)
    best = max(records, key=lambda r: (r["ndcg@10"], r["recall@100"]))
    return {"n": len(queries), "grid": records, "best": best,
            "baseline": next(r for r in records if r["k1"] == 1.2 and r["b"] == 0.75)}


def _rrf(runs: dict[str, list[tuple[str, float]]], k: int = 60,
         weights: dict[str, float] | None = None) -> list[tuple[str, float]]:
    agg: dict[str, float] = {}
    for name, run in runs.items():
        w = (weights or {}).get(name, 1.0)
        for r, (doc, _) in enumerate(run):
            agg[doc] = agg.get(doc, 0.0) + w / (k + r + 1)
    return sorted(agg.items(), key=lambda kv: -kv[1])


def task_rrf(cfg: Config, n: int) -> dict:
    retriever = Retriever(cfg)
    queries = pd.read_parquet(cfg.path("processed") / "mse" / "queries_test.parquet")
    queries = queries.sample(n=min(n, len(queries)), random_state=int(cfg.get("seed", 42)))
    w = {k: float(v) for k, v in (cfg.get("retrieve.weights") or {}).items()}
    rows = {"weighted": [], "rrf": [], "rrf_eq": []}
    t0 = time.time()
    for i, row in enumerate(queries.itertuples(index=False), 1):
        runs = retriever.search_components(row.text, _as_list(row.tags))
        gold = _as_list(row.gold)
        grades = {d: 1.0 for d in gold}
        ranked = {
            "weighted": [d for d, _ in retriever.fuse(runs, ["bm25", "dense", "concept"])],
            "rrf": [d for d, _ in _rrf(runs, 60, w)],
            "rrf_eq": [d for d, _ in _rrf(runs, 60, None)],
        }
        for key, ids in ranked.items():
            rows[key].append(metrics_for_query(ids, gold, grades, [10, 100]))
        if i % 100 == 0:
            log.info("rrf 已处理 %d/%d", i, len(queries))
    out = {k: {m: round(float(np.mean([r[m] for r in v])), 4) for m in v[0]} for k, v in rows.items()}
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


def _norm(run: list[tuple[str, float]]) -> dict[str, float]:
    hi = max(s for _, s in run)
    lo = min(s for _, s in run)
    span = hi - lo
    return {d: (s - lo) / span if span > 1e-9 else 1.0 for d, s in run}


def _pool_max(runs: dict[str, list[tuple[str, float]]], size: int) -> list[str]:
    score: dict[str, float] = {}
    for run in runs.values():
        for d, s in _norm(run).items():
            score[d] = max(score.get(d, -1.0), s)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:size]]


def _pool_quota(runs: dict[str, list[tuple[str, float]]], alloc: dict[str, int], size: int) -> list[str]:
    chosen, seen = [], set()
    for name in ("bm25", "concept", "dense"):
        for d, _ in runs.get(name, [])[: alloc.get(name, 0)]:
            if d not in seen:
                seen.add(d)
                chosen.append(d)
    if len(chosen) < size:
        score: dict[str, float] = {}
        for run in runs.values():
            for d, s in _norm(run).items():
                if d not in seen:
                    score[d] = max(score.get(d, -1.0), s)
        chosen += [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[: size - len(chosen)]]
    return chosen[:size]


def task_quota(cfg: Config, n: int) -> dict:
    retriever = Retriever(cfg)
    queries = pd.read_parquet(cfg.path("processed") / "mse" / "queries_test.parquet")
    queries = queries.sample(n=min(n, len(queries)), random_state=int(cfg.get("seed", 42)))
    schemes = {
        "max_score": None,
        "quota_500_500_500": {"bm25": 500, "concept": 500, "dense": 500},
        "quota_700_600_200": {"bm25": 700, "concept": 600, "dense": 200},
        "quota_400_900_200": {"bm25": 400, "concept": 900, "dense": 200},
    }
    hits = {k: 0 for k in schemes}
    comps = {k: Counter() for k in schemes}
    for i, row in enumerate(queries.itertuples(index=False), 1):
        runs = retriever.search_components(row.text, _as_list(row.tags))
        gold = set(_as_list(row.gold))
        for name, alloc in schemes.items():
            pool = _pool_max(runs, 1500) if alloc is None else _pool_quota(runs, alloc, 1500)
            hits[name] += int(bool(gold & set(pool)))
            first = {}
            for ch in ("bm25", "concept", "dense"):
                for d, _ in runs.get(ch, []):
                    first.setdefault(d, ch)
            for d in pool:
                comps[name][first.get(d, "fill")] += 1
        if i % 100 == 0:
            log.info("quota 已处理 %d/%d", i, len(queries))
    return {
        "n": len(queries),
        "pool_recall": {k: round(v / max(1, len(queries)), 4) for k, v in hits.items()},
        "composition": {k: {c: round(v / max(1, sum(cc.values())), 3) for c, v in cc.items()}
                        for k, cc in comps.items()},
    }


def task_fn(cfg: Config, n: int) -> dict:
    retriever = Retriever(cfg)
    processed = cfg.path("processed") / "mse"
    docs = pd.read_parquet(processed / "docs.parquet", columns=["doc_id", "title"])
    title = dict(zip(docs["doc_id"], docs["title"]))
    queries = pd.read_parquet(processed / "queries_test.parquet")
    queries = queries.sample(n=min(n, len(queries)), random_state=int(cfg.get("seed", 42)))
    stats = {"n": len(queries), "queries_with_same_title_in_pool": 0,
             "same_title_docs_in_pool": 0, "same_title_above_gold": 0, "pool_recall": 0}
    for row in queries.itertuples(index=False):
        runs = retriever.search_components(row.text, _as_list(row.tags))
        pool = _pool_max(runs, 1500)
        gold = set(_as_list(row.gold))
        g = next(iter(gold))
        gt = title.get(g)
        sib = [d for d in pool if d not in gold and title.get(d) == gt]
        stats["same_title_docs_in_pool"] += len(sib)
        stats["queries_with_same_title_in_pool"] += int(bool(sib))
        stats["pool_recall"] += int(bool(gold & set(pool)))
        if sib:
            fused = retriever.fuse(runs, ["bm25", "dense", "concept"])
            fused_ids = [d for d, _ in fused]
            g_rank = fused_ids.index(g) if g in fused_ids else 10**9
            stats["same_title_above_gold"] += sum(
                1 for d in sib if d in fused_ids and fused_ids.index(d) < g_rank
            )
    stats["pool_recall"] = round(stats["pool_recall"] / max(1, len(queries)), 4)
    return stats


def task_prf(cfg: Config, n: int) -> dict:
    """Rocchio/RM3 伪相关反馈：BM25 首轮 top-k 文档的加权词分布扩展查询。"""
    retriever = Retriever(cfg)
    bm = retriever.bm25
    M = bm.matrix.tocsr()
    names = bm.vectorizer.get_feature_names_out()
    fml_mask = np.array([t.startswith("fml") for t in names])
    processed = cfg.path("processed") / "mse"
    queries = pd.read_parquet(processed / "queries_dev.parquet")
    queries = queries.sample(n=min(n, len(queries)), random_state=int(cfg.get("seed", 42)))
    qmat = bm.vectorizer.transform(queries["text"].tolist()).tocsr()
    doc_index = {d: i for i, d in enumerate(bm.doc_ids)}
    gold_idx = [[doc_index[d] for d in _as_list(g) if d in doc_index] for g in queries["gold"]]

    configs = [(3, 0.05), (5, 0.05), (5, 0.1), (5, 0.2), (10, 0.1), (10, 0.2)]
    res = {f"k{k}_b{beta}": {"ndcg": [], "r100": [], "win": 0, "loss": 0, "n_exp": []}
           for k, beta in configs}
    base_nd, base_r = [], []
    for qi in range(len(queries)):
        qv = qmat[qi]
        s = np.asarray((M @ qv.T).todense()).ravel()
        top = np.argpartition(-s, 100)[:100]
        order = top[np.argsort(-s[top])]
        rank = next((j + 1 for j, i in enumerate(order) if i in gold_idx[qi]), 0)
        base_nd.append(_ndcg10(rank))
        base_r.append(1.0 if rank and rank <= 100 else 0.0)

        topk = np.argpartition(-s, 20)[:20]
        topk = topk[np.argsort(-s[topk])]
        w = s[topk].astype(np.float64)
        w = w / max(w.sum(), 1e-9)
        rows = M[topk]
        norms = np.sqrt(np.asarray(rows.multiply(rows).sum(axis=1)).ravel()) + 1e-9
        rows = sparse.diags(1.0 / norms) @ rows
        f = np.asarray((sparse.diags(w) @ rows).sum(axis=0)).ravel()
        f[fml_mask] = 0.0
        f[qv.indices] = 0.0
        qv_norm = qv / (np.linalg.norm(qv.data) + 1e-9)
        for k, beta in configs:
            if f.max() <= 0:
                continue
            idx = np.argpartition(-f, min(k, len(f) - 1))[:k]
            fk = np.zeros_like(f)
            fk[idx] = f[idx]
            fk = fk / (np.linalg.norm(fk) + 1e-9)
            q2 = qv_norm + beta * fk
            s2 = np.asarray(M @ q2.reshape(-1, 1)).ravel()
            top2 = np.argpartition(-s2, 100)[:100]
            order2 = top2[np.argsort(-s2[top2])]
            r2 = next((j + 1 for j, i in enumerate(order2) if i in gold_idx[qi]), 0)
            rec = res[f"k{k}_b{beta}"]
            rec["ndcg"].append(_ndcg10(r2))
            rec["r100"].append(1.0 if r2 and r2 <= 100 else 0.0)
            rec["n_exp"].append(int((fk > 0).sum()))
            if _ndcg10(r2) > _ndcg10(rank):
                rec["win"] += 1
            elif _ndcg10(r2) < _ndcg10(rank):
                rec["loss"] += 1
        if (qi + 1) % 50 == 0:
            log.info("prf 已处理 %d/%d", qi + 1, len(queries))
    return {
        "n": len(queries),
        "baseline": {"ndcg@10": round(float(np.mean(base_nd)), 4),
                     "recall@100": round(float(np.mean(base_r)), 4)},
        "configs": {k: {"ndcg@10": round(float(np.mean(v["ndcg"])), 4),
                        "recall@100": round(float(np.mean(v["r100"])), 4),
                        "win": v["win"], "loss": v["loss"],
                        "avg_exp_terms": round(float(np.mean(v["n_exp"])), 1)}
                    for k, v in res.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["bm25", "rrf", "quota", "fn", "prf"])
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    set_seed(int(cfg.get("seed", 42)))
    if args.task == "bm25":
        result = task_bm25(cfg, args.n)
    elif args.task == "rrf":
        result = task_rrf(cfg, args.n)
    elif args.task == "quota":
        result = task_quota(cfg, args.n)
    elif args.task == "prf":
        result = task_prf(cfg, args.n)
    else:
        result = task_fn(cfg, args.n)
    print(f"\n## {args.task}\n")
    print(result)
    save_json(args.out or str(ROOT / "diagnosis_out" / f"variant_{args.task}.json"), result)


if __name__ == "__main__":
    main()
