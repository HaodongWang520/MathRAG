"""步骤 32：不用 MiniLM，只把"图搜索"接进原来的三路召回——池侧效果。

图搜索通道 G：查询概念 → 概念图 PPR（NPMI 加权 / PMI 对照）→ 概念权重 → 概念索引召回。
在加权 RRF 里给 G 一个权重 w，看池召回与前 K 天花板怎么变。

    python scripts/32_graph_recall.py --n 300
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.retrieve import Retriever  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "graph_recall"
RRF_K = 60
KS = [10, 25, 50]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def npmi_graph(neighbors, df, n_docs, thresh=0.2, top_k=20):
    out = {}
    for a, lst in neighbors.items():
        pa = max(df.get(a, 1), 1) / n_docs
        keep = []
        for b, w in lst:
            pb = max(df.get(b, 1), 1) / n_docs
            pab = min(np.exp(w) * pa * pb, min(pa, pb))
            pab = max(pab, 1e-12)
            v = w / (-np.log(pab))
            if v >= thresh:
                keep.append((b, float(v)))
        out[a] = sorted(keep, key=lambda x: -x[1])[:top_k]
    return out


def build_adj(neighbors, vocab):
    n = len(vocab)
    A = np.zeros((n, n), dtype=np.float64)
    for a, lst in neighbors.items():
        if a not in vocab:
            continue
        i = vocab[a]
        for b, w in lst:
            j = vocab.get(b)
            if j is None:
                continue
            A[i, j] = max(A[i, j], w)
            A[j, i] = max(A[j, i], w)
    rs = A.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return A / rs


def ppr(adj, seed_idx, alpha=0.85, iters=30):
    n = adj.shape[0]
    e = np.zeros(n)
    for i, wv in seed_idx:
        e[i] = wv
    if e.sum() <= 0:
        return e
    e /= e.sum()
    p = e.copy()
    for _ in range(iters):
        p = alpha * (adj.T @ p) + (1 - alpha) * e
    return p


def wrrf(runs, weights, depth):
    scores = defaultdict(float)
    for name, w in weights.items():
        lst = runs.get(name) or []
        for rank, (doc, _) in enumerate(lst[:depth]):
            scores[doc] += w / (RRF_K + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


def ceiling(ranked, gold, ks=KS):
    return {k: 1.0 if gold & set([d for d, _ in ranked[:k]]) else 0.0 for k in ks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--depth", type=int, default=4000)
    ap.add_argument("--pool", type=int, default=1500)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    log(f"dense backend = {cfg.get('index.dense.backend')}")
    ret = Retriever(cfg)
    meta = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")[2]
    mt = meta[: args.n]
    gold = {m["qid"]: set(m["gold"]) for m in mt}
    qdf = pd.read_parquet(PROC / "queries_test.parquet").head(args.n)

    # 图：PMI（原图）与 NPMI（剪枝+改权）
    original = ret.neighbors
    concept = joblib.load(PROC / "index" / "concept.pkl")
    M = concept["matrix"]
    vocab = concept["vocab"]
    df = {v: int((M[:, i] > 0).sum()) for v, i in vocab.items()}
    n_docs = M.shape[0]
    npmi_nb = npmi_graph(original, df, n_docs)
    n_edges = sum(len(v) for v in npmi_nb.values())
    log(f"NPMI 图：{n_edges} 条有向边（原 {sum(len(v) for v in original.values())}），阈值 0.2")

    adj_pmi = build_adj(original, vocab)
    adj_npmi = build_adj(npmi_nb, vocab)

    W = {"bm25": 0.5, "dense": 0.3, "concept": 1.0}
    variants = {k: {"recall": [], "ceil": [], "ceil_pool": []} for k in
                ["base3", "pmi_w0.1", "npmi_w0.1", "npmi_w0.2", "npmi_w0.5"]}

    t0 = time.time()
    for i, row in enumerate(qdf.itertuples(index=False), 1):
        qid = row.qid
        g = gold.get(qid, set())
        text = row.text
        tags = [str(t) for t in row.tags] if row.tags is not None else []
        runs = ret.search_components(text, tags, with_graph=False)
        seed_w = ret.concept_weights(text, tags, expand=False)
        seed_idx = [(vocab[c], w) for c, w in seed_w.items() if c in vocab]
        if not seed_idx:
            seed_idx = []

        for gname, adj in (("pmi", adj_pmi), ("npmi", adj_npmi)):
            p = ppr(adj, seed_idx) if seed_idx else np.zeros(len(vocab))
            wts = {c: float(p[i]) for c, i in vocab.items() if p[i] > 0.0}
            if wts:
                runs[f"graph_{gname}"] = ret.concept.search(wts, args.depth)

        base = wrrf(runs, W, args.pool)
        variants["base3"]["recall"].append(1.0 if g & set(d for d, _ in base) else 0.0)
        variants["base3"]["ceil_pool"].append(ceiling(base, g))
        for w in (0.1, 0.2, 0.5):
            lst = wrrf(runs, {**W, "graph_npmi": w}, args.pool)
            key = f"npmi_w{w}"
            variants[key]["recall"].append(1.0 if g & set(d for d, _ in lst) else 0.0)
            variants[key]["ceil_pool"].append(ceiling(lst, g))
        lst = wrrf(runs, {**W, "graph_pmi": 0.2}, args.pool)
        variants["pmi_w0.1"]["recall"].append(1.0 if g & set(d for d, _ in lst) else 0.0)
        variants["pmi_w0.1"]["ceil_pool"].append(ceiling(lst, g))

        # 只保留前 pool 名的天花板（更接近生产口径，depth 4000 之外不算）
        if i % 100 == 0:
            log(f"{i}/{len(qdf)}  {time.time()-t0:.0f}s")

    res = {}
    for k, v in variants.items():
        res[k] = {"pool_recall": round(float(np.mean(v["recall"])), 4),
                  **{f"ceiling@{ks}": round(float(np.mean([c[ks] for c in v["ceil_pool"]])), 4)
                     for ks in KS}}
    json.dump({"n": len(qdf), "npmi_edges": n_edges, "results": res},
              open(OUT / f"graph_recall_n{len(qdf)}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n== 三路 + 图搜索（不加 MiniLM）==")
    print(f"{'variant':12s} {'pool_recall':>11s} {'ceil@10':>8s} {'ceil@25':>8s} {'ceil@50':>8s}")
    for k, v in res.items():
        print(f"{k:12s} {v['pool_recall']:11.4f} {v['ceiling@10']:8.4f} "
              f"{v['ceiling@25']:8.4f} {v['ceiling@50']:8.4f}")


if __name__ == "__main__":
    main()
