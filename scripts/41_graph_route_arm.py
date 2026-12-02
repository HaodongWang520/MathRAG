"""步骤 41：概念图作第四路召回（pool 内 RRF 权重 0.1）的 24 维特征 + 端到端 BGE。

臂定义（与最终方案同口径）：bm25 / dense(稀疏) / concept / concept_graph 四路入池，
特征仍是 24 维（concept_graph 只参与池组成，不计入 n_sources）。

    python scripts/41_graph_route_arm.py --arm feat --split dev
    python scripts/41_graph_route_arm.py --stage bge
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.rerank import FeatureBuilder  # noqa: E402
from mathrag.retrieve import Retriever  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
GW = 0.1
KMAX = 25


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(split: str, limit: int | None = None):
    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    ret = Retriever(cfg)
    builder = FeatureBuilder(cfg, ret, depth=4000, pool=1500)
    builder.with_graph = True
    builder.pool_rrf_weights["concept_graph"] = GW
    queries = pd.read_parquet(PROC / f"queries_{split}.parquet")
    if limit:
        queries = queries.head(limit)
    X_parts, y_parts, meta = [], [], []
    t0 = time.time()
    for n, row in enumerate(queries.itertuples(index=False)):
        X, y, pool, gold = builder.build(row)
        if not pool:
            continue
        X_parts.append(X)
        y_parts.append(y)
        meta.append({"qid": row.qid, "ids": pool, "gold": gold})
        if n % 400 == 0:
            log(f"  {split} {n}/{len(queries)} {time.time()-t0:.0f}s")
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    rec = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in meta]))
    log(f"graph_route/{split}: {X.shape} 池召回={rec:.4f} 耗时={time.time()-t0:.0f}s")
    return X, y, meta, rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="feat", choices=["feat", "bge"])
    ap.add_argument("--split", default="dev,test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(16)
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")

    if args.stage == "feat":
        for split in [s for s in args.split.split(",") if s]:
            X, y, meta, rec = build(split, args.limit or None)
            p = CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_f24_graphroute.joblib"
            joblib.dump((X, y, meta), p, compress=0)
            json.dump({"pool_recall": rec, "n": len(meta), "graph_weight": GW},
                      open(OUT / f"graphroute_{split}_meta.json", "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            log(f"已写 {p.name}")
            del X, y, meta
        return

    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f24_graphroute.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24_graphroute.joblib")
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    rows_all = []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        gold = set(m["gold"])
        r = metrics_for_query([m["ids"][j] for j in np.argsort(-gs[s:e])], list(gold),
                              {d: 1.0 for d in gold}, [10])
        r["qid"] = m["qid"]
        rows_all.append(r)
    agg = {k: float(np.mean([r[k] for r in rows_all])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    tops_all = []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        tops_all.append([m["ids"][j] for j in np.argsort(-gs[s:e])[:KMAX]])
    ceil = {K: float(np.mean([1.0 if set(m["gold"]) & set(c[:K]) else 0.0
                              for m, c in zip(mt, tops_all)]) ) for K in (10, 25)}
    log(f"graph_route 仅 GBDT（2000）：{agg} 上限={ceil}")

    anchor = np.load(ROOT / "diagnosis_out" / "cascade_sparse" / "bge_top25_n300_sparse.npz",
                     allow_pickle=True)["qids"].tolist()
    idx = {m["qid"]: i for i, m in enumerate(mt)}
    tops = [tops_all[idx[q]] for q in anchor]
    metas = [mt[idx[q]] for q in anchor]
    cache = OUT / "bge_top25_n300_graphroute.npz"
    if cache.exists():
        z = np.load(cache)
        sc, el = z["scores"], float(z["elapsed"])
        log("复用 graph_route BGE 缓存")
    else:
        q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
        qtext = dict(zip(q["qid"], q["text"]))
        ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
        dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
                 for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}
        pairs = [(qtext[q], dtext.get(d, "")) for q, c in zip(anchor, tops) for d in c]
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
        bm = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base").eval()
        t0 = time.time()
        sc = c26.score_pairs(tok, bm, pairs, batch=8, tag="BGE-graphroute")
        el = time.time() - t0
        np.savez(cache, scores=sc, qids=np.array(anchor), elapsed=el)
        log(f"BGE 完成 {el:.0f}s")
    orders = [list(np.argsort(-sc[i * KMAX:(i + 1) * KMAX])) for i in range(len(anchor))]
    agg_b, rows_b = c26.evaluate(orders, metas, tops)
    log(f"graph_route BGE K25（300）：{agg_b}")

    base_rows = json.load(open(OUT / "bge_f26.json", encoding="utf-8"))
    res = {"graph_weight": GW, "gbdt_2000": agg, "ceiling": {str(k): v for k, v in ceil.items()},
           "bge_k25_300": agg_b,
           "reference_base24_bge_k25_300": base_rows["base24"]["bge_k25"]["ndcg@10"]}
    json.dump(res, open(OUT / "graphroute.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n== 概念图第四路（w=0.1） ==")
    print(f"仅 GBDT 2000 nDCG@10={agg['ndcg@10']:.4f}  BGE K25 300 nDCG@10={agg_b['ndcg@10']:.4f} "
          f"(base24 BGE@300 = {res['reference_base24_bge_k25_300']:.4f})")


if __name__ == "__main__":
    main()
