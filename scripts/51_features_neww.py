"""步骤 51：用新的池权重重建 26 / 29 维特征缓存（bm25 0.10 / concept 1.50 / MiniLM 2.00）。

与旧缓存（w_m=0.3）的差别只有候选池的 RRF 权重，特征定义一字不改：
  X  24 维 = FEATURES（bm25/dense/concept/fused + tag/concept/len/ppr）
  E   2 维 = minilm_rank_inv, minilm_top100
  G   5 维 = 文档 kNN 图特征，最终只取 [g_density, g_consensus, g_max_minilm]
输出 `diagnosis_out/cache/nw_{split}_f26_minilm_g.joblib`：(X26, y, meta, G)。

    python scripts/51_features_neww.py --split test --limit 30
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

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query  # noqa: E402
from mathrag.rerank import FeatureBuilder  # noqa: E402
from mathrag.retrieve import Retriever  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
MINILM = ROOT / "diagnosis_out" / "minilm"
OUT = ROOT / "diagnosis_out" / "pool_ablation"

W = {"bm25": 0.10, "dense": 0.30, "concept": 1.50}
W_MINI = 2.0


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_arm(split: str, limit: int | None = None):
    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    cfg.set("retrieve.weights", dict(W))
    cfg.set("rerank.pool_rrf_weights", dict(W))
    ret = Retriever(cfg)

    doc_ids = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist()
    z = np.load(OUT / f"minilm_top1500_{split}.npz")
    mqids, mrows = z["qids"].tolist(), z["rows"]
    midx = {q: i for i, q in enumerate(mqids)}

    builder = FeatureBuilder(cfg, ret, depth=4000, pool=1500)
    builder.pool_extra_weight = W_MINI
    queries = pd.read_parquet(PROC / f"queries_{split}.parquet")
    if limit:
        queries = queries.head(limit)

    X_parts, y_parts, meta = [], [], []
    t0 = time.time()
    for n, row in enumerate(queries.itertuples(index=False)):
        ids = [doc_ids[i] for i in mrows[midx[row.qid]]]
        builder.pool_extra_run = lambda text, tags, _ids=ids: [(d, 0.0) for d in _ids]
        X, y, pool, gold = builder.build(row)
        if len(pool) == 0:
            continue
        X_parts.append(X)
        y_parts.append(y)
        meta.append({"qid": row.qid, "ids": pool, "gold": gold})
        if n % 200 == 0:
            log(f"  {split} {n}/{len(queries)} {time.time()-t0:.0f}s")

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts)
    rec, r10, nd = [], [], []
    for m in meta:
        g = set(m["gold"])
        rec.append(1.0 if g & set(m["ids"]) else 0.0)
        r10.append(1.0 if g & set(m["ids"][:10]) else 0.0)
        nd.append(metrics_for_query(m["ids"], list(g), {d: 1.0 for d in g}, [10])["ndcg@10"])
    stats = {"split": split, "n": len(meta), "pool_recall": round(float(np.mean(rec)), 4),
             "pool_R@10": round(float(np.mean(r10)), 4), "pool_ndcg@10": round(float(np.mean(nd)), 4),
             "pool_size_median": int(np.median([len(m["ids"]) for m in meta])),
             "sec": round(time.time() - t0, 1)}
    log(f"{split}: {X.shape} {stats}")
    return X, y, meta, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    d35 = _mod("d35", ROOT / "scripts" / "35d_minilm_feat.py")
    d37 = _mod("d37", ROOT / "scripts" / "37_doc_graph_26.py")
    doc_ids = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist()
    id2row = {d: i for i, d in enumerate(doc_ids)}
    E = np.load(MINILM / "docs_300000.npy").astype(np.float32)

    splits = ("dev", "test") if args.split == "both" else (args.split,)
    stats = []
    for split in splits:
        X, y, meta, st = build_arm(split, args.limit)
        X26 = np.hstack([X, d35.extra_cols(split, meta, doc_ids)]).astype(np.float32)
        G = d37.build_graph_feats(X26, meta, id2row, E)
        tag = f"nw_{split}_f26_minilm_g" + (f"_n{args.limit}" if args.limit else "")
        joblib.dump((X26, y, meta, G), CACHE / f"{tag}.joblib", compress=0)
        st.update({"X26": list(X26.shape), "G": list(G.shape), "cache": tag})
        stats.append(st)
        log(f"{split}: 已写 cache/{tag}.joblib {X26.shape} +G{G.shape}")
        del X, X26, G, y, meta

    path = OUT / ("new_weight_features.json" if not args.limit else f"new_weight_features_n{args.limit}.json")
    json.dump({"weights": W, "w_minilm": W_MINI, "rows": stats},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"已写 {path}")


if __name__ == "__main__":
    main()
