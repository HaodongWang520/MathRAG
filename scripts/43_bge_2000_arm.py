"""步骤 43：任意特征臂的 2000 查询全量 BGE K25（分片可续跑）。

    python scripts/43_bge_2000_arm.py --tag f24          --out bge2000_base24
    python scripts/43_bge_2000_arm.py --tag f24_minilm   --out bge2000_minilm24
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

from mathrag.evaluate import metrics_for_query  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
KMAX = 25
SHARD = 250
COLS = [0, 1, 3]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="cache 后缀，如 f24 / f24_minilm / f24_graphroute")
    ap.add_argument("--out", required=True, help="输出子目录（diagnosis_out 下）")
    args = ap.parse_args()
    torch.set_num_threads(16)
    OUT = ROOT / "diagnosis_out" / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")

    def load(split: str):
        obj = joblib.load(CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_{args.tag}.joblib")
        if len(obj) == 4:
            X, y, meta, G = obj
            return np.hstack([X, G[:, COLS]]).astype(np.float32), y, meta
        return obj

    Xd, yd, md = load("dev")
    Xt, yt, mt = load("test")
    log(f"dev {Xd.shape} / test {Xt.shape}")
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    del Xd, Xt, yd, yt, g

    tops, metas, gbdt_rows = [], [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])
        tops.append([m["ids"][j] for j in o[:KMAX]])
        metas.append(m)
        gold = set(m["gold"])
        r = metrics_for_query([m["ids"][j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
        gbdt_rows.append(r)
    ceil = {K: float(np.mean([1.0 if set(m["gold"]) & set(c[:K]) else 0.0
                              for m, c in zip(metas, tops)])) for K in (10, 15, 20, 25)}
    pool_recall = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in metas]))
    gbdt_agg = {k: float(np.mean([r[k] for r in gbdt_rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    log(f"GBDT 全池（2000）：{gbdt_agg}  池召回={pool_recall:.4f}  上限={ceil}")

    q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    n = len(metas)
    tok = bm = None
    for st in range(0, n, SHARD):
        en = min(st + SHARD, n)
        cache = OUT / f"shard_{st:04d}.npz"
        if cache.exists():
            log(f"shard {st}-{en}: 复用")
            continue
        pairs = [(qtext[m["qid"]], dtext.get(d, "")) for m, c in zip(metas[st:en], tops[st:en]) for d in c]
        if tok is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
            bm = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base").eval()
        t0 = time.time()
        sc = c26.score_pairs(tok, bm, pairs, batch=8, tag=f"BGE{st}")
        el = time.time() - t0
        np.savez(cache, scores=sc, start=st, end=en, elapsed=el)
        log(f"shard {st}-{en}: {el:.0f}s {len(pairs)/max(1e-9, el):.2f} 对/s")

    sc = np.concatenate([np.load(OUT / f"shard_{st:04d}.npz")["scores"]
                         for st in range(0, n, SHARD)])
    s = sc.reshape(n, KMAX)
    best, rows_by_k = None, {}
    for K in (KMAX, 20, 15, 10):
        rows = []
        for i, m in enumerate(metas):
            gold = set(m["gold"])
            o = np.argsort(-s[i, :K])
            r = metrics_for_query([tops[i][j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
            r["qid"] = m["qid"]
            rows.append(r)
        rows_by_k[K] = rows
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        log(f"BGE K{K}（{n}）：{agg}")
    per_q = pd.DataFrame(rows_by_k[KMAX])
    per_q.to_csv(OUT / "per_query_csv", index=False, encoding="utf-8")
    json.dump({"tag": args.tag, "kmax": KMAX, "n_queries": n,
               "gbdt": gbdt_agg, "pool_recall": pool_recall, "ceiling": {str(k): v for k, v in ceil.items()},
               "bge": {str(k): {kk: float(np.mean([r[kk] for r in v])) for kk in ("ndcg@10", "recall@10", "mrr@10")}
                       for k, v in rows_by_k.items()}},
              open(OUT / "agg.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"已写 {OUT}")


if __name__ == "__main__":
    main()
