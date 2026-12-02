"""步骤 29：稀疏 TF-IDF 栈上的 BGE 级联（GBDT 前 K → BGE 精排）。

与步骤 26 同一协议（300 查询、全池口径、GBDT 粗排），只把 dense 后端换成
sparse TF-IDF（w=0.3）。KMAX 打一次 BGE 分数，K<=KMAX 各档免费复用。

    python scripts/29_cascade_sparse.py --n 300 --kmax 25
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

from mathrag.evaluate import paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
OUT = ROOT / "diagnosis_out" / "cascade_sparse"
KS = [10, 15, 20, 25]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--kmax", type=int, default=25)
    ap.add_argument("--bge", default="BAAI/bge-reranker-base")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")

    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    mt = mt[: args.n]
    ot = c26.offs(mt)
    Xt = Xt[: int(ot[-1])]
    od = c26.offs(md)

    log(f"dev {Xd.shape} / test {Xt.shape}（稀疏 TF-IDF 栈，24 维）")
    log("训练生产配置 GBDT（稀疏栈）")
    g = c26.train_gbdt(Xd, yd, md, od)

    gscores = g.predict_proba(Xt)[:, 1]
    topk_idx, topk_ids = [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gscores[s:e])[: args.kmax]
        topk_idx.append(s + o)
        topk_ids.append([m["ids"][j] for j in o])

    base_orders = [list(range(args.kmax)) for _ in mt]
    gbdt_agg, gbdt_rows = c26.evaluate(base_orders, mt, topk_ids)
    log(f"GBDT 全池: nDCG@10={gbdt_agg['ndcg@10']:.4f} R@10={gbdt_agg['recall@10']:.4f} "
        f"MRR={gbdt_agg['mrr@10']:.4f}")

    ceiling = {K: float(np.mean([1.0 if set(m["gold"]) & set(c[:K]) else 0.0
                                for m, c in zip(mt, topk_ids)])) for K in KS}
    log(f"GBDT 前 K 金标覆盖率: {ceiling}")

    cache = OUT / f"bge_top{args.kmax}_n{args.n}_sparse.npz"
    if cache.exists():
        z = np.load(cache)
        sc = z["scores"]
        bge_elapsed = float(z["elapsed"])
        log(f"复用缓存 BGE 分数 {cache.name}")
    else:
        docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
        dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
                 for d, t, x in zip(docs["doc_id"], docs["title"], docs["text"])}
        qtext = {}
        for split in ("dev", "test"):
            q = pd.read_parquet(PROC / f"queries_{split}.parquet", columns=["qid", "text"])
            qtext.update(dict(zip(q["qid"], q["text"])))
        pairs = [(qtext[m["qid"]], dtext.get(d, "")) for i, m in enumerate(mt) for d in topk_ids[i]]
        log(f"加载 {args.bge}，共 {len(pairs)} 对（batch={args.batch}）")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.bge)
        bm = AutoModelForSequenceClassification.from_pretrained(args.bge).eval()
        t0 = time.time()
        sc = c26.score_pairs(tok, bm, pairs, batch=args.batch, tag="BGE")
        bge_elapsed = time.time() - t0
        np.savez(cache, scores=sc, qids=np.array([m["qid"] for m in mt]), elapsed=bge_elapsed)
        log(f"BGE 完成：{bge_elapsed:.0f}s，{len(pairs)/bge_elapsed:.2f} 对/s")

    res = {"stack": "sparse_tfidf_w0.3", "gbdt_full_pool": gbdt_agg,
           "ceiling_recall_at_k": ceiling, "n_queries": args.n, "kmax": args.kmax,
           "bge_throughput_pairs_per_s": round(len(sc) / bge_elapsed, 2) if bge_elapsed else None}
    rows_all = {}
    for K in KS:
        orders = [list(np.argsort(-sc[i * args.kmax:i * args.kmax + K])) for i in range(len(mt))]
        agg, rows = c26.evaluate(orders, mt, [c[:K] for c in topk_ids])
        rows_all[K] = rows
        agg["ceiling"] = ceiling[K]
        res[f"cascade_k{K}"] = agg
        log(f"cascade K={K:<3d} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f} "
            f"MRR={agg['mrr@10']:.4f} 上限={ceiling[K]:.4f}")

    diffs = {}
    for K, rws in rows_all.items():
        cur = {r["qid"]: r for r in rws}
        base = {r["qid"]: r for r in gbdt_rows}
        ids = sorted(set(base) & set(cur))
        d, lo, hi = paired_bootstrap([cur[q]["ndcg@10"] for q in ids],
                                     [base[q]["ndcg@10"] for q in ids], n_boot=2000, seed=42)
        diffs[f"cascade_k{K}"] = {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                                  "hi": round(float(hi), 4)}
    res["diff_vs_gbdt"] = diffs
    json.dump(res, open(OUT / f"sweep_n{args.n}_k{args.kmax}_sparse.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n== 稀疏栈：GBDT 前 K → BGE 精排 ==")
    print(f"{'config':16s} {'nDCG@10':>8s} {'R@10':>7s} {'MRR@10':>7s} {'上限':>6s}  Δ vs GBDT")
    print(f"{'gbdt_full_pool':16s} {gbdt_agg['ndcg@10']:8.4f} {gbdt_agg['recall@10']:7.4f} "
          f"{gbdt_agg['mrr@10']:7.4f} {'-':>6s}  -")
    for K in KS:
        a, dd = res[f"cascade_k{K}"], diffs[f"cascade_k{K}"]
        print(f"{'cascade_k'+str(K):16s} {a['ndcg@10']:8.4f} {a['recall@10']:7.4f} {a['mrr@10']:7.4f} "
              f"{ceiling[K]:6.4f}  {dd['diff']:+.4f} [{dd['lo']:+.4f},{dd['hi']:+.4f}]")


if __name__ == "__main__":
    main()
