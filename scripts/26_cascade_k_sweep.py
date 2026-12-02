"""步骤 26：级联架构中「GBDT 前 K → BGE 精排」的 K 选择。

只对 GBDT 的前 KMAX 名算一次 BGE 分数；由于 GBDT 的前 K 名是前 KMAX 的前缀，
K <= KMAX 的各档可以免费复用同一批 BGE 分数。

    python scripts/26_cascade_k_sweep.py --n 300 --kmax 50
"""
from __future__ import annotations

import argparse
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

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
OUT = ROOT / "diagnosis_out" / "cascade"
GBDT_PARAMS = dict(max_iter=150, learning_rate=0.06, max_depth=None)
KS = [10, 15, 20, 25, 30, 40, 50]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def train_gbdt(X, y, meta, o, neg=300, seed=42):
    rng = np.random.default_rng(seed)
    px, py, pw = [], [], []
    for i in range(len(meta)):
        s, e = o[i], o[i + 1]
        yy = y[s:e]
        pos = np.flatnonzero(yy == 1)
        negi = np.flatnonzero(yy == 0)
        if neg and len(negi) > neg:
            negi = rng.choice(negi, neg, replace=False)
        keep = np.concatenate([pos, negi])
        w = np.ones(len(keep), dtype=np.float32)
        w[:len(pos)] = float(max(1, neg))
        px.append(X[s + keep]); py.append(yy[keep]); pw.append(w)
    m = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **GBDT_PARAMS)
    m.fit(np.vstack(px), np.concatenate(py), sample_weight=np.concatenate(pw))
    return m


def score_pairs(tok, model, pairs, batch=24, max_length=384, tag=""):
    scores = []
    t0 = time.time()
    with torch.inference_mode():
        for st in range(0, len(pairs), batch):
            enc = tok([p[0] for p in pairs[st:st + batch]], [p[1] for p in pairs[st:st + batch]],
                      padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            scores.append(model(**enc).logits.view(-1).float().numpy())
            if (st // batch) % 20 == 0:
                el = time.time() - t0
                log(f"  {tag} {st}/{len(pairs)}  {el:.0f}s  {st/max(1,el):.1f} 对/s")
    return np.concatenate(scores)


def evaluate(orders, meta, ids_per_q):
    rows = []
    for i, m in enumerate(meta):
        g = set(m["gold"])
        ranked = [ids_per_q[i][j] for j in orders[i]]
        r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, [10])
        r["qid"] = m["qid"]
        rows.append(r)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    return agg, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--kmax", type=int, default=50)
    ap.add_argument("--bge", default="BAAI/bge-reranker-base")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf.joblib")
    mt = mt[: args.n]
    ot = offs(mt)
    Xt = Xt[: int(ot[-1])]
    od = offs(md)

    log("训练生产配置 GBDT")
    g = train_gbdt(Xd, yd, md, od)

    # GBDT 全池排序 → 每查询取前 KMAX
    gscores = g.predict_proba(Xt)[:, 1]
    topk_idx, topk_ids = [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gscores[s:e])[: args.kmax]
        topk_idx.append(s + o)
        topk_ids.append([m["ids"][j] for j in o])

    base_orders = [list(range(args.kmax)) for _ in mt]
    gbdt_agg, gbdt_rows = evaluate(base_orders, mt, topk_ids)
    log(f"外池口径 GBDT 全池排序: nDCG@10={gbdt_agg['ndcg@10']:.4f} "
        f"R@10={gbdt_agg['recall@10']:.4f} MRR={gbdt_agg['mrr@10']:.4f}")

    ceiling = {K: float(np.mean([1.0 if set(m["gold"]) & set(c[:K]) else 0.0
                                 for m, c in zip(mt, topk_ids)])) for K in KS}
    log(f"GBDT 前 K 的金标覆盖率: {ceiling}")

    # BGE 分数（带缓存）
    cache = OUT / f"bge_top{args.kmax}_n{args.n}.npz"
    if cache.exists():
        z = np.load(cache)
        sc = z["scores"]
        log(f"复用已缓存 BGE 分数 {cache.name}")
        bge_elapsed = float(z["elapsed"])
    else:
        docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
        dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
                 for d, t, x in zip(docs["doc_id"], docs["title"], docs["text"])}
        qtext = {}
        for split in ("dev", "test"):
            q = pd.read_parquet(PROC / f"queries_{split}.parquet", columns=["qid", "text"])
            qtext.update(dict(zip(q["qid"], q["text"])))
        pairs = [(qtext[m["qid"]], dtext.get(d, "")) for i, m in enumerate(mt) for d in topk_ids[i]]
        log(f"加载 {args.bge}，共 {len(pairs)} 对")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.bge)
        bm = AutoModelForSequenceClassification.from_pretrained(args.bge).eval()
        t0 = time.time()
        sc = score_pairs(tok, bm, pairs, tag="BGE")
        bge_elapsed = time.time() - t0
        np.savez(cache, scores=sc, qids=np.array([m["qid"] for m in mt]), elapsed=bge_elapsed)
        log(f"BGE 完成：{bge_elapsed:.0f}s，{len(pairs)/bge_elapsed:.2f} 对/s")

    res = {"gbdt_full_pool": gbdt_agg, "ceiling_recall_at_k": ceiling,
           "n_queries": args.n, "kmax": args.kmax, "bge_throughput_pairs_per_s":
           round(len(sc) / bge_elapsed, 2) if bge_elapsed else None}
    rows_all = {"gbdt_full_pool": gbdt_rows}
    for K in KS:
        orders = []
        for i in range(len(mt)):
            base = i * args.kmax                      # 分数按 KMAX 连续排布
            orders.append(list(np.argsort(-sc[base:base + K])))
        agg, rows = evaluate(orders, mt, [c[:K] for c in topk_ids])
        rows_all[f"cascade_k{K}"] = rows
        agg["ceiling"] = ceiling[K]
        agg["pairs_per_2k_queries"] = K * 2000
        agg["est_minutes_cpu"] = round(K * 2000 / max(1e-9, len(sc) / bge_elapsed) / 60, 1) if bge_elapsed else None
        res[f"cascade_k{K}"] = agg
        log(f"cascade K={K:<3d} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f} "
            f"MRR={agg['mrr@10']:.4f} 上限={ceiling[K]:.4f}")

    diffs = {}
    for name, rws in rows_all.items():
        if name == "gbdt_full_pool":
            continue
        cur = {r["qid"]: r for r in rws}
        base = {r["qid"]: r for r in gbdt_rows}
        ids = sorted(set(base) & set(cur))
        d, lo, hi = paired_bootstrap([cur[q]["ndcg@10"] for q in ids],
                                     [base[q]["ndcg@10"] for q in ids], n_boot=2000, seed=42)
        diffs[name] = {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    res["diff_vs_gbdt"] = diffs

    json.dump(res, open(OUT / f"sweep_n{args.n}_k{args.kmax}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n== K 扫描（GBDT 前 K 交给 BGE 精排）==")
    print(f"{'config':16s} {'nDCG@10':>8s} {'R@10':>7s} {'MRR@10':>7s} {'上限':>6s} {'Δ vs GBDT':>22s}")
    print(f"{'gbdt_full_pool':16s} {gbdt_agg['ndcg@10']:8.4f} {gbdt_agg['recall@10']:7.4f} "
          f"{gbdt_agg['mrr@10']:7.4f} {'-':>6s}")
    for K in KS:
        a = res[f"cascade_k{K}"]
        dd = diffs[f"cascade_k{K}"]
        print(f"{'cascade_k'+str(K):16s} {a['ndcg@10']:8.4f} {a['recall@10']:7.4f} {a['mrr@10']:7.4f} "
              f"{ceiling[K]:6.4f}  {dd['diff']:+.4f} [{dd['lo']:+.4f},{dd['hi']:+.4f}]")


if __name__ == "__main__":
    main()
