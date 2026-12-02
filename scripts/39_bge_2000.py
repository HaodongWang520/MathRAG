"""步骤 39：MiniLM 并池 + 通道特征 + 图特征（29 维）在 **2000 条 test 查询**上的端到端 BGE K25。

50,000 对（2000 × 25），按 250 条一片分片缓存，断了可以续跑。
输出：逐查询指标 CSV + 汇总 JSON + BGE 分数 npz（这就是要交付的“数据集”）。

    python scripts/39_bge_2000.py
"""
from __future__ import annotations

import csv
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

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
OUT = ROOT / "diagnosis_out" / "bge2000"
KMAX = 25
SHARD = 250
COLS = [0, 1, 3]  # g_density, g_consensus, g_max_minilm


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    torch.set_num_threads(16)
    OUT.mkdir(parents=True, exist_ok=True)
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")

    Xd, yd, md, Gd = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g.joblib")
    Xt, yt, mt, Gt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g.joblib")
    Xd = np.hstack([Xd, Gd[:, COLS]]).astype(np.float32)
    Xt = np.hstack([Xt, Gt[:, COLS]]).astype(np.float32)
    log(f"dev {Xd.shape} / test {Xt.shape}（29 维）")

    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    del Xd, Xt, yd, yt, Gd, Gt, g

    tops, metas, gbdt_rows = [], [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])
        tops.append([m["ids"][j] for j in o[:KMAX]])
        metas.append(m)
        gold = set(m["gold"])
        r = metrics_for_query([m["ids"][j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
        r["qid"] = m["qid"]
        gbdt_rows.append(r)
    ceil = {K: float(np.mean([1.0 if set(m["gold"]) & set(c[:K]) else 0.0
                              for m, c in zip(metas, tops)])) for K in (10, 15, 20, 25)}
    pool_recall = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in metas]))
    gbdt_agg = {k: float(np.mean([r[k] for r in gbdt_rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    log(f"GBDT 全池（2000）：{gbdt_agg}  池召回={pool_recall:.4f}  上限={ceil}")

    # ---- 分片跑 BGE ----
    q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    n = len(metas)
    shards = list(range(0, n, SHARD))
    tok = bm = None
    for st in shards:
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

    scores = np.concatenate([np.load(OUT / f"shard_{st:04d}.npz")["scores"] for st in shards])
    assert len(scores) == n * KMAX, (len(scores), n * KMAX)
    np.savez(OUT / "bge_scores_2000x25.npz", scores=scores,
             qids=np.array([m["qid"] for m in metas]), k=KMAX)

    # ---- 评测 ----
    bge_rows = []
    for i, m in enumerate(metas):
        o = np.argsort(-scores[i * KMAX:(i + 1) * KMAX])
        gold = set(m["gold"])
        r = metrics_for_query([tops[i][j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
        r["qid"] = m["qid"]
        bge_rows.append(r)
    bge_agg = {k: float(np.mean([r[k] for r in bge_rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}

    ids = [r["qid"] for r in bge_rows]
    d1, lo1, hi1 = paired_bootstrap([r["ndcg@10"] for r in bge_rows],
                                    [r["ndcg@10"] for r in gbdt_rows], n_boot=2000, seed=42)
    log(f"BGE K25（2000）：{bge_agg}")
    log(f"BGE - 仅 GBDT = {d1:+.4f} [{lo1:+.4f},{hi1:+.4f}]")

    res = {"arm": "minilm 并池 + 2 通道特征 + 3 图特征（29 维）", "n_queries": n, "kmax": KMAX,
           "pool_recall": round(pool_recall, 4), "ceiling_recall_at_k": ceil,
           "gbdt_full_pool": gbdt_agg, "bge_k25": bge_agg,
           "diff_bge_vs_gbdt": {"diff": round(float(d1), 4), "lo": round(float(lo1), 4),
                                "hi": round(float(hi1), 4)},
           "anchor300_reference": {"gbdt": 0.7880, "bge_k25": 0.8355}}
    json.dump(res, open(OUT / "agg_2000.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    with open(OUT / "per_query_2000.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "ndcg@10_gbdt", "recall@10_gbdt", "mrr@10_gbdt",
                    "ndcg@10_bge", "recall@10_bge", "mrr@10_bge",
                    "gold_in_pool", "gold_in_gbdt_top25", "delta_bge_minus_gbdt",
                    "gold_ids"])
        gd = {r["qid"]: r for r in gbdt_rows}
        for i, (r, m) in enumerate(zip(bge_rows, metas)):
            b = gd[r["qid"]]
            in_pool = 1 if set(m["gold"]) & set(m["ids"]) else 0
            in_top = 1 if set(m["gold"]) & set(tops[i]) else 0
            w.writerow([r["qid"], round(b["ndcg@10"], 6), round(b["recall@10"], 6), round(b["mrr@10"], 6),
                        round(r["ndcg@10"], 6), round(r["recall@10"], 6), round(r["mrr@10"], 6),
                        in_pool, in_top, round(r["ndcg@10"] - b["ndcg@10"], 6),
                        ";".join(map(str, m["gold"]))])
    log(f"已写 {OUT / 'per_query_2000.csv'}")


if __name__ == "__main__":
    main()
