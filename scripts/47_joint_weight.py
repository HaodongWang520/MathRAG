"""步骤 47：三路权重 × MiniLM 并池权重的联合网格（并把三路名次缓存下来）。

第一次跑要检索（约 7 分钟），之后名次存盘，改网格可秒级重算。

    python scripts/47_joint_weight.py --n 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
DOCS_NPY = ROOT / "diagnosis_out" / "minilm" / "docs_300000.npy"
QEMB = ROOT / "diagnosis_out" / "semantic" / "qemb_test.npz"
POOL, RRF_K, DEPTH_MAX = 1500, 60, 3000

BM25 = [0.25, 0.5, 0.75]
CONCEPT = [1.0, 1.5, 2.0]
WM = [0.0, 1.0, 1.5, 2.0]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_ranks(n: int):
    cache = OUT / f"ranks_test_n{n}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        log("复用三路名次缓存")
        return z["qids"].tolist(), {k: z[k] for k in ("bm25", "dense", "concept")}
    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    ret = Retriever(cfg)
    q = pd.read_parquet(PROC / "queries_test.parquet").head(n)
    ids = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist()
    d2i = {d: i for i, d in enumerate(ids)}
    runs = {k: np.full((len(q), 4000), -1, dtype=np.int32) for k in ("bm25", "dense", "concept")}
    t0 = time.time()
    for it, row in enumerate(q.itertuples(index=False)):
        r = ret.search_components(row.text, _as_list(row.tags))
        for k in runs:
            lst = [d2i[d] for d, _ in (r.get(k) or [])][:4000]
            runs[k][it, :len(lst)] = lst
        if it % 500 == 0:
            log(f"  检索 {it}/{len(q)} {time.time()-t0:.0f}s")
    np.savez(cache, qids=np.array(q["qid"].tolist(), dtype=object), **runs)
    log(f"三路名次已缓存 {cache.name}")
    return q["qid"].tolist(), runs


def build_minilm(qids: list[str]):
    cache = OUT / f"minilm_rows_{len(qids)}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        log("复用 MiniLM 名次缓存")
        return z["rows"]
    z = np.load(QEMB)
    qidx = {q: i for i, q in enumerate(z["qids"].tolist())}
    emb = z["emb"]
    docs = np.load(DOCS_NPY, mmap_mode="r")
    order = [qidx[q] for q in qids]
    rows = np.zeros((len(qids), DEPTH_MAX), dtype=np.int32)
    t0 = time.time()
    for st in range(0, len(order), 100):
        chunk = order[st:st + 100]
        sims = emb[chunk] @ docs.T
        top = np.argpartition(-sims, DEPTH_MAX, axis=1)[:, :DEPTH_MAX]
        vals = np.take_along_axis(sims, top, axis=1)
        for k in range(top.shape[0]):
            rows[st + k] = top[k][np.argsort(-vals[k])]
    np.savez(cache, rows=rows)
    log(f"MiniLM 名次已缓存 {cache.name} {time.time()-t0:.0f}s")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    qids, runs = build_ranks(args.n)
    mrows = build_minilm(qids)
    q = pd.read_parquet(PROC / "queries_test.parquet").head(args.n)
    golds = [_as_list(g) for g in q["gold"]]
    doc_ids = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist()
    d2i = {d: i for i, d in enumerate(doc_ids)}
    gold_ints = [{d2i[x] for x in g if x in d2i} for g in golds]

    cfgs = [(b, 0.3, c, w) for b in BM25 for c in CONCEPT for w in WM]
    acc = {i: {"rec": [], "r10": [], "nd": []} for i in range(len(cfgs))}
    t0 = time.time()
    for i in range(len(qids)):
        g = gold_ints[i]
        for ci, (wb, wd, wc, wm) in enumerate(cfgs):
            score: dict[int, float] = {}
            for name, w in (("bm25", wb), ("dense", wd), ("concept", wc)):
                if not w:
                    continue
                for r, d in enumerate(runs[name][i]):
                    if d < 0:
                        break
                    score[d] = score.get(d, 0.0) + w / (RRF_K + r + 1)
            if wm:
                for r, d in enumerate(mrows[i][:1500]):
                    score[d] = score.get(d, 0.0) + wm / (RRF_K + r + 1)
            pool = [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:POOL]]
            a = acc[ci]
            a["rec"].append(1.0 if g & set(pool) else 0.0)
        if i % 500 == 0:
            log(f"  召回 {i}/{len(qids)} {time.time()-t0:.0f}s")

    # 只为 Top 候选算 R@10 / nDCG@10（全网格算 nDCG 太慢）
    rows = []
    for ci, (wb, wd, wc, wm) in enumerate(cfgs):
        a = acc[ci]
        rows.append({"bm25": wb, "dense": wd, "concept": wc, "w_minilm": wm,
                     "pool_recall": round(float(np.mean(a["rec"])) if a["rec"] else 0.0, 4)})
    df = pd.DataFrame(rows).sort_values("pool_recall", ascending=False)
    print(df.head(12).to_string(index=False))

    # 对池召回前 5 名补算 R@10 与 nDCG@10
    top5 = df.head(5).to_dict("records")
    detailed = []
    for cfg in top5:
        wb, wd, wc, wm = cfg["bm25"], cfg["dense"], cfg["concept"], cfg["w_minilm"]
        r10, nd = [], []
        for i in range(len(qids)):
            g = set(golds[i])
            score: dict[int, float] = {}
            for name, w in (("bm25", wb), ("dense", wd), ("concept", wc)):
                for r, d in enumerate(runs[name][i]):
                    if d < 0:
                        continue
                    score[d] = score.get(d, 0.0) + w / (RRF_K + r + 1)
            if wm:
                for r, d in enumerate(mrows[i][:1500]):
                    score[d] = score.get(d, 0.0) + wm / (RRF_K + r + 1)
            pool = [doc_ids[d] for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:POOL]]
            r10.append(1.0 if g & set(pool[:10]) else 0.0)
            nd.append(metrics_for_query(pool, list(g), {d: 1.0 for d in g}, [10])["ndcg@10"])
        cfg.update({"pool_R@10": round(float(np.mean(r10)), 4),
                    "pool_ndcg@10": round(float(np.mean(nd)), 4)})
        detailed.append(cfg)
        log(f"  明细 {cfg}")

    json.dump({"n": len(qids), "grid": rows, "detailed": detailed,
               "elapsed_s": round(time.time() - t0, 1)},
              open(OUT / f"joint_weight_n{len(qids)}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log("已写 pool_ablation/joint_weight_n%d.json" % len(qids))



if __name__ == "__main__":
    main()
