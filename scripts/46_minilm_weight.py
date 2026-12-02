"""步骤 46：加入 MiniLM 第四路后的权重与深度扫描。

一次检索（三路）+ 一次向量相似度计算（MiniLM top-3000），离线扫：
  A. MiniLM 并池权重 w_m ∈ {0,0.05,...,2.0}（三路固定 0.5/0.3/1.0）
  B. w_m × concept 权重二维（concept 1.0 / 2.0）
  C. MiniLM 深度 depth ∈ {500,1000,1500,3000}（w_m = 0.3 / 1.0）

指标：池召回 / 池 R@10 / 池内 nDCG@10，以及相对三路池的"救回条数"。

    python scripts/46_minilm_weight.py --n 2000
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

WMS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
DEPTHS = [500, 1000, 1500, 3000]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rrf(base_ranks, mini_ranks, wb, wc, wm, pool=POOL):
    score: dict[str, float] = {}
    for name, w in (("bm25", wb), ("dense", 0.3), ("concept", wc)):
        if not w:
            continue
        for i, d in enumerate(base_ranks[name]):
            score[d] = score.get(d, 0.0) + w / (RRF_K + i + 1)
    if wm and mini_ranks:
        for i, d in enumerate(mini_ranks):
            score[d] = score.get(d, 0.0) + wm / (RRF_K + i + 1)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])][:pool]


def metrics(pool, g):
    rec = 1.0 if g & set(pool) else 0.0
    r10 = 1.0 if g & set(pool[:10]) else 0.0
    return rec, r10, metrics_for_query(pool, list(g), {d: 1.0 for d in g}, [10])["ndcg@10"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    ret = Retriever(cfg)
    q = pd.read_parquet(PROC / "queries_test.parquet").head(args.n)
    doc_ids = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist()

    z = np.load(QEMB)
    qidx = {qq: i for i, qq in enumerate(z["qids"].tolist())}
    emb = z["emb"]
    docs = np.load(DOCS_NPY, mmap_mode="r")
    mini: dict[str, list[str]] = {}
    t0 = time.time()
    order = [qidx[qq] for qq in q["qid"]]
    for st in range(0, len(order), 100):
        rows = order[st:st + 100]
        sims = emb[rows] @ docs.T
        top = np.argpartition(-sims, DEPTH_MAX, axis=1)[:, :DEPTH_MAX]
        vals = np.take_along_axis(sims, top, axis=1)
        for k, qi in enumerate(q["qid"].iloc[st:st + 100]):
            o = np.argsort(-vals[k])
            mini[qi] = [doc_ids[int(j)] for j in top[k][o]]
    log(f"MiniLM top{DEPTH_MAX} 完成 {time.time()-t0:.0f}s")

    cfgs = [("A", 0.5, 1.0, wm, 1500) for wm in WMS]
    cfgs += [("B", 0.5, c, wm, 1500) for wm in (0.1, 0.2, 0.3, 0.5) for c in (1.0, 2.0)]
    cfgs += [("C", 0.5, 1.0, wm, dep) for wm in (0.3, 1.0) for dep in DEPTHS]
    acc = {i: {"rec": [], "r10": [], "nd": [], "rescue": []} for i in range(len(cfgs))}

    for it, row in enumerate(q.itertuples(index=False)):
        runs = ret.search_components(row.text, _as_list(row.tags))
        ranks = {n: [d for d, _ in (runs.get(n) or [])] for n in ("bm25", "dense", "concept")}
        g = set(_as_list(row.gold))
        pool0 = rrf(ranks, [], 0.5, 1.0, 0.0)
        in0 = bool(g & set(pool0))
        for ci, (_, wb, wc, wm, dep) in enumerate(cfgs):
            pool = rrf(ranks, mini[row.qid][:dep], wb, wc, wm)
            rec, r10, nd = metrics(pool, g)
            acc[ci]["rec"].append(rec)
            acc[ci]["r10"].append(r10)
            acc[ci]["nd"].append(nd)
            acc[ci]["rescue"].append(1.0 if (wm > 0 and not in0 and (g & set(pool))) else 0.0)
        if it % 500 == 0:
            log(f"  {it}/{len(q)} {time.time()-t0:.0f}s")

    rows = []
    for ci, c in enumerate(cfgs):
        a = acc[ci]
        rows.append({"grid": c[0], "bm25": c[1], "concept": c[2], "w_minilm": c[3], "depth": c[4],
                     "pool_recall": round(float(np.mean(a["rec"])), 4),
                     "pool_R@10": round(float(np.mean(a["r10"])), 4),
                     "pool_ndcg@10": round(float(np.mean(a["nd"])), 4),
                     "rescued": int(np.sum(a["rescue"]))})
    df = pd.DataFrame(rows)
    for gname in ("A", "B", "C"):
        print(f"\n== grid {gname} ==")
        print(df[df.grid == gname].to_string(index=False))
    json.dump({"n": len(q), "wms": WMS, "depths": DEPTHS, "rows": rows,
               "elapsed_s": round(time.time() - t0, 1)},
              open(OUT / f"minilm_weight_n{len(q)}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log(f"已写 pool_ablation/minilm_weight_n{len(q)}.json")


if __name__ == "__main__":
    main()
