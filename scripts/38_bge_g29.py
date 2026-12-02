"""步骤 38：26 + 3 维 doc-graph 特征（29 维）的端到端 BGE K25（300 锚点）。

对照：26 维臂 BGE K25 = 0.8254（已有 npz 分数，重新算逐查询即可）。
图特征取 37 号 gate 胜出的那一组：g_density + g_consensus + g_max_minilm。

    python scripts/38_bge_g29.py
"""
from __future__ import annotations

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
OUT = ROOT / "diagnosis_out" / "pool_ablation"
KMAX = 25
NAMES = ["g_density", "g_consensus", "g_minilm_cons", "g_max_minilm", "g_dup5"]
COLS = [0, 1, 3]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arm_tops(c26, dev_path, test_path, anchor, add_graph):
    Xd, yd, md, Gd = joblib.load(dev_path)
    Xt, yt, mt, Gt = joblib.load(test_path)
    if add_graph:
        Xd = np.hstack([Xd, Gd[:, COLS]]).astype(np.float32)
        Xt = np.hstack([Xt, Gt[:, COLS]]).astype(np.float32)
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    idx = {m["qid"]: i for i, m in enumerate(mt)}
    ot = c26.offs(mt)
    tops, metas = [], []
    for q in anchor:
        i = idx[q]
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])[:KMAX]
        tops.append([mt[i]["ids"][j] for j in o])
        metas.append(mt[i])
    ceil = {K: float(np.mean([1.0 if set(m["gold"]) & set(c[:K]) else 0.0
                              for m, c in zip(metas, tops)])) for K in (10, 15, 20, 25)}
    del Xd, Xt, yd, yt, mt, Gd, Gt, g, gs
    return tops, metas, ceil


def main() -> None:
    torch.set_num_threads(16)
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    anchor = np.load(ROOT / "diagnosis_out" / "cascade_sparse" / "bge_top25_n300_sparse.npz",
                     allow_pickle=True)["qids"].tolist()
    q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    dev26 = CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g.joblib"
    test26 = CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g.joblib"

    res, rows_all = {}, {}
    for name, add_graph, cached in (
        ("minilm26", False, OUT / "bge_top25_n300_f26.npz"),
        ("minilm29", True, OUT / "bge_top25_n300_f29.npz"),
    ):
        tops, metas, ceil = arm_tops(c26, dev26, test26, anchor, add_graph)
        log(f"{name}: K25 上限 {ceil}")
        if cached.exists():
            z = np.load(cached, allow_pickle=True)
            sc, el = z["scores"], float(z["elapsed"])
            log(f"{name}: 复用 {cached.name}")
        else:
            pairs = [(qtext[qid], dtext.get(d, "")) for qid, c in zip(anchor, tops) for d in c]
            log(f"{name}: BGE {len(pairs)} 对")
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
            bm = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base").eval()
            t0 = time.time()
            sc = c26.score_pairs(tok, bm, pairs, batch=8, tag=f"BGE-{name}")
            el = time.time() - t0
            np.savez(cached, scores=sc, qids=np.array(anchor), elapsed=el)
            log(f"{name}: BGE 完成 {el:.0f}s {len(pairs)/el:.2f} 对/s")
        orders = [list(np.argsort(-sc[i * KMAX:(i + 1) * KMAX])) for i in range(len(anchor))]
        agg, rows = c26.evaluate(orders, metas, tops)
        rows_all[name] = {r["qid"]: r["ndcg@10"] for r in rows}
        res[name] = {"bge_k25": agg, "ceiling": ceil}

    d, lo, hi = paired_bootstrap([rows_all["minilm29"][x] for x in anchor],
                                 [rows_all["minilm26"][x] for x in anchor], n_boot=2000, seed=42)
    res["diff_29_vs_26"] = {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                            "hi": round(float(hi), 4)}
    log(f"BGE K25：29 - 26 = {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
    res["n_anchor"] = len(anchor)
    json.dump(res, open(OUT / "bge_g29.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n== 26 vs 26+3 图特征（BGE K25，300 锚点） ==")
    for name in ("minilm26", "minilm29"):
        v = res[name]
        print(f"{name:10s} BGE nDCG@10={v['bge_k25']['ndcg@10']:.4f} R@10={v['bge_k25']['recall@10']:.4f} "
              f"MRR@10={v['bge_k25']['mrr@10']:.4f} 上限@25={v['ceiling'][25]:.4f}")


if __name__ == "__main__":
    main()
