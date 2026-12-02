"""步骤 35d：给 MiniLM 并池臂补两维通道特征（26 维），只看「不加 BGE」的 GBDT 成绩。

动机：35c 显示仅在 24 维下，MiniLM 并池在 300 锚点只 +0.0046（不显著）——
因为 minilm-only 候选在三路 rank 特征上全为缺位值，GBDT 无法给它们排序。
这里把 MiniLM 自己的名次变成特征，检验「扩池 + 通道特征」能否在无 BGE 时兑现。

新特征（不重建已有特征，直接从 minilm_top1500 名次表派生）：
  minilm_rank_inv = 1/rank（不在 top1500 记 1/1501）
  minilm_top100   = rank <= 100 的 0/1

    python scripts/35d_minilm_feat.py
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

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
OUT = ROOT / "diagnosis_out" / "pool_ablation"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extra_cols(split: str, meta, doc_ids) -> np.ndarray:
    z = np.load(OUT / f"minilm_top1500_{split}.npz")
    qids = z["qids"].tolist()
    rows = z["rows"]
    qidx = {q: i for i, q in enumerate(qids)}
    out = np.zeros((sum(len(m["ids"]) for m in meta), 2), dtype=np.float32)
    k = 0
    for m in meta:
        r = rows[qidx[m["qid"]]]
        rk = {doc_ids[int(j)]: i + 1 for i, j in enumerate(r)}
        for doc in m["ids"]:
            p = rk.get(doc, 1501)
            out[k, 0] = 1.0 / p
            out[k, 1] = 1.0 if p <= 100 else 0.0
            k += 1
    return out


def main() -> None:
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])
    doc_ids = docs["doc_id"].tolist()

    out = {}
    for split in ("dev", "test"):
        X, y, meta = joblib.load(CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_f24_minilm.joblib")
        E = extra_cols(split, meta, doc_ids)
        X2 = np.hstack([X, E]).astype(np.float32)
        joblib.dump((X2, y, meta), CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm.joblib",
                    compress=0)
        log(f"{split}: {X.shape} -> {X2.shape}")
        del X, X2, E, y, meta

    # 对照：base 24 维
    Xbd, ybd, mbd = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    Xbt, ybt, mbt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    gb = c26.train_gbdt(Xbd, ybd, mbd, c26.offs(mbd))
    gsb = gb.predict_proba(Xbt)[:, 1]
    otb, rows_b = c26.offs(mbt), []
    for i, m in enumerate(mbt):
        s, e = otb[i], otb[i + 1]
        gold = set(m["gold"])
        r = metrics_for_query([m["ids"][j] for j in np.argsort(-gsb[s:e])], list(gold),
                              {d: 1.0 for d in gold}, [10])
        r["qid"] = m["qid"]
        rows_b.append(r)
    base_agg = {k: float(np.mean([r[k] for r in rows_b])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    log(f"base 24 维（2000）：{base_agg}")
    del Xbd, ybd, mbd, Xbt, ybt, mbt, gb, gsb

    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm.joblib")
    g2 = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs2 = g2.predict_proba(Xt)[:, 1]
    ot2, rows_2 = c26.offs(mt), []
    for i, m in enumerate(mt):
        s, e = ot2[i], ot2[i + 1]
        gold = set(m["gold"])
        r = metrics_for_query([m["ids"][j] for j in np.argsort(-gs2[s:e])], list(gold),
                              {d: 1.0 for d in gold}, [10])
        r["qid"] = m["qid"]
        rows_2.append(r)
    m26 = {k: float(np.mean([r[k] for r in rows_2])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    cur = {r["qid"]: r["ndcg@10"] for r in rows_2}
    bas = {r["qid"]: r["ndcg@10"] for r in rows_b}
    d, lo, hi = paired_bootstrap([cur[q] for q in bas], [bas[q] for q in bas], n_boot=2000, seed=42)
    log(f"minilm 26 维（2000，不加 BGE）：{m26}  Δ={d:+.4f} [{lo:+.4f},{hi:+.4f}]")

    out = {"base24_2000": base_agg, "minilm26_2000": m26,
           "diff_2000": {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}}
    json.dump(out, open(OUT / "minilm_f26_gbdt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
