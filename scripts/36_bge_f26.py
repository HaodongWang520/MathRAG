"""步骤 36：minilm 26 维臂（并池 + 两维通道特征）的端到端 BGE K25（300 锚点）。

三臂同口径对照：base24 / minilm 仅并池 24 维 / minilm 并池 + 通道特征 26 维，
都用 GBDT 前 25 → BGE 精排，逐查询配对 bootstrap。

    python scripts/36_bge_f26.py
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
BGE_MODEL = "BAAI/bge-reranker-base"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def top25(prefix: str, c26, anchor):
    Xd, yd, md = joblib.load(CACHE / f"dev_d4000_p1500_n0_rrf_bm25_sparse_f{prefix}.joblib")
    Xt, yt, mt = joblib.load(CACHE / f"test_d4000_p1500_n0_rrf_bm25_sparse_f{prefix}.joblib")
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
    del Xd, yd, md, Xt, yt, mt, g, gs
    return tops, metas, ceil


def main() -> None:
    torch.set_num_threads(16)
    OUT.mkdir(parents=True, exist_ok=True)
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    anchor = np.load(ROOT / "diagnosis_out" / "cascade_sparse" / "bge_top25_n300_sparse.npz",
                     allow_pickle=True)["qids"].tolist()

    q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    res, rows_all = {}, {}
    arm_specs = [
        ("base24", "24", ROOT / "diagnosis_out" / "cascade_sparse" / "bge_top25_n300_sparse.npz"),
        ("minilm24", "24_minilm", OUT / "bge_top25_n300_minilm.npz"),
        ("minilm26", "26_minilm", OUT / "bge_top25_n300_f26.npz"),
    ]
    for name, prefix, cached in arm_specs:
        tops, metas, ceil = top25(prefix, c26, anchor)
        log(f"{name}: K25 上限 {ceil}")
        if cached.exists():
            z = np.load(cached, allow_pickle=True)
            sc = z["scores"]
            el = float(z["elapsed"])
            log(f"{name}: 复用 BGE 缓存 {cached.name}")
        else:
            pairs = [(qtext[qid], dtext.get(d, "")) for qid, c in zip(anchor, tops) for d in c]
            log(f"{name}: BGE {len(pairs)} 对")
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(BGE_MODEL)
            bm = AutoModelForSequenceClassification.from_pretrained(BGE_MODEL).eval()
            t0 = time.time()
            sc = c26.score_pairs(tok, bm, pairs, batch=8, tag=f"BGE-{name}")
            el = time.time() - t0
            np.savez(cached, scores=sc, qids=np.array(anchor), elapsed=el)
            log(f"{name}: BGE 完成 {el:.0f}s {len(pairs)/el:.2f} 对/s")
        orders = [list(np.argsort(-sc[i * KMAX:(i + 1) * KMAX])) for i in range(len(anchor))]
        agg, rows = c26.evaluate(orders, metas, tops)
        rows_all[name] = {r["qid"]: r["ndcg@10"] for r in rows}
        res[name] = {"bge_k25": agg, "ceiling": ceil, "bge_seconds": round(el, 1)}

    for name in ("minilm24", "minilm26"):
        for base in ("base24", "minilm24"):
            if name == base:
                continue
            d, lo, hi = paired_bootstrap([rows_all[name][x] for x in anchor],
                                         [rows_all[base][x] for x in anchor], n_boot=2000, seed=42)
            res[f"diff_{name}_vs_{base}"] = {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                                             "hi": round(float(hi), 4)}
            log(f"BGE K25：{name} - {base} = {d:+.4f} [{lo:+.4f},{hi:+.4f}]")

    ab = json.load(open(OUT / "anchor_f26.json", encoding="utf-8"))
    for name, key in (("base24", "base24"), ("minilm24", "minilm24_pool"), ("minilm26", "minilm26")):
        res[name]["gbdt_only_anchor"] = ab[key]["anchor300"]["ndcg@10"]
        res[name]["bge_gain_over_own_gbdt"] = round(
            float(res[name]["bge_k25"]["ndcg@10"] - ab[key]["anchor300"]["ndcg@10"]), 4)
    res["n_anchor"] = len(anchor)
    json.dump(res, open(OUT / "bge_f26.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n== 三臂：仅 GBDT → BGE K25（300 锚点） ==")
    print(f"{'arm':10s} {'GBDT':>8s} {'BGE K25':>8s} {'增量':>8s} {'上限@25':>8s}")
    for name in ("base24", "minilm24", "minilm26"):
        v = res[name]
        print(f"{name:10s} {v['gbdt_only_anchor']:8.4f} {v['bge_k25']['ndcg@10']:8.4f} "
              f"{v['bge_gain_over_own_gbdt']:+8.4f} {v['ceiling'][25]:8.4f}")


if __name__ == "__main__":
    main()
