"""步骤 29b：同查询、同协议下，LSA 栈与稀疏栈的 BGE 级联配对对比。

两栈都：GBDT 全池粗排 → 前 25 交 BGE 精排。BGE 分数都取自缓存，
本脚本不重新推理，只做配对 bootstrap。

    python scripts/29b_cascade_stack_ab.py --n 300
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

from mathrag.evaluate import paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "cascade_sparse"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_stack(tag: str, kmax: int, bge_npz: Path, n: int, c26, dev_name=None, test_name=None,
              dims=None, k_eval=None):
    dev_name = dev_name or f"dev_d4000_p1500_n0_rrf_bm25_{tag}_f24.joblib"
    test_name = test_name or f"test_d4000_p1500_n0_rrf_bm25_{tag}_f24.joblib"
    Xd, yd, md = joblib.load(CACHE / dev_name)
    Xt, yt, mt = joblib.load(CACHE / test_name)
    if dims:
        Xd, Xt = Xd[:, :dims], Xt[:, :dims]
    mt = mt[:n]
    ot = c26.offs(mt)
    Xt = Xt[: int(ot[-1])]
    od = c26.offs(md)
    g = c26.train_gbdt(Xd, yd, md, od)
    gs = g.predict_proba(Xt)[:, 1]
    topk_ids = []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])[:kmax]
        topk_ids.append([m["ids"][j] for j in o])

    z = np.load(bge_npz)
    sc = z["scores"]
    stride = len(sc) // len(mt)
    width = min(k_eval or kmax, stride)
    orders = [list(np.argsort(-sc[i * stride:i * stride + width])) for i in range(len(mt))]
    agg, rows = c26.evaluate(orders, mt, [c[:width] for c in topk_ids])
    base_agg, base_rows = c26.evaluate([list(range(kmax)) for _ in mt], mt, topk_ids)
    log(f"{tag}: gbdt={base_agg['ndcg@10']:.4f}  cascade_k{width}={agg['ndcg@10']:.4f}")
    return {"gbdt": base_agg, "cascade": agg, "rows": rows, "base_rows": base_rows,
            "stride": stride, "meta": mt}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--k", type=int, default=25)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c26 = _load_mod("cascade26b", ROOT / "scripts" / "26_cascade_k_sweep.py")

    lsa = run_stack("tfidf", 50, ROOT / "diagnosis_out" / "cascade" / "bge_top50_n300.npz",
                    args.n, c26, dev_name="dev_d4000_p1500_n0_rrf.joblib",
                    test_name="test_d4000_p1500_n0_rrf.joblib", k_eval=args.k)
    sph = run_stack("sparse", args.k, OUT / f"bge_top{args.k}_n{args.n}_sparse.npz", args.n, c26)

    a = {r["qid"]: r["ndcg@10"] for r in sph["rows"]}
    b = {r["qid"]: r["ndcg@10"] for r in lsa["rows"]}
    ids = sorted(set(a) & set(b))
    d, lo, hi = paired_bootstrap([a[q] for q in ids], [b[q] for q in ids], n_boot=5000, seed=42)

    payload = {"n": args.n, "k": args.k,
               "lsa": {"gbdt": lsa["gbdt"], "cascade": lsa["cascade"]},
               "sparse": {"gbdt": sph["gbdt"], "cascade": sph["cascade"]},
               "sparse_minus_lsa_cascade": {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                                            "hi": round(float(hi), 4), "n_common": len(ids)}}
    json.dump(payload, open(OUT / f"stack_ab_n{args.n}_k{args.k}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"\n== 同查询 BGE 级联：稀疏 − LSA（K={args.k}）==")
    print(f"{'stack':8s} {'GBDT':>8s} {'cascade':>9s}")
    for name in ("lsa", "sparse"):
        v = payload[name]
        print(f"{name:8s} {v['gbdt']['ndcg@10']:8.4f} {v['cascade']['ndcg@10']:9.4f}")
    sig = "显著" if payload["sparse_minus_lsa_cascade"]["lo"] > 0 else (
        "显著负" if payload["sparse_minus_lsa_cascade"]["hi"] < 0 else "不显著")
    print(f"Δ(稀疏−LSA) = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  {sig}（共同查询 {len(ids)}）")


if __name__ == "__main__":
    main()
