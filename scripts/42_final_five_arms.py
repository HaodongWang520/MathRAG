"""步骤 42：收敛后的五臂总表（同一 300 查询锚点 + BGE K25），带配对 bootstrap。

臂：
  base24     三路(稀疏 TF-IDF) 24 维            bge_top25_n300_sparse.npz
  groute24   + 概念图第四路（w=0.1）24 维        bge_top25_n300_graphroute.npz
  minilm24   + MiniLM 并池 24 维                 bge_top25_n300_minilm.npz
  minilm26   + MiniLM 2 维通道特征 26 维         bge_top25_n300_f26.npz
  minilm29   + 图 3 维 29 维（最终）             bge_top25_n300_f29.npz
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
KMAX = 25
ARMS = {
    "base24": ("f24.joblib", "diagnosis_out/cascade_sparse/bge_top25_n300_sparse.npz"),
    "groute24": ("f24_graphroute.joblib", "diagnosis_out/pool_ablation/bge_top25_n300_graphroute.npz"),
    "minilm24": ("f24_minilm.joblib", "diagnosis_out/pool_ablation/bge_top25_n300_minilm.npz"),
    "minilm26": ("f26_minilm.joblib", "diagnosis_out/pool_ablation/bge_top25_n300_f26.npz"),
    "minilm29": ("f26_minilm_g.joblib", "diagnosis_out/pool_ablation/bge_top25_n300_f29.npz"),
}


def cache_path(split: str, tag: str) -> Path:
    return CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_{tag}"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_xy(split: str, tag: str):
    obj = joblib.load(cache_path(split, tag))
    if len(obj) == 4:  # (X, y, meta, G) —— 29 维臂：X 26 维 + 图列 [0,1,3]
        X, y, meta, G = obj
        X = np.hstack([X, G[:, [0, 1, 3]]])
        return X, y, meta
    return obj


def main() -> None:
    torch.set_num_threads(8)
    c26 = _mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    res = {}
    per_q = {}
    for arm, (tag, npz) in ARMS.items():
        Xd, yd, md = load_xy("dev", tag)
        z = np.load(ROOT / npz, allow_pickle=True)
        qids = z["qids"].tolist()
        sc = z["scores"]
        Xt, yt, mt = load_xy("test", tag)
        g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
        gs = g.predict_proba(Xt)[:, 1]
        ot = c26.offs(mt)
        idx = {m["qid"]: i for i, m in enumerate(mt)}
        rows, tops, metas = [], [], []
        for q in qids:
            i = idx[q]
            s, e = ot[i], ot[i + 1]
            tops.append([mt[i]["ids"][j] for j in np.argsort(-gs[s:e])[:KMAX]])
            metas.append(mt[i])
        s = sc[: len(qids) * KMAX].reshape(len(qids), KMAX)
        orders = [list(np.argsort(-s[i])) for i in range(len(qids))]
        for o, t, m in zip(orders, tops, metas):
            gold = set(m["gold"])
            r = metrics_for_query([t[j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
            rows.append(r)
        per_q[arm] = rows
        tops_all = [[mt[i]["ids"][j] for j in np.argsort(-gs[ot[i]:ot[i + 1]])[:KMAX]]
                    for i in range(len(mt))]
        gbdt_ceil = {str(K): float(np.mean(
            [1.0 if set(m["gold"]) & set(c[:K]) else 0.0 for m, c in zip(mt, tops_all)]))
            for K in (10, 25)}
        res[arm] = {
            "gbdt_2000": gbdt_ceil,
            "bge_k25_300": {k: float(np.mean([r[k] for r in rows])) for k in
                            ("ndcg@10", "recall@10", "mrr@10")},
            "n": len(rows),
        }
        print(f"{arm:10s} GBDT@2000 上限@10={res[arm]['gbdt_2000']['10']:.4f}  "
              f"+BGE K25@300 = {res[arm]['bge_k25_300']['ndcg@10']:.4f} "
              f"(R@10 {res[arm]['bge_k25_300']['recall@10']:.4f}, "
              f"MRR {res[arm]['bge_k25_300']['mrr@10']:.4f})", flush=True)

    base = [r["ndcg@10"] for r in per_q["base24"]]
    for arm in ARMS:
        if arm == "base24":
            continue
        d, lo, hi = paired_bootstrap([r["ndcg@10"] for r in per_q[arm]], base,
                                     n_boot=2000, seed=42)
        res[arm]["vs_base24"] = {"delta": float(d), "ci": [float(lo), float(hi)],
                                 "sig": bool(lo > 0 or hi < 0)}
        print(f"{arm} - base24: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    for a, b in (("minilm26", "minilm29"), ("minilm24", "minilm26")):
        d, lo, hi = paired_bootstrap([r["ndcg@10"] for r in per_q[b]],
                                     [r["ndcg@10"] for r in per_q[a]], n_boot=2000, seed=42)
        res.setdefault(b, {})[f"vs_{a}"] = {"delta": float(d), "ci": [float(lo), float(hi)],
                                            "sig": bool(lo > 0 or hi < 0)}
        print(f"{b} - {a}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)

    json.dump(res, open(OUT / "final_five_arms.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已写 diagnosis_out/pool_ablation/final_five_arms.json")


if __name__ == "__main__":
    main()
