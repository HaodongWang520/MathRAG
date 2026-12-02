"""步骤 35c：同一 300 查询锚点上，三臂「只用 GBDT、不加 BGE」的成绩。

目的：把 BGE 的增量拆出来。ablation.json 里的 GBDT 数字是 2000 查询口径，
BGE 数字是 300 锚点口径，不能直接相减；这里统一到 300 锚点。

    python scripts/35c_anchor_gbdt.py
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

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
ARMS = ("base", "comm", "minilm")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    z = np.load(ROOT / "diagnosis_out" / "cascade_sparse" / "bge_top25_n300_sparse.npz", allow_pickle=True)
    anchor = z["qids"].tolist()

    res, rows_all = {}, {}
    for arm in ARMS:
        suf = "" if arm == "base" else f"_{arm}"
        Xd, yd, md = joblib.load(CACHE / f"dev_d4000_p1500_n0_rrf_bm25_sparse_f24{suf}.joblib")
        Xt, yt, mt = joblib.load(CACHE / f"test_d4000_p1500_n0_rrf_bm25_sparse_f24{suf}.joblib")
        g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
        gs = g.predict_proba(Xt)[:, 1]
        idx = {m["qid"]: i for i, m in enumerate(mt)}
        ot = c26.offs(mt)
        rows = []
        for q in anchor:
            i = idx[q]
            s, e = ot[i], ot[i + 1]
            m = mt[i]
            ranked = [m["ids"][j] for j in np.argsort(-gs[s:e])]
            gold = set(m["gold"])
            r = metrics_for_query(ranked, list(gold), {d: 1.0 for d in gold}, [10])
            r["qid"] = q
            rows.append(r)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        res[arm] = agg
        rows_all[arm] = {r["qid"]: r["ndcg@10"] for r in rows}
        log(f"{arm}: 仅 GBDT（300 锚点） nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f} "
            f"MRR@10={agg['mrr@10']:.4f}  池召回={np.mean([1.0 if gold_hit else 0.0 for gold_hit in
                                        [bool(set(mt[idx[q]]['gold']) & set(mt[idx[q]]['ids'])) for q in anchor]]):.4f}")
        del Xd, yd, md, Xt, yt, mt, g, gs

    for arm in ("comm", "minilm"):
        d, lo, hi = paired_bootstrap([rows_all[arm][q] for q in anchor],
                                     [rows_all["base"][q] for q in anchor], n_boot=2000, seed=42)
        res[f"diff_gbdt_only_{arm}_vs_base"] = {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                                                "hi": round(float(hi), 4)}
        log(f"仅 GBDT：{arm} - base = {d:+.4f} [{lo:+.4f},{hi:+.4f}]")

    # 与已跑好的 BGE K25 结果并排，算 BGE 增量
    ab = json.load(open(OUT / "ablation.json", encoding="utf-8"))
    bge = {"base": ab["base_bge_k25"]["ndcg@10"], "comm": ab["comm"]["bge_k25"]["ndcg@10"],
           "minilm": ab["minilm"]["bge_k25"]["ndcg@10"]}
    for arm in ARMS:
        res[f"bge_gain_{arm}"] = round(float(bge[arm] - res[arm]["ndcg@10"]), 4)
        log(f"{arm}: 仅 GBDT {res[arm]['ndcg@10']:.4f} -> BGE K25 {bge[arm]:.4f} "
            f"(+{res[f'bge_gain_{arm}']:.4f})")
    res["n_anchor"] = len(anchor)
    json.dump(res, open(OUT / "anchor_gbdt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
