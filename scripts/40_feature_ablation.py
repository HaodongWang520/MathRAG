"""步骤 40：29 维最优臂上的特征族消融（逐族移除 / 只留高 gain）。

只重训 GBDT，不改池，2000 test 查询，逐查询配对 bootstrap vs full 29 维。

    python scripts/40_feature_ablation.py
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
GCOLS = [0, 1, 3]          # g_density, g_consensus, g_max_minilm
# 26 维里的列名（前 24 维 + 2 维 minilm），末尾接 3 维图
BASE = ["bm25_rank_inv", "dense_rank_inv", "concept_rank_inv", "fused_rank_inv",
        "bm25_score_norm", "dense_score_norm", "concept_score_norm", "fused_score_norm",
        "n_sources", "tag_overlap", "tag_jaccard", "all_tags", "tag_idf_sum",
        "fml_overlap", "fml_jaccard", "concept_overlap", "concept_idf_sum", "concept_jaccard",
        "concept_max_conf", "doc_len_log", "query_len_log", "ppr_sum", "ppr_max", "ppr_cos",
        "minilm_rank_inv", "minilm_top100"]
NAMES = BASE + ["g_density", "g_consensus", "g_max_minilm"]
RANK4 = [0, 1, 2, 3]
NORM4 = [4, 5, 6, 7]
TAG4 = [9, 10, 11, 12]
PPR3 = [21, 22, 23]
MINI2 = [24, 25]
GRAPH3 = [26, 27, 28]
KEEP8 = [10, 3, 5, 7, 12, 1, 2, 11]   # 24 维里 gain 占 98% 的那 8 维（+图/minilm 全留）


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    Xd, yd, md, Gd = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g.joblib")
    Xt, yt, mt, Gt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g.joblib")
    Xd = np.hstack([Xd, Gd[:, GCOLS]]).astype(np.float32)
    Xt = np.hstack([Xt, Gt[:, GCOLS]]).astype(np.float32)
    log(f"full {Xd.shape}")
    del Gd, Gt

    def evaluate(keep, tag):
        Xa, Xb = Xd[:, keep], Xt[:, keep]
        g = c26.train_gbdt(Xa, yd, md, c26.offs(md))
        gs = g.predict_proba(Xb)[:, 1]
        ot = c26.offs(mt)
        rows = []
        for i, m in enumerate(mt):
            s, e = ot[i], ot[i + 1]
            gold = set(m["gold"])
            r = metrics_for_query([m["ids"][j] for j in np.argsort(-gs[s:e])], list(gold),
                                  {d: 1.0 for d in gold}, [10])
            r["qid"] = m["qid"]
            rows.append(r)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        log(f"{tag:26s} n={len(keep):2d} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f}")
        return agg, {r["qid"]: r["ndcg@10"] for r in rows}

    full_agg, full_rows = evaluate(list(range(len(NAMES))), "full 29（基准）")
    variants = {
        "minus_minilm2": [c for c in range(len(NAMES)) if c not in MINI2],
        "minus_graph3": [c for c in range(len(NAMES)) if c not in GRAPH3],
        "minus_ppr3": [c for c in range(len(NAMES)) if c not in PPR3],
        "minus_tag4": [c for c in range(len(NAMES)) if c not in TAG4],
        "minus_rank4": [c for c in range(len(NAMES)) if c not in RANK4],
        "minus_norm4": [c for c in range(len(NAMES)) if c not in NORM4],
        "keep8_plus_tail": KEEP8 + MINI2 + GRAPH3,
        "only_minilm2+graph3": MINI2 + GRAPH3,
        "only_tag4": TAG4,
        "lean20": [c for c in range(len(NAMES)) if c not in PPR3 + RANK4 + NORM4],
        "lean23_normout": [c for c in range(len(NAMES)) if c not in PPR3 + NORM4],
        "lean23_rankout": [c for c in range(len(NAMES)) if c not in PPR3 + RANK4],
        "keep8_tail_noppr": KEEP8 + MINI2 + GRAPH3,
    }
    res = {"full": {"n": len(NAMES), "metrics": full_agg}}
    for name, keep in variants.items():
        agg, rows = evaluate(keep, name)
        d, lo, hi = paired_bootstrap([rows[q] for q in full_rows], [full_rows[q] for q in full_rows],
                                     n_boot=2000, seed=42)
        res[name] = {"n": len(keep), "metrics": agg,
                     "diff_vs_full": {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                                      "hi": round(float(hi), 4)}}
        log(f"  Δ = {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
    res["names"] = [NAMES[i] for i in range(len(NAMES))]
    json.dump(res, open(OUT / "feature_ablation_29.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
