"""步骤 37：在 minilm 26 维臂上再探「文档语义图」特征（图能不能在 MiniLM 通道之后还加东西）。

背景：31 号在 **minilm 后端** 栈上，doc–doc kNN 图特征把 24→27 维从 0.7880 抬到 0.7988
（+0.0108 显著）。但现在的 26 维臂已经把 MiniLM 名次写进了特征表，图的信号可能被吸收。
本脚本在同一批池子上重算 5 个图特征，先看 AUC 与「与 minilm_rank_inv 的相关」，
再按 gate 决定要不要重训。

  g_density     top-10 邻居的平均余弦（邻域有多"挤"）
  g_consensus   top-10 邻居的 fused_score_norm 均值（邻居共识，31 号那个）
  g_cons_minilm top-10 邻居的 minilm_rank_inv 均值（新：MiniLM 通道内的共识）
  g_max_minilm  top-10 邻居里最强的 minilm_rank_inv（新：疑似重复的"提升"信号）
  g_dup5        余弦 > 0.90 的邻居数（31 号那个，AUC 0.4996，预期无用）

    python scripts/37_doc_graph_26.py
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
from sklearn.metrics import roc_auc_score  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
MINILM = ROOT / "diagnosis_out" / "minilm"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
PREFIX = "26_minilm"          # 现最优臂
KNN = 10
DUP_T = 0.90
NAMES = ["g_density", "g_consensus", "g_cons_minilm", "g_max_minilm", "g_dup5"]
# 26 维里的列号：7=fused_score_norm, 10=tag_jaccard, 24=minilm_rank_inv
COL_FUSED, COL_TAG, COL_MINI = 7, 10, 24


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def build_graph_feats(X, meta, id2row, E):
    o = offs(meta)
    G = np.zeros((len(X), len(NAMES)), dtype=np.float32)
    t0 = time.time()
    for i, m in enumerate(meta):
        s, e = int(o[i]), int(o[i + 1])
        rows = np.array([id2row.get(d, -1) for d in m["ids"]], dtype=np.int64)
        feats = np.zeros((e - s, len(NAMES)), dtype=np.float32)
        valid = rows >= 0
        if valid.sum() >= 3:
            idx = np.flatnonzero(valid)
            Ev = torch.from_numpy(np.asarray(E[rows[valid]], dtype=np.float32))
            S = Ev @ Ev.T
            S.fill_diagonal_(-1.0)
            k = min(KNN, len(idx) - 1)
            sims, nb = torch.topk(S, k, dim=1)
            cons = torch.from_numpy(X[s:s + e, COL_FUSED][idx])
            mini = torch.from_numpy(X[s:s + e, COL_MINI][idx])
            ncons = cons[nb]
            nmini = mini[nb]
            feats[idx, 0] = sims.mean(dim=1).numpy()
            feats[idx, 1] = ncons.mean(dim=1).numpy()
            feats[idx, 2] = nmini.mean(dim=1).numpy()
            feats[idx, 3] = nmini.max(dim=1).values.numpy()
            feats[idx, 4] = (sims > DUP_T).sum(dim=1).float().numpy()
        G[s:e] = feats
        if i % 400 == 0:
            log(f"  graph {i}/{len(meta)}  {time.time()-t0:.0f}s")
    return G


def main() -> None:
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")
    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])
    id2row = {d: i for i, d in enumerate(docs["doc_id"].tolist())}
    E = np.load(MINILM / "docs_300000.npy").astype(np.float32)

    res = {}
    G_all = {}
    for split in ("dev", "test"):
        X, y, meta = joblib.load(CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_f{PREFIX}.joblib")
        G = build_graph_feats(X, meta, id2row, E)
        G_all[split] = G
        joblib.dump((X, y, meta, G),
                    CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_f{PREFIX}_g.joblib", compress=0)
        log(f"{split}: {X.shape} + 图 {G.shape}")
        del X, y, meta, G

    Xt, yt, mt, Gt = joblib.load(CACHE / f"test_d4000_p1500_n0_rrf_bm25_sparse_f{PREFIX}_g.joblib")
    res["auc"], res["corr"] = {}, {}
    for j, n in enumerate(NAMES):
        res["auc"][n] = round(float(roc_auc_score(yt, Gt[:, j])), 4)
        res["corr"][n] = {
            "minilm_rank_inv": round(float(np.corrcoef(Gt[:, j], Xt[:, COL_MINI])[0, 1]), 3),
            "fused_score_norm": round(float(np.corrcoef(Gt[:, j], Xt[:, COL_FUSED])[0, 1]), 3),
            "tag_jaccard": round(float(np.corrcoef(Gt[:, j], Xt[:, COL_TAG])[0, 1]), 3),
        }
        log(f"{n:14s} AUC={res['auc'][n]:.4f}  corr(mini/rank/tag)="
            f"{res['corr'][n]['minilm_rank_inv']:+.3f}/"
            f"{res['corr'][n]['fused_score_norm']:+.3f}/{res['corr'][n]['tag_jaccard']:+.3f}")
    del Xt, yt, mt, Gt

    # 按 gate（|corr minilm| < 0.3）选维，重训 26 → 26+N
    keep = [n for n in NAMES if n != "g_dup5" and abs(res["corr"][n]["minilm_rank_inv"]) < 0.30]
    res["kept"] = keep
    log(f"gate 后保留：{keep}")
    if not keep:
        json.dump(res, open(OUT / "doc_graph_26.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return

    Xd, yd, md, Gd = joblib.load(CACHE / f"dev_d4000_p1500_n0_rrf_bm25_sparse_f{PREFIX}_g.joblib")
    Xt, yt, mt, Gt = joblib.load(CACHE / f"test_d4000_p1500_n0_rrf_bm25_sparse_f{PREFIX}_g.joblib")
    cols = [NAMES.index(n) for n in keep]

    def run(Xdev, X, meta, tag):
        g = c26.train_gbdt(Xdev, yd, md, c26.offs(md))
        gs = g.predict_proba(X)[:, 1]
        ot = c26.offs(meta)
        rows = []
        for i, m in enumerate(meta):
            s, e = ot[i], ot[i + 1]
            gold = set(m["gold"])
            r = metrics_for_query([m["ids"][j] for j in np.argsort(-gs[s:e])], list(gold),
                                  {d: 1.0 for d in gold}, [10])
            r["qid"] = m["qid"]
            rows.append(r)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        log(f"{tag}: {agg}")
        return agg, rows

    agg_b, rows_b = run(Xd, Xt, mt, "26 维基线")
    res["base26_2000"] = agg_b
    variants = {
        "gate": keep,
        "with_cons": ["g_density", "g_cons_minilm", "g_max_minilm"],
        "new2": ["g_cons_minilm", "g_max_minilm"],
        "max_only": ["g_max_minilm"],
    }
    res["variants"] = {}
    for vname, names in variants.items():
        cols = [NAMES.index(n) for n in names]
        Xd2 = np.hstack([Xd, Gd[:, cols]]).astype(np.float32)
        Xt2 = np.hstack([Xt, Gt[:, cols]]).astype(np.float32)
        agg2, rows2 = run(Xd2, Xt2, mt, f"{vname} (=26+{'+'.join(names)})")
        d, lo, hi = paired_bootstrap([r["ndcg@10"] for r in rows2], [r["ndcg@10"] for r in rows_b],
                                     n_boot=2000, seed=42)
        log(f"  {vname}: Δ = {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
        res["variants"][vname] = {"names": names, "metrics": agg2,
                                  "diff": {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                                           "hi": round(float(hi), 4)}}
    json.dump(res, open(OUT / "doc_graph_26.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
