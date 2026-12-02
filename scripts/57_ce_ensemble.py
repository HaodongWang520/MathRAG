"""步骤 57：两个交叉编码器（零样本 / 微调）的分数集成，以及三路（+GBDT）对照。

同一批 5 万对上已有两套 CE 分数，集成零额外推理成本。

    python scripts/57_ce_ensemble.py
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

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
COLS = [0, 1, 3]
K = 25


def load(tag):
    obj = joblib.load(CACHE / f"{tag}.joblib")
    X, y, meta, G = obj
    return np.hstack([X, G[:, COLS]]).astype(np.float32), y, meta


def zrows(m):
    return (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-9)


def main() -> None:
    spec = importlib.util.spec_from_file_location("c26", str(ROOT / "scripts" / "26_cascade_k_sweep.py"))
    c26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c26)

    Xd, yd, md = load("nw_dev_f26_minilm_g")
    Xt, yt, mt = load("nw_test_f26_minilm_g")
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    del Xd, Xt, yd, yt, g

    tops, G = [], []
    for i in range(len(mt)):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])[:K]
        tops.append([mt[i]["ids"][j] for j in o])
        G.append(gs[s:e][o])
    metas = mt

    zs = np.load(ROOT / "diagnosis_out" / "bge2000_nw_zs" / f"bge_scores_2000x{K}.npz", allow_pickle=True)
    ft = np.load(ROOT / "diagnosis_out" / "bge2000_nw_ft" / f"bge_scores_2000x{K}.npz", allow_pickle=True)
    assert zs["qids"].tolist() == ft["qids"].tolist() == [m["qid"] for m in mt], "三条 run 的 qid 顺序不一致"
    sc_zs = zs["scores"].reshape(-1, K)
    sc_ft = ft["scores"].reshape(-1, K)
    Gn = np.array(G, dtype=np.float64)

    def ndcg_of(orders):
        vals = []
        for o, t, m in zip(orders, tops, metas):
            gold = set(m["gold"])
            vals.append(metrics_for_query([t[j] for j in o], list(gold),
                                          {d: 1.0 for d in gold}, [10])["ndcg@10"])
        return float(np.mean(vals)), vals

    pure_vals = ndcg_of([list(np.argsort(-sc_ft[i])) for i in range(len(metas))])[1]
    nd_pure = float(np.mean(pure_vals))
    print(f"纯微调 CE K25 = {nd_pure:.4f}", flush=True)

    Zzs, Zft, Zg = zrows(sc_zs), zrows(sc_ft), zrows(Gn)
    res = {"pure_ft": round(nd_pure, 4)}

    print("\n① 微调 CE + w·零样本 CE（同批分数，零额外成本）")
    for w in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5):
        blend = Zft + w * Zzs
        orders = [list(np.argsort(-blend[i])) for i in range(len(metas))]
        nd, vals = ndcg_of(orders)
        d, lo, hi = paired_bootstrap(vals, pure_vals, n_boot=2000, seed=42)
        res[f"ens_zs_w{w}"] = {"ndcg": round(nd, 4), "delta": [round(d, 4), round(lo, 4), round(hi, 4)]}
        print(f"  w={w:<5} nDCG@10={nd:.4f}  Δvs纯微调 {d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)

    print("\n② 集成 + 少量 GBDT（w_ens 取上表最优后固定 0.5，再加 w_g·GBDT）")
    for wg in (0.0, 0.5, 1.0, 2.0):
        blend = Zft + 0.5 * Zzs + wg * Zg
        orders = [list(np.argsort(-blend[i])) for i in range(len(metas))]
        nd, vals = ndcg_of(orders)
        d, lo, hi = paired_bootstrap(vals, pure_vals, n_boot=2000, seed=42)
        res[f"ens_gbdt_w{wg}"] = {"ndcg": round(nd, 4), "delta": [round(d, 4), round(lo, 4), round(hi, 4)]}
        print(f"  w_g={wg:<5} nDCG@10={nd:.4f}  Δvs纯微调 {d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)

    json.dump(res, open(OUT / "ce_ensemble_n2000.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("已写 pool_ablation/ce_ensemble_n2000.json")


if __name__ == "__main__":
    main()
