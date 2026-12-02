"""步骤 56：融合层到底有没有空间——线性加大 w、rank-RRF、按 CE 置信度门控三种形式全扫。

读 53 存下的 bge2000_nw_ft/bge_scores_2000x25.npz（GBDT 与微调 CE 分数都在里面）。

    python scripts/56_fusion_probe.py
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
ARM = ROOT / "diagnosis_out" / "bge2000_nw_ft"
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
    z = np.load(ARM / f"bge_scores_2000x{K}.npz", allow_pickle=True)
    qids = z["qids"].tolist()
    sc = z["scores"].reshape(-1, K)
    idx = {m["qid"]: i for i, m in enumerate(mt)}
    order = [idx[q] for q in qids]
    tops = [tops[i] for i in order]
    G = np.array([G[i] for i in order], dtype=np.float64)
    metas = [mt[i] for i in order]

    def ndcg_of(orders):
        vals = []
        for o, t, m in zip(orders, tops, metas):
            gold = set(m["gold"])
            vals.append(metrics_for_query([t[j] for j in o], list(gold),
                                          {d: 1.0 for d in gold}, [10])["ndcg@10"])
        return float(np.mean(vals)), vals

    Rb, Gz = zrows(sc), zrows(G)
    pure_orders = [list(np.argsort(-sc[i])) for i in range(len(metas))]
    nd_pure, pure_vals = ndcg_of(pure_orders)
    print(f"纯 CE K25 nDCG@10={nd_pure:.4f}", flush=True)

    res = {"pure_ce": round(nd_pure, 4)}

    # ① 线性 z-blend：w 一路加大，看是否单调收敛到纯 CE
    print("\n① 线性 z-blend（w→∞ 即纯 CE）")
    for w in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 50.0):
        blend = Gz + w * Rb if w else Gz
        orders = [list(np.argsort(-blend[i])) for i in range(len(metas))]
        nd, vals = ndcg_of(orders)
        d, lo, hi = paired_bootstrap(vals, pure_vals, n_boot=2000, seed=42)
        res[f"zblend_w{w}"] = {"ndcg": round(nd, 4), "delta": [round(d, 4), round(lo, 4), round(hi, 4)]}
        print(f"  w={w:<5} nDCG@10={nd:.4f}  Δvs纯CE {d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)

    # ② rank-RRF：只看名次，不看分数尺度
    print("\n② rank-RRF（CE 名次权重固定 1，GBDT 名次权重 r 扫描）")
    for r in (0.0, 0.2, 0.5, 1.0, 2.0, 4.0):
        rs = np.arange(1, K + 1)
        ce_s = 1.0 / (60 + rs)
        gb_s = r / (60 + rs)
        orders = []
        for i in range(len(metas)):
            o_ce = np.argsort(-sc[i])
            o_gb = np.argsort(-G[i])
            s = np.zeros(K)
            s[o_ce] += ce_s
            s[o_gb] += gb_s
            orders.append(list(np.argsort(-s)))
        nd, vals = ndcg_of(orders)
        d, lo, hi = paired_bootstrap(vals, pure_vals, n_boot=2000, seed=42)
        res[f"rrf_r{r}"] = {"ndcg": round(nd, 4), "delta": [round(d, 4), round(lo, 4), round(hi, 4)]}
        print(f"  r={r:<5} nDCG@10={nd:.4f}  Δvs纯CE {d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)

    # ③ 置信度门控：CE 前两名分差小（不确定）的查询才掺 GBDT，其余保持纯 CE
    print("\n③ 按 CE 置信度门控（只在 CE 前二名分差最小的 q 比例上掺 w=1.5）")
    margin = sc[:, 0] - sc[:, 1]
    for q in (0.25, 0.5, 0.75):
        thr = float(np.quantile(margin, q))
        blend = Gz + 1.5 * Rb
        orders = []
        for i in range(len(metas)):
            src = Gz[i] + 1.5 * Rb[i] if margin[i] <= thr else sc[i]
            orders.append(list(np.argsort(-src)))
        nd, vals = ndcg_of(orders)
        d, lo, hi = paired_bootstrap(vals, pure_vals, n_boot=2000, seed=42)
        res[f"gate_q{q}"] = {"ndcg": round(nd, 4), "delta": [round(d, 4), round(lo, 4), round(hi, 4)],
                             "coverage": q, "thr": round(thr, 3)}
        print(f"  q={q:<5} 覆盖 {q:.0%} 查询 nDCG@10={nd:.4f}  Δvs纯CE {d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)

    # ④ 互补性体检：两排序前 10 重叠度、各自独占命中
    agree, ce_only_hit, gb_only_hit = [], [], []
    for i, m in enumerate(metas):
        gold = set(m["gold"])
        ce_top = set(np.argsort(-sc[i])[:10].tolist())
        gb_top = set(np.argsort(-G[i])[:10].tolist())
        agree.append(len(ce_top & gb_top) / 10)
        ce_hits = {j for j in ce_top if tops[i][j] in gold}
        gb_hits = {j for j in gb_top if tops[i][j] in gold}
        ce_only_hit.append(1.0 if ce_hits - gb_hits else 0.0)
        gb_only_hit.append(1.0 if gb_hits - ce_hits else 0.0)
    print(f"\n④ 前 10 重叠度 = {np.mean(agree):.3f}；CE 独占命中率 = {np.mean(ce_only_hit):.3f}；"
          f"GBDT 独占命中率 = {np.mean(gb_only_hit):.3f}")
    res["top10_overlap"] = round(float(np.mean(agree)), 3)
    res["ce_only_hit_rate"] = round(float(np.mean(ce_only_hit)), 3)
    res["gbdt_only_hit_rate"] = round(float(np.mean(gb_only_hit)), 3)

    json.dump(res, open(OUT / "fusion_probe_nw_ft.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("已写 pool_ablation/fusion_probe_nw_ft.json")


if __name__ == "__main__":
    main()
