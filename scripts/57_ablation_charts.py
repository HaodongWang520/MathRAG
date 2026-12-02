"""步骤 57：绘 5 张消融柱状图（海报用，300 dpi，中文）。

    python scripts/57_ablation_charts.py
输出 figs/ablation/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

ROOT = Path(r"E:\hd_st\datamining\final")
OUT = ROOT / "figs" / "ablation"
OUT.mkdir(parents=True, exist_ok=True)

C = dict(blue="#4C6EF5", orange="#F76707", green="#12B886", violet="#845EF7",
         gray="#ADB5BD", dark="#343A40", light="#DEE2E6", red="#E03131")
FALLBACK = {
    "base24": 0.6713, "base24_ft": 0.7067, "groute24": None, "minilm24": None,
    "minilm26": None, "old29": 0.8444, "old29_ft": 0.8988, "nw29_zs": 0.8493,
    "nw29_ft": 0.9054,
}


def j(path: str) -> dict:
    p = ROOT / path
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def bge_k(arm: str, k: str = "25", field: str = "ndcg@10"):
    """从各臂 agg.json 里取 BGE 在 K 档的指标。"""
    for name in ("agg.json", "agg_2000.json"):
        d = j(f"diagnosis_out/{arm}/{name}")
        if d.get("bge"):
            return float(d["bge"].get(k, {}).get(field, np.nan))
        if d.get("bge_k25") and k == "25":
            return float(d["bge_k25"][field])
    return np.nan


def k_sweep(arm: str):
    """旧最终臂只有 bge_k25，K 档数据在 k_sweep_2000.json。"""
    d = j(f"diagnosis_out/{arm}/k_sweep_2000.json")
    if d:
        return [float(d[k]["ndcg@10"]) for k in ("10", "15", "20", "25")]
    return None


def head(ax, main: str, sub: str, size: float = 14.5, pad: float = 24, gap: float = 6):
    """标题 + 副标题：副标题按「点」偏移贴坐标区上沿，避免与标题字压行。"""
    ax.set_title(main, fontsize=size, pad=pad)
    ax.annotate(sub, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, gap),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=9.2, color="#6C757D")


def save(fig, name: str):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def label(ax, bars, fmt="{:.3f}", size=9, dy=0.006, color=None):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center",
                va="bottom", fontsize=size, color=color or C["dark"])


# ---------------- 图 1：架构组件递进 ----------------------------
def chart1():
    rows = [
        ("baseline\n24 维·三路", bge_k("bge2000_base24")),
        ("+概念图第四路\n24 维·四路", bge_k("bge2000_groute24")),
        ("+MiniLM 并池\n24 维", bge_k("bge2000_minilm24")),
        ("+MiniLM 通道特征\n26 维", bge_k("bge2000_minilm26")),
        ("+图三维\n29 维", bge_k("bge2000")),
        ("+z-norm 融合\nGBDT×BGE", j("diagnosis_out/pool_ablation/bge_gbdt_blend.json").get("2.25", 0.8745)),
    ]
    xs = [r[0] for r in rows]
    ys = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(12.4, 6.2))
    colors = [C["gray"], C["red"], C["blue"], C["blue"], C["blue"], C["green"]]
    bars = ax.bar(xs, ys, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
    label(ax, bars, size=10.5)
    for i in range(1, len(ys)):
        ax.annotate("", xy=(i, ys[i]), xytext=(i - 1, ys[i - 1]),
                    arrowprops=dict(arrowstyle="->", color=C["light"], lw=1.2))
    ax.set_ylim(0.60, 0.95)
    ax.set_ylabel("nDCG@10（test 2000 查询，BGE K25）", fontsize=12)
    head(ax, "架构组件递进：从 24 维三路到 29 维并池 + 分数融合",
         "零样本 bge-reranker-base；候选池 1500；概念图第四路为负结果（−0.0049 vs baseline @300）",
         size=15, pad=26)
    ax.grid(axis="y", color=C["light"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=10.5)
    save(fig, "1_架构组件递进.png")


# ---------------- 图 2：微调 vs 零样本（含融合） ----------------------------
def chart2():
    groups = ["baseline 24 维\n（三路·旧权重）", "old29\n（旧权重+M0.3）", "nw29\n（新权重+M2.0）"]
    zs = [bge_k("bge2000_base24"), bge_k("bge2000"), bge_k("bge2000_nw_zs")]
    ft = [bge_k("bge2000_base24_ft"), bge_k("bge2000_old_ft"), bge_k("bge2000_nw_ft")]
    fus = [float(j("diagnosis_out/pool_ablation/blend_base24_ft.json").get("best", {}).get("ndcg", 0.7080)),
           float(j("diagnosis_out/pool_ablation/blend_old_ft.json").get("best", {}).get("ndcg", 0.8993)),
           float(j("diagnosis_out/pool_ablation/blend_nw_ft.json").get("best", {}).get("ndcg", 0.9051))]

    x = np.arange(len(groups))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.4, 6.2))
    b1 = ax.bar(x - w, zs, w, label="零样本 BGE", color=C["gray"], edgecolor="white")
    b2 = ax.bar(x, ft, w, label="微调 BGE", color=C["blue"], edgecolor="white")
    b3 = ax.bar(x + w, fus, w, label="微调 BGE + GBDT×BGE 融合", color=C["green"], edgecolor="white")
    label(ax, b1, size=9.6)
    label(ax, b2, size=9.6)
    label(ax, b3, size=9.6)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10.5)
    ax.set_ylim(0.60, 0.96)
    ax.set_ylabel("nDCG@10（test 2000，BGE K25）", fontsize=12)
    head(ax, "交叉编码器微调：三组架构上稳定 +3.5 ~ +5.6 pt，融合层在微调后已无增益",
         "融合 = 簇内 z-norm 后 z(GBDT)+w·z(BGE)，w 扫 0→6；微调后最优 w 的增益 "
         "+0.0013 / +0.0005 / −0.0003，CI 全部跨 0", size=14, pad=26)
    ax.legend(loc="upper left", frameon=False, fontsize=9.6, ncol=3)
    ax.grid(axis="y", color=C["light"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "2_微调对照.png")


# ---------------- 图 3：29 维特征消融（新权重复核） ----------------------------
def chart3():
    d = j("diagnosis_out/pool_ablation/feature_ablation_29_nw.json")
    if not d:
        print("skip chart3：缺少 feature_ablation_29_nw.json")
        return
    full = d["full"]["metrics"]["ndcg@10"]
    order = [
        ("only_minilm2+graph3", "只留 MiniLM 两维 + 图三维"),
        ("only_tag4", "只留标签四维"),
        ("minus_tag4", "去标签四维"),
        ("minus_minilm2", "去 MiniLM 两维"),
        ("minus_graph3", "去图三维"),
        ("lean20", "精简 20 维（去 PPR+rank+norm）"),
        ("keep8_plus_tail", "8 维高 gain + 尾部 5 维"),
        ("lean23_rankout", "精简 23 维（去 PPR+rank）"),
        ("lean23_normout", "精简 23 维（去 PPR+norm）"),
        ("minus_norm4", "去四维 score_norm"),
        ("minus_rank4", "去四维 rank_inv"),
        ("minus_ppr3", "去 PPR 三维"),
    ]
    rows = []
    for key, name in order:
        v = d.get(key)
        if not v:
            continue
        rows.append((name, v["n"], v["metrics"]["ndcg@10"], v["diff_vs_full"]))
    rows.sort(key=lambda r: r[2])
    ys = np.arange(len(rows))
    vals = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(11.6, 7.2))
    colors = [C["gray"] if r[3]["lo"] <= 0 <= r[3]["hi"] else
              (C["blue"] if r[3]["diff"] > 0 else C["red"]) for r in rows]
    bars = ax.barh(ys, vals, color=colors, height=0.62, edgecolor="white")
    for i, (name, n, v, diff) in enumerate(rows):
        star = "" if diff["lo"] <= 0 <= diff["hi"] else " *"
        ax.text(v + 0.004, i, f"{v:.4f}  ({diff['diff']:+.4f}{star})", va="center", fontsize=9.5,
                color=C["dark"])
    ax.axvline(full, color=C["orange"], ls="--", lw=1.4)
    ax.text(full, len(rows) - 0.4, f"full 29 维 {full:.4f}", color=C["orange"], fontsize=10,
            ha="left", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]}（{r[1]} 维）" for r in rows], fontsize=10)
    ax.set_xlim(min(vals) - 0.05, full + 0.09)
    ax.set_xlabel("GBDT 全池 nDCG@10（test 2000，新池权重 0.10/0.30/1.50 + MiniLM 2.00）", fontsize=11.5)
    head(ax, "29 维特征族消融（新权重复核）：MiniLM 通道与标签族贡献最大，PPR 三维可有可无",
         "* 表示配对 bootstrap 95% CI 不含 0；灰底为 CI 跨 0", size=14.5, pad=26)
    ax.grid(axis="x", color=C["light"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "3_特征消融_新权重.png")


# ---------------- 图 4：池融合权重 ----------------------------
def chart4():
    cfgs = [
        ("三路旧\n0.5/0.3/1.0", 0.8560, 0.4495, 0.3177),
        ("+M0.3（旧主配置）", 0.9620, 0.5260, 0.3990),
        ("+M1.0", 0.9660, 0.6235, 0.4864),
        ("+M1.5", 0.9690, 0.6435, 0.5025),
        ("b0.25/c1.5/M1.5", 0.9690, 0.6655, 0.5192),
        ("b0.10/c1.5/M1.5", 0.9720, 0.6760, 0.5270),
        ("b0.10/c1.5/M2.0\n（最终）", 0.9710, 0.6705, 0.5311),
        ("b0.00/c1.5/M2.5", 0.9715, 0.6555, 0.5261),
    ]
    x = np.arange(len(cfgs))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    series = [("池召回", 0, C["blue"]), ("池 R@10", 1, C["orange"]), ("池 nDCG@10", 2, C["green"])]
    for name, idx, color in series:
        vals = [c[1 + idx] for c in cfgs]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=name, color=color, edgecolor="white")
        label(ax, bars, size=8.6, dy=0.004)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs], fontsize=9.6)
    ax.set_ylim(0.28, 1.02)
    ax.set_ylabel("指标值（test 2000 查询，池 1500，RRF k=60）", fontsize=11.5)
    head(ax, "池融合权重：召回很快饱和，精度（R@10 / nDCG）才是权重的调节目标",
         "dense 全程固定 0.30；b=bm25 权重、c=concept 权重、M=MiniLM 并池权重（depth 1500）",
         size=14, pad=26)
    ax.legend(loc="lower right", frameon=False, fontsize=10, ncol=3)
    ax.grid(axis="y", color=C["light"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "4_池融合权重.png")


# ---------------- 图 5：K 档 ----------------------------
def chart5():
    ks = ["10", "15", "20", "25", "30", "40"]
    zs_arms = [("baseline 24 维", "bge2000_base24", C["gray"], "#495057"),
               ("old29（M0.3）", "bge2000", "#FFC9C9", C["red"]),
               ("nw29（新权重）", "bge2000_nw_zs", "#A5D8FF", C["blue"])]
    ft_arms = [("baseline 24 维", "bge2000_base24_ft", C["gray"], "#495057"),
               ("old29（M0.3）", "bge2000_old_ft", "#FFC9C9", C["red"]),
               ("nw29（新权重·最终）", "bge2000_nw_ft", C["blue"], "#1C3FA8")]
    fallback = {"bge2000": [0.8343, 0.8430, 0.8452, 0.8444],
                "bge2000_base24": [0.6283, 0.6465, 0.6584, 0.6713]}

    def curve(arm):
        d = j(f"diagnosis_out/{arm}/agg_k40.json")
        bc = d.get("bge", {}) if d else {}
        ks_vals = k_sweep(arm) if arm == "bge2000" else None
        vals = []
        for i, k in enumerate(ks):
            v = float(bc.get(k, {}).get("ndcg@10", np.nan)) if k in bc else np.nan
            if np.isnan(v):
                v = bge_k(arm, k)
            if np.isnan(v):
                v = ks_vals[i] if (ks_vals and i < len(ks_vals)) else fallback[arm][i]
            vals.append(v)
        return vals

    x = np.arange(len(ks))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.2), sharey=True)
    for ax, arms, ttl in ((axes[0], zs_arms, "零样本 bge-reranker-base"),
                          (axes[1], ft_arms, "微调 BGE（dev 1800 查询）")):
        for i, (name, arm, color, edge) in enumerate(arms):
            vals = curve(arm)
            bars = ax.bar(x + (i - 1) * w, vals, w, label=name, color=color,
                          edgecolor=edge, linewidth=0.8)
            label(ax, bars, size=7.6, dy=0.004)
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={k}" for k in ks], fontsize=10.5)
        ax.set_title(ttl, fontsize=13, pad=10)
        ax.grid(axis="y", color=C["light"], lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("nDCG@10（test 2000 查询）", fontsize=12)
    axes[0].set_ylim(0.55, 0.96)
    fig.suptitle("级联 K 档：微调臂随 K 继续上升，零样本在 K25–30 已饱和", fontsize=15, y=0.985)
    fig.text(0.5, 0.918, "K30/K40 本次补算（每查询 GBDT top-40 重新打分）；nw29 微调 K25→K30 +0.76pt、"
                         "K25→K40 +1.51pt（CI 均不含 0），nw29 零样本两档均不显著",
             ha="center", fontsize=9.1, color="#6C757D")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "5_K档扫描.png")


if __name__ == "__main__":
    chart1()
    chart2()
    chart3()
    chart4()
    chart5()
    print("done")
