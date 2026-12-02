"""步骤 58：消融柱状图 v2（海报风格重做版）。

相比 v1 的改动：
- 统一 12pt 网格 / 去边框 / 虚线水平网格，柱宽收窄、留白加大；
- 差异用彩色"胶囊"标签，不再用箭头；
- 特征消融改为横向条形 + 95% CI 误差线（不再把 CI 塞进文字）；
- 池权重拆成三个共享 x 轴的小面板，避免 24 个标签挤在一张图；
- K 档按"臂"分组，只标注最终臂数值。

    python scripts/58_ablation_charts_v2.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(r"E:\hd_st\datamining\final")
OUT = ROOT / "figs" / "ablation_v2"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("ch57", str(ROOT / "scripts" / "57_ablation_charts.py"))
ch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch)          # 复用 bge_k / k_sweep / j

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#E3E8EF",
    "axes.linewidth": 0.9,
    "xtick.color": "#4B5563",
    "ytick.color": "#8A94A6",
    "text.color": "#1F2937",
    "axes.grid": False,
})

NAVY = "#1F3A8A"
BLUE = "#2C6BF2"
BLUE_M = "#5B90F6"
BLUE_L = "#A8C3FA"
BLUE_XL = "#DCE7FE"
TEAL = "#0FA97A"
ORANGE = "#F97316"
ORANGE_L = "#FBD3B3"
RED = "#DC2626"
RED_L = "#FBD5D5"
GRAY = "#9CA3AF"
GRAY_L = "#E5E9F0"
INK = "#111827"


def style(ax, ylab=None, xlab=None, ygrid=True, ylim=None, left=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#E3E8EF")
    if ygrid:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#EFF2F7", lw=1.0)
    ax.tick_params(axis="both", length=0, labelsize=10.5)
    if ylab:
        ax.set_ylabel(ylab, fontsize=11.5, color="#374151", labelpad=8)
    if xlab:
        ax.set_xlabel(xlab, fontsize=11.5, color="#374151", labelpad=8)
    if ylim:
        ax.set_ylim(*ylim)


def head(ax, title, note=None):
    ax.set_title(title, fontsize=16, fontweight="bold", color=INK, pad=26 if note else 14)
    if note:
        ax.text(0.5, 1.005, note, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9.2, color="#8A94A6")


def pill(ax, x, y, text, color, fs=9.2):
    ax.text(x, y, text, ha="center", va="bottom", fontsize=fs, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=color, lw=0.8, alpha=0.95),
            zorder=6)


def vlabel(ax, bars, fs=10.2, dy=0.004):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, f"{h:.3f}", ha="center", va="bottom",
                fontsize=fs, color=INK, fontweight="medium")


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ------------- 图 1：架构组件递进 -------------
def chart1():
    items = [("baseline\n24 维·三路", ch.bge_k("bge2000_base24"), GRAY),
             ("+概念图第四路\n24 维·四路", ch.bge_k("bge2000_groute24"), RED),
             ("+MiniLM 并池\n24 维", ch.bge_k("bge2000_minilm24"), BLUE_M),
             ("+MiniLM 通道特征\n26 维", ch.bge_k("bge2000_minilm26"), BLUE),
             ("+图三维\n29 维", ch.bge_k("bge2000"), NAVY),
             ("+z-norm 融合\nGBDT×BGE", ch.j("diagnosis_out/pool_ablation/bge_gbdt_blend.json").get("2.25", 0.8745), TEAL)]
    base = items[0][1]
    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.83, bottom=0.16)
    xs = np.arange(len(items))
    bars = ax.bar(xs, [i[1] for i in items], width=0.52, color=[i[2] for i in items],
                  edgecolor="none", zorder=3)
    vlabel(ax, bars, fs=11)
    for i, (name, v, c) in enumerate(items[1:], start=1):
        d = v - base
        pill(ax, xs[i], v + 0.022, f"{d:+.3f}", RED if d < 0 else BLUE)
    ax.axhline(base, color=GRAY, ls=(0, (5, 4)), lw=1.1, zorder=2)
    ax.text(len(items) - 0.35, base + 0.004, "baseline", fontsize=9, color=GRAY, ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels([i[0] for i in items], fontsize=10.4, color="#4B5563")
    style(ax, "nDCG@10（test 2000 查询，BGE K25）", ylim=(0.60, 0.945))
    head(ax, "架构组件递进：24 维三路 → 29 维并池 → 分数融合",
         "零样本 bge-reranker-base · 候选池 1500 · 概念图第四路为负结果（红色）")
    save(fig, "1_架构组件递进.png")


# ------------- 图 2：微调 vs 零样本 -------------
def chart2():
    groups = ["baseline · 24 维", "old29 · 旧权重", "nw29 · 新权重"]
    zs = [ch.bge_k("bge2000_base24"), ch.bge_k("bge2000"), ch.bge_k("bge2000_nw_zs")]
    ft = [ch.bge_k("bge2000_base24_ft"), ch.bge_k("bge2000_old_ft"), ch.bge_k("bge2000_nw_ft")]
    fus = [np.nan, ch.j("diagnosis_out/pool_ablation/bge_gbdt_blend.json").get("2.25", 0.8745),
           ch.j("diagnosis_out/pool_ablation/blend_nw_ft.json").get("w=4.0", {}).get("ndcg", 0.9051)]
    x = np.arange(len(groups))
    w = 0.3
    fig, ax = plt.subplots(figsize=(11.4, 6.4))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.17)
    b1 = ax.bar(x - w / 2, zs, w, color=GRAY_L, edgecolor="none", label="零样本 BGE", zorder=3)
    b2 = ax.bar(x + w / 2, ft, w, color=NAVY, edgecolor="none", label="微调 BGE", zorder=3)
    vlabel(ax, b1, fs=10)
    vlabel(ax, b2, fs=10)
    for i, v in enumerate(fus):
        if not np.isfinite(v):
            continue
        ax.plot([x[i] + w / 2], [v], marker="D", ms=8, color=ORANGE, zorder=6,
                markeredgecolor="white", markeredgewidth=1.0)
        ax.text(x[i] + w / 2 + 0.045, v, f"融合 {v:.3f}", fontsize=8.8, color=ORANGE,
                ha="left", va="center")
    for i in range(len(groups)):
        pill(ax, x[i], max(zs[i], ft[i]) + 0.036, f"+{ft[i]-zs[i]:.3f}", TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=11, color="#4B5563")
    style(ax, "nDCG@10（test 2000，BGE K25）", ylim=(0.60, 0.975))
    ax.legend(loc="upper left", frameon=False, fontsize=10, ncol=2,
              bbox_to_anchor=(0.0, 1.0), handlelength=1.2)
    head(ax, "交叉编码器微调：三组架构稳定 +3.5 ~ +5.6 pt",
         "微调数据 dev 1800 查询 / 6893 对 · 橙色菱形为 +GBDT×BGE 融合点")
    save(fig, "2_微调对照.png")


# ------------- 图 3：特征消融（横向 + CI） -------------
def chart3():
    d = ch.j("diagnosis_out/pool_ablation/feature_ablation_29_nw.json")
    full = d["full"]["metrics"]["ndcg@10"]
    order = [("only_minilm2+graph3", "只留 MiniLM 两维 + 图三维"),
             ("only_tag4", "只留标签四维"),
             ("minus_minilm2", "去 MiniLM 两维"),
             ("minus_tag4", "去标签四维"),
             ("minus_graph3", "去图三维"),
             ("keep8_plus_tail", "8 维高 gain + 尾部 5 维"),
             ("minus_ppr3", "去 PPR 三维"),
             ("lean23_rankout", "精简 23 维（去 PPR+rank）"),
             ("minus_norm4", "去四维 score_norm"),
             ("lean23_normout", "精简 23 维（去 PPR+norm）"),
             ("lean20", "精简 20 维（去 PPR+rank+norm）"),
             ("minus_rank4", "去四维 rank_inv")]
    rows = [(name, d[k]["n"], d[k]["metrics"]["ndcg@10"], d[k]["diff_vs_full"])
            for k, name in order if d.get(k)]
    rows.sort(key=lambda r: r[2])
    ys = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12.2, 7.6))
    fig.subplots_adjust(left=0.30, right=0.965, top=0.80, bottom=0.13)
    vals = [r[2] for r in rows]
    colors = [GRAY if (r[3]["lo"] <= 0 <= r[3]["hi"]) else (BLUE if r[3]["diff"] > 0 else RED)
              for r in rows]
    ax.barh(ys, vals, height=0.56, color=colors, edgecolor="none", zorder=3)
    for i, (name, n, v, diff) in enumerate(rows):
        lo, hi = diff["lo"], diff["hi"]
        ax.plot([v + lo, v + hi], [i, i], color="#6B7280", lw=1.0, zorder=4,
                solid_capstyle="butt")
        for e in (v + lo, v + hi):
            ax.plot([e, e], [i - 0.14, i + 0.14], color="#6B7280", lw=1.0, zorder=4)
        sig = "ns" if (lo <= 0 <= hi) else "sig"
        ax.text(v + 0.012, i, f"{v:.3f}   ({diff['diff']:+.3f}, {sig})", va="center",
                fontsize=9.4, color=INK)
    ax.axvline(full, color=ORANGE, ls=(0, (5, 4)), lw=1.2, zorder=2)
    ax.text(full, len(rows) - 0.35, f"full 29 维 = {full:.3f}", color=ORANGE, fontsize=9.6,
            ha="left", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]}（{r[1]} 维）" for r in rows], fontsize=10.2, color="#374151")
    ax.set_xlim(min(vals) - 0.06, full + 0.22)
    style(ax, xlab="GBDT 全池 nDCG@10（test 2000，新池权重 0.10/0.30/1.50 + MiniLM 2.00）",
          ygrid=False)
    ax.grid(axis="x", color="#EFF2F7", lw=1.0)
    ax.set_axisbelow(True)
    head(ax, "29 维特征族消融（新权重复核）",
         "误差线 = 配对 bootstrap 95% CI；蓝色显著负向、灰色 CI 跨 0（ns）")
    save(fig, "3_特征消融_新权重.png")


# ------------- 图 4：池融合权重（三面板） -------------
def chart4():
    cfgs = [("三路旧\n.5/.3/1.0", 0.8560, 0.4495, 0.3177),
            ("+M0.3\n旧主配置", 0.9620, 0.5260, 0.3990),
            ("+M1.0", 0.9660, 0.6235, 0.4864),
            ("+M1.5", 0.9690, 0.6435, 0.5025),
            ("b.25/c1.5\n/M1.5", 0.9690, 0.6655, 0.5192),
            ("b.10/c1.5\n/M1.5", 0.9720, 0.6760, 0.5270),
            ("b.10/c1.5\n/M2.0 最终", 0.9710, 0.6705, 0.5311),
            ("b.00/c1.5\n/M2.5", 0.9715, 0.6555, 0.5261)]
    metrics = [("池召回", 1, BLUE_L, BLUE), ("池 R@10", 2, ORANGE_L, ORANGE),
               ("池 nDCG@10", 3, "#BFEFDD", TEAL)]
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 7.6), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.14, hspace=0.18)
    xs = np.arange(len(cfgs))
    for ax, (name, idx, light, strong) in zip(axes, metrics):
        vals = [c[idx] for c in cfgs]
        cols = [strong if i == 6 else light for i in range(len(cfgs))]
        bars = ax.bar(xs, vals, width=0.56, color=cols, edgecolor="none", zorder=3)
        for i, b in enumerate(bars):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center",
                    va="bottom", fontsize=9.4, color=INK if i == 6 else "#6B7280",
                    fontweight="bold" if i == 6 else "normal")
        ax.set_ylabel(name, fontsize=11, color="#374151")
        style(ax, ylim=(min(vals) - 0.045, max(vals) + 0.045))
        ax.set_yticks([round(min(vals), 2), round(max(vals), 2)])
    axes[-1].set_xticks(xs)
    axes[-1].set_xticklabels([c[0] for c in cfgs], fontsize=9.6, color="#4B5563")
    head(axes[0], "池融合权重：召回很快饱和，精度才是调节目标",
         "dense 固定 0.30 · b = bm25 权重、c = concept 权重、M = MiniLM 并池权重（depth 1500）· 深色 = 最终配置")
    save(fig, "4_池融合权重.png")


# ------------- 图 5：K 档 -------------
def chart5():
    arms = [("baseline\n零样本", "bge2000_base24", GRAY_L, GRAY),
            ("baseline\n微调", "bge2000_base24_ft", "#E4E7EC", "#6B7280"),
            ("old29\n零样本", "bge2000", ORANGE_L, ORANGE),
            ("old29\n微调", "bge2000_old_ft", "#F8C39B", "#D2691E"),
            ("nw29\n零样本", "bge2000_nw_zs", BLUE_L, BLUE_M),
            ("nw29\n微调（最终）", "bge2000_nw_ft", NAVY, NAVY)]
    ks = ["10", "15", "20", "25"]
    fallback = {"bge2000": [0.8343, 0.8430, 0.8452, 0.8444],
                "bge2000_base24": [0.6283, 0.6465, 0.6584, 0.6713]}
    x = np.arange(len(arms))
    w = 0.19
    fig, ax = plt.subplots(figsize=(12.6, 6.6))
    fig.subplots_adjust(left=0.08, right=0.80, top=0.82, bottom=0.17)
    for j, k in enumerate(ks):
        vals = []
        for _, arm, _, _ in arms:
            v = ch.bge_k(arm, k)
            if not np.isfinite(v):
                ks_ = ch.k_sweep(arm)
                v = ks_[j] if ks_ else fallback[arm][j]
            vals.append(v)
        bars = ax.bar(x + (j - 1.5) * w, vals, w, color=[a[2] for a in arms],
                      edgecolor=[a[3] for a in arms], linewidth=0.7,
                      label=f"K={k}", zorder=3)
        for b in bars[5:]:  # 只标注最终臂
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center",
                    va="bottom", fontsize=9, color=NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms], fontsize=10.2, color="#4B5563")
    style(ax, "nDCG@10（test 2000 查询）", ylim=(0.60, 0.96))
    handles = [Line2D([0], [0], color=c, lw=0, marker="s", ms=9,
                      markerfacecolor=c, markeredgecolor="white", label=f"K={k}")
               for k, c in zip(ks, [BLUE_XL, BLUE_L, BLUE_M, NAVY])]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False,
              fontsize=10, title="级联 top-in", title_fontsize=10.5, handletextpad=0.5)
    head(ax, "级联 K 档：CE 越强，最优点越向右移",
         "零样本时代峰值在 K20（0.8452）；微调后 K25 达 0.9054，且仍在上升")
    save(fig, "5_K档扫描.png")


if __name__ == "__main__":
    chart1()
    chart2()
    chart3()
    chart4()
    chart5()
    print("done")
