"""步骤 58：五张消融图的三个美化版本（清爽学术 / 深色会议 / 柔和渐变）。

    python scripts/58_ablation_charts_styled.py
输出 figs/ablation/<style>/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(r"E:\hd_st\datamining\final")

THEMES = {
    "A_清爽学术": dict(
        bg="#FFFFFF", ax_bg="#FFFFFF", fg="#111827", muted="#6B7280", grid="#E5E7EB",
        grid_lw=0.8, grid_ls=(0, (4, 4)), edge="#FFFFFF", edge_lw=1.6, bar_alpha=1.0,
        gradient=False, title_size=15.5, label_size=10.2,
        palette=["#2563EB", "#0EA5E9", "#14B8A6", "#8B5CF6", "#F59E0B", "#94A3B8"],
        accent="#EF4444", line="#F59E0B", note_color="#64748B",
    ),
    "B_深色会议": dict(
        bg="#0B1220", ax_bg="#0B1220", fg="#E5E7EB", muted="#94A3B8", grid="#1E293B",
        grid_lw=1.0, grid_ls="-", edge="#0B1220", edge_lw=1.2, bar_alpha=0.95,
        gradient=False, title_size=16, label_size=10.2,
        palette=["#38BDF8", "#22D3EE", "#34D399", "#A78BFA", "#FBBF24", "#64748B"],
        accent="#FB7185", line="#FBBF24", note_color="#94A3B8",
    ),
    "C_柔和渐变": dict(
        bg="#F8FAFC", ax_bg="#FFFFFF", fg="#1E293B", muted="#64748B", grid="#E2E8F0",
        grid_lw=0.8, grid_ls="-", edge="#FFFFFF", edge_lw=0.0, bar_alpha=1.0,
        gradient=True, grad_light="#FFFFFF", title_size=15.5, label_size=10.2,
        palette=["#3B82F6", "#06B6D4", "#10B981", "#7C3AED", "#F59E0B", "#64748B"],
        accent="#F43F5E", line="#0EA5E9", note_color="#64748B",
    ),
}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def j(path: str) -> dict:
    p = ROOT / path
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def bge_k(arm: str, k: str = "25", field: str = "ndcg@10"):
    for name in ("agg.json", "agg_2000.json"):
        d = j(f"diagnosis_out/{arm}/{name}")
        if d.get("bge"):
            return float(d["bge"].get(k, {}).get(field, np.nan))
        if d.get("bge_k25") and k == "25":
            return float(d["bge_k25"][field])
    return np.nan


def k_sweep(arm: str):
    d = j(f"diagnosis_out/{arm}/k_sweep_2000.json")
    return [float(d[k]["ndcg@10"]) for k in ("10", "15", "20", "25")] if d else None


def setup(ax, th, ylab, ylim, title, subtitle):
    ax.set_facecolor(th["ax_bg"])
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylab, fontsize=11.6, color=th["fg"], labelpad=8)
    ax.set_title(title, fontsize=th["title_size"], color=th["fg"], pad=30, fontweight="semibold")
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.4, color=th["note_color"])
    ax.grid(axis="y", color=th["grid"], lw=th["grid_lw"], ls=th["grid_ls"])
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(th["grid"])
    ax.tick_params(colors=th["fg"], labelsize=10.3)


def vbars(ax, xs, vals, width, colors, th, fmt="{:.3f}", size=None, dy=0.004, skip_nan=True):
    """竖柱：style C 走渐变填充。"""
    size = size or th["label_size"]
    for x, v, c in zip(xs, vals, colors):
        if skip_nan and (v is None or np.isnan(v)):
            continue
        if th["gradient"]:
            r = Rectangle((x - width / 2, 0), width, v, transform=ax.transData, fc="none", ec="none")
            ax.add_patch(r)
            cmap = LinearSegmentedColormap.from_list("g", [th["grad_light"], c])
            im = ax.imshow(np.linspace(0, 1, 128).reshape(-1, 1),
                           extent=[x - width / 2, x + width / 2, 0, v], origin="lower",
                           cmap=cmap, aspect="auto", zorder=2, interpolation="bicubic")
            im.set_clip_path(r)
            ax.add_patch(Rectangle((x - width / 2, 0), width, v, transform=ax.transData,
                                   fc="none", ec=c, lw=1.0, zorder=3))
        else:
            ax.bar([x], [v], width, color=c, alpha=th["bar_alpha"],
                   edgecolor=th["edge"], linewidth=th["edge_lw"], zorder=2)
        ax.text(x, v + dy, fmt.format(v), ha="center", va="bottom", fontsize=size,
                color=th["fg"], zorder=6)


def hbars(ax, ys, vals, height, colors, th, texts, fmt="{:.4f}", size=9.6):
    """横柱：style C 走水平渐变。"""
    xmin = min(vals + [0.0])
    for y, v, c, t in zip(ys, vals, colors, texts):
        if th["gradient"]:
            left = xmin if xmin < 0 else 0.0
            r = Rectangle((left, y - height / 2), v - left, height, transform=ax.transData,
                          fc="none", ec="none")
            ax.add_patch(r)
            cmap = LinearSegmentedColormap.from_list("g", [th["grad_light"], c])
            im = ax.imshow(np.linspace(0, 1, 128).reshape(1, -1),
                           extent=[left, v, y - height / 2, y + height / 2], origin="lower",
                           cmap=cmap, aspect="auto", zorder=2, interpolation="bicubic")
            im.set_clip_path(r)
            ax.add_patch(Rectangle((left, y - height / 2), v - left, height, transform=ax.transData,
                                   fc="none", ec=c, lw=1.0, zorder=3))
        else:
            ax.barh([y], [v], height, color=c, alpha=th["bar_alpha"],
                    edgecolor=th["edge"], linewidth=th["edge_lw"], zorder=2)
        ax.text(v + 0.004, y, t, va="center", ha="left", fontsize=size, color=th["fg"], zorder=6)


# ---------------------------------------------------------------- 图 1
def chart1(th, outdir):
    rows = [
        ("baseline\n24 维·三路", bge_k("bge2000_base24"), 5),
        ("+概念图第四路\n24 维·四路", bge_k("bge2000_groute24"), 5),
        ("+MiniLM 并池\n24 维", bge_k("bge2000_minilm24"), 0),
        ("+MiniLM 通道特征\n26 维", bge_k("bge2000_minilm26"), 0),
        ("+图三维\n29 维", bge_k("bge2000"), 0),
        ("+z-norm 融合\nGBDT×BGE", float(j("diagnosis_out/pool_ablation/bge_gbdt_blend.json").get("2.25", 0.8745)), 4),
    ]
    xs = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    fig.patch.set_facecolor(th["bg"])
    setup(ax, th, "nDCG@10（test 2000 查询，BGE K25）", (0.62, 0.94),
          "架构组件递进：24 维三路 → 29 维并池 → 分数融合",
          "零样本 bge-reranker-base ｜ 候选池 1500 ｜ 概念图第四路为负结果（−0.0042）")
    colors = [th["palette"][i] for i in [5, 5, 0, 0, 0, 4]]
    colors[1] = th["accent"]
    vbars(ax, xs, [r[1] for r in rows], 0.58, colors, th, size=10.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in rows], color=th["fg"], fontsize=10.4)
    ax.annotate("−0.0042", (1, rows[1][1] + 0.016), ha="center", fontsize=9.6, color=th["accent"])
    for i in range(len(rows) - 1, 0, -1):
        if i == 1:
            continue
        ax.annotate(f"+{rows[i][1]-rows[i-1][1]:.4f}" if rows[i][1] > rows[i - 1][1] else "",
                    ((i + i - 1) / 2, max(rows[i][1], rows[i - 1][1]) + 0.022), ha="center",
                    fontsize=9.2, color=th["muted"])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    fig.savefig(outdir / "1_架构组件递进.png", dpi=300, bbox_inches="tight", facecolor=th["bg"])
    plt.close(fig)


# ---------------------------------------------------------------- 图 2
def chart2(th, outdir):
    groups = ["baseline 24 维\n三路 · 旧权重", "old29\n旧权重 + M0.3", "nw29\n新权重 + M2.0"]
    zs = [bge_k("bge2000_base24"), bge_k("bge2000"), bge_k("bge2000_nw_zs")]
    ft = [bge_k("bge2000_base24_ft"), bge_k("bge2000_old_ft"), bge_k("bge2000_nw_ft")]
    fus = [np.nan,
           float(j("diagnosis_out/pool_ablation/bge_gbdt_blend.json").get("2.25", 0.8745)),
           float(j("diagnosis_out/pool_ablation/blend_nw_ft.json").get("w=4.0", {}).get("ndcg", 0.9051))]
    notes = [None, "零样本+融合", "微调+融合"]

    x = np.arange(len(groups))
    w = 0.30
    fig, ax = plt.subplots(figsize=(11.4, 6.4))
    fig.patch.set_facecolor(th["bg"])
    setup(ax, th, "nDCG@10（test 2000，BGE K25）", (0.62, 0.97),
          "交叉编码器微调：三组架构上稳定 +3.5 ~ +5.6 pt",
          "微调数据 = dev 1800 查询 / 6893 对 ｜ 融合 = 簇内 z-norm 后 z(GBDT)+w·z(BGE)")
    vbars(ax, x - w / 2 - 0.01, zs, w, [th["palette"][5]] * 3, th, size=10)
    vbars(ax, x + w / 2 + 0.01, ft, w, [th["palette"][0]] * 3, th, size=10)
    ax.bar([], [])
    for i, v in enumerate(fus):
        if np.isnan(v):
            continue
        ax.plot([x[i]], [v], marker="D", ms=9, color=th["line"], zorder=7,
                mec=th["ax_bg"], mew=1.2, label="+GBDT×BGE 融合" if i == 1 else None)
        ax.annotate(f"{notes[i]} {v:.4f}", (x[i] + 0.03, v + 0.014), fontsize=9.4,
                    color=th["line"], ha="center")
    for i in range(3):
        ax.annotate(f"+{ft[i]-zs[i]:.3f}", (x[i], max(zs[i], ft[i]) + 0.045), ha="center",
                    fontsize=10.6, color=th["accent"], fontweight="semibold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, color=th["fg"], fontsize=10.4)
    ax.set_xlim(-0.55, 2.55)
    h1 = Rectangle((0, 0), 1, 1, fc=th["palette"][5], ec=th["edge"], lw=th["edge_lw"])
    h2 = Rectangle((0, 0), 1, 1, fc=th["palette"][0], ec=th["edge"], lw=th["edge_lw"])
    leg = ax.legend([h1, h2], ["零样本 BGE", "微调 BGE"], loc="lower right", frameon=False,
                    fontsize=10.2, labelcolor=th["fg"])
    ax.add_artist(leg)
    fig.savefig(outdir / "2_微调对照.png", dpi=300, bbox_inches="tight", facecolor=th["bg"])
    plt.close(fig)


# ---------------------------------------------------------------- 图 3
def chart3(th, outdir):
    d = j("diagnosis_out/pool_ablation/feature_ablation_29_nw.json")
    if not d:
        return
    full = d["full"]["metrics"]["ndcg@10"]
    order = [
        ("only_minilm2+graph3", "只留 MiniLM 两维 + 图三维"),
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
        ("minus_rank4", "去四维 rank_inv"),
    ]
    rows = [(name, d[k]["n"], d[k]["metrics"]["ndcg@10"], d[k]["diff_vs_full"])
            for k, name in order if k in d]
    rows.sort(key=lambda r: r[2])
    ys = np.arange(len(rows))
    vals = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(11.8, 7.4))
    fig.patch.set_facecolor(th["bg"])
    ax.set_facecolor(th["ax_bg"])
    colors = [th["palette"][5] if r[3]["lo"] <= 0 <= r[3]["hi"] else
              (th["palette"][0] if r[3]["diff"] > 0 else th["accent"]) for r in rows]
    texts = []
    for r in rows:
        star = "" if r[3]["lo"] <= 0 <= r[3]["hi"] else " *"
        texts.append(f"{r[2]:.4f}  ({r[3]['diff']:+.4f}{star})")
    hbars(ax, ys, vals, 0.58, colors, th, texts)
    ax.axvline(full, color=th["line"], ls="--", lw=1.5, zorder=4)
    ax.text(full - 0.002, len(rows) - 0.35, f"full 29 维 {full:.4f}", color=th["line"],
            fontsize=10, ha="right", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]}（{r[1]} 维）" for r in rows], fontsize=10.2, color=th["fg"])
    ax.set_xlim(min(vals) - 0.06, full + 0.10)
    ax.set_ylim(-0.7, len(rows) - 0.25)
    ax.set_xlabel("GBDT 全池 nDCG@10（test 2000，新池权重 0.10/0.30/1.50 + MiniLM 2.00）",
                  fontsize=11.4, color=th["fg"])
    ax.set_title("29 维特征族消融（新权重复核）：MiniLM 与标签族主导，PPR 已无净增益",
                 fontsize=th["title_size"], color=th["fg"], pad=28, fontweight="semibold")
    ax.text(0.5, 1.012, "* = 配对 bootstrap 95% CI 不含 0；灰色柱为 CI 跨 0（不显著）",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.4, color=th["note_color"])
    ax.grid(axis="x", color=th["grid"], lw=th["grid_lw"], ls=th["grid_ls"])
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(th["grid"])
    ax.tick_params(colors=th["fg"])
    fig.savefig(outdir / "3_特征消融_新权重.png", dpi=300, bbox_inches="tight", facecolor=th["bg"])
    plt.close(fig)


# ---------------------------------------------------------------- 图 4
def chart4(th, outdir):
    cfgs = [
        ("三路旧\n0.5/0.3/1.0", 0.8560, 0.4495, 0.3177),
        ("+M0.3\n旧主配置", 0.9620, 0.5260, 0.3990),
        ("+M1.0", 0.9660, 0.6235, 0.4864),
        ("+M1.5", 0.9690, 0.6435, 0.5025),
        ("b0.25 c1.5 M1.5", 0.9690, 0.6655, 0.5192),
        ("b0.10 c1.5 M1.5", 0.9720, 0.6760, 0.5270),
        ("b0.10 c1.5 M2.0\n最终", 0.9710, 0.6705, 0.5311),
        ("b0.00 c1.5 M2.5", 0.9715, 0.6555, 0.5261),
    ]
    x = np.arange(len(cfgs))
    w = 0.235
    fig, ax = plt.subplots(figsize=(13.4, 6.6))
    fig.patch.set_facecolor(th["bg"])
    setup(ax, th, "指标值（test 2000，池 1500，RRF k=60）", (0.28, 1.03),
          "池融合权重：召回很快饱和，精度才是权重的调节目标",
          "dense 固定 0.30 ｜ b=bm25 权重、c=concept 权重、M=MiniLM 并池权重（depth 1500）")
    series = [("池召回", 1, th["palette"][0]), ("池 R@10", 2, th["palette"][3]),
              ("池 nDCG@10", 3, th["palette"][2])]
    for name, idx, color in series:
        vals = [c[idx] for c in cfgs]
        vbars(ax, x + (idx - 2) * w, vals, w, [color] * len(cfgs), th, size=8.7, dy=0.006)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs], fontsize=9.6, color=th["fg"])
    ax.set_xlim(-0.55, len(cfgs) - 0.45)
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec=th["edge"], lw=th["edge_lw"]) for _, _, c in series]
    ax.legend(handles, [s[0] for s in series], loc="lower right", frameon=False, fontsize=10,
              ncol=3, labelcolor=th["fg"])
    fig.savefig(outdir / "4_池融合权重.png", dpi=300, bbox_inches="tight", facecolor=th["bg"])
    plt.close(fig)


# ---------------------------------------------------------------- 图 5
def chart5(th, outdir):
    arms = [("baseline 零样本", "bge2000_base24", th["palette"][5]),
            ("baseline 微调", "bge2000_base24_ft", th["palette"][4]),
            ("old29 零样本", "bge2000", th["palette"][3]),
            ("old29 微调", "bge2000_old_ft", th["palette"][2]),
            ("nw29 零样本", "bge2000_nw_zs", th["palette"][1]),
            ("nw29 微调（最终）", "bge2000_nw_ft", th["palette"][0])]
    ks = ["10", "15", "20", "25"]
    fallback = {"bge2000_base24": [0.6283, 0.6465, 0.6584, 0.6713]}
    x = np.arange(len(ks))
    w = 0.135
    fig, ax = plt.subplots(figsize=(11.8, 6.6))
    fig.patch.set_facecolor(th["bg"])
    setup(ax, th, "nDCG@10（test 2000 查询）", (0.55, 0.96),
          "级联 K 档：CE 越强，最优点越向右移",
          "微调后 K20 → K25 仍 +0.77pt；零样本时代最优点是 K20（0.8452）")
    for i, (name, arm, color) in enumerate(arms):
        ks_vals = k_sweep(arm) if arm == "bge2000" else None
        vals = []
        for kk in ks:
            v = bge_k(arm, kk)
            if np.isnan(v):
                v = ks_vals[ks.index(kk)] if ks_vals else fallback[arm][ks.index(kk)]
            vals.append(v)
        vbars(ax, x + (i - 2.5) * w, vals, w, [color] * len(ks), th, size=7.2, dy=0.005)
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks], fontsize=11, color=th["fg"])
    ax.set_xlim(-0.55, 3.55)
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec=th["edge"], lw=th["edge_lw"]) for _, _, c in arms]
    ax.legend(handles, [a[0] for a in arms], loc="upper left", frameon=False, fontsize=9.2,
              ncol=3, labelcolor=th["fg"])
    fig.savefig(outdir / "5_K档扫描.png", dpi=300, bbox_inches="tight", facecolor=th["bg"])
    plt.close(fig)


if __name__ == "__main__":
    for name, th in THEMES.items():
        out = ROOT / "figs" / "ablation" / name
        out.mkdir(parents=True, exist_ok=True)
        chart1(th, out)
        chart2(th, out)
        chart3(th, out)
        chart4(th, out)
        chart5(th, out)
        print("done", name)
