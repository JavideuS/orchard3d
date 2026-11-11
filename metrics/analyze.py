"""Analyse and show the per-tree metrics (after metrics/collect.py).

    python metrics/analyze.py

Reads work/metrics/qsm_all.csv. Writes to work/metrics/:
    summary.md               the tables below, readable
    summary_by_plot.csv      median and IQR of the main metrics per plot (usable trees)
    twins.csv                hand-cut tree vs its extracted twin, per metric (repeatability)
    allometry.csv            power-law fits against trunk cross-section, plus outliers
    fig_distributions.png    main metrics by plot (usable trees)
    fig_allometry.png        branch length and wood volume against trunk cross-section
    fig_orders.png           share of branch length and volume per order
    fig_map_<PLOT>.png       the plot from above: crowns to scale, coloured by verdict
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from pipeline_paths import WORK  # noqa: E402

OUT = WORK / "metrics"
# categorical slots, fixed order (validated: CVD and normal-vision separation pass; light hues
# are below 3:1 contrast, so every chart also has a legend and a marker shape per category)
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
PLOTS = ["MIR1", "MIR2", "MIR3", "given"]
VERDICTS = ["usable", "borderline", "young", "reject"]
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e0"

MAIN = [  # column, label, unit
    ("height_m", "Height", "m"),
    ("tcsa_cm2", "Trunk cross-section at 0.3 m", "cm²"),
    ("trunk_diameter_equiv_cm", "Trunk diameter (equiv. circle)", "cm"),
    ("crotch_height_m", "Crotch height", "m"),
    ("crown_diameter_max_m", "Crown diameter (max)", "m"),
    ("crown_projected_area_m2", "Crown projected area", "m²"),
    ("crown_hull_volume_m3", "Crown hull volume", "m³"),
    ("n_scaffolds", "Scaffolds", ""),
    ("scaffold_angle_mean_deg", "Scaffold angle from vertical", "°"),
    ("total_branch_length_m", "Total branch length (lower bound)", "m"),
    ("volume_total_l", "Wood volume", "l"),
    ("max_order", "Highest branch order", ""),
]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def med_iqr(s):
    s = s.dropna()
    if s.empty:
        return ""
    q1, q2, q3 = np.percentile(s, [25, 50, 75])
    fmt = "{:.0f}" if abs(q2) >= 100 else "{:.1f}" if abs(q2) >= 10 else "{:.2f}"
    return f"{fmt.format(q2)} [{fmt.format(q1)}–{fmt.format(q3)}]"


def summary_by_plot(df):
    use = df[df.verdict == "usable"]
    rows = []
    for col, lab, unit in MAIN:
        r = {"metric": f"{lab} ({unit})" if unit else lab}
        for p in PLOTS:
            r[p] = med_iqr(use[use["plot"] == p][col])
        r["all usable"] = med_iqr(use[use["plot"] != "given"][col])
        rows.append(r)
    t = pd.DataFrame(rows)
    counts = {p: int((use["plot"] == p).sum()) for p in PLOTS}
    counts["all usable"] = int((use["plot"] != "given").sum())
    t.columns = ["metric"] + [f"{c} (n={counts[c]})" for c in t.columns[1:]]
    return t


def twins(df):
    d = df.set_index("tree")
    rows = []
    for col, lab, unit in MAIN:
        diffs = []
        r = {"metric": f"{lab} ({unit})" if unit else lab}
        for t, tw in d[d.twin != ""]["twin"].dropna().items():
            if not isinstance(tw, str) or tw not in d.index:
                continue
            a, b = d.at[t, col], d.at[tw, col]
            r[f"{t}/{tw.split('_')[-1]}"] = f"{a:g} / {b:g}"
            if pd.notna(a) and pd.notna(b) and a != 0:
                diffs.append(100 * (b - a) / a)
        r["median |diff| %"] = round(float(np.median(np.abs(diffs))), 1) if diffs else None
        rows.append(r)
    return pd.DataFrame(rows)


def fit_power(x, y):
    """Robust power law: Theil-Sen line in log space (a few broken trunk measurements must
    not drag it). Returns a, b, R² (on all points) and a robust residual sd (1.4826 x MAD)."""
    from scipy.stats import theilslopes
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    b, a, _, _ = theilslopes(ly, lx)
    res = ly - (a + b * lx)
    r2 = 1 - res.var() / ly.var()
    return a, b, r2, 1.4826 * np.median(np.abs(res - np.median(res)))


def allometry(df):
    use = df[(df["plot"] != "given") & df.verdict.isin(["usable", "borderline", "young"])
             & (df.tcsa_cm2 > 0)].copy()
    fits, flags = [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (col, lab) in zip(axes, [("total_branch_length_m", "Total branch length (m)"),
                                     ("volume_total_l", "Wood volume (l)")]):
        good = use[use.verdict == "usable"]
        a, b, r2, sd = fit_power(good.tcsa_cm2, good[col])
        fits.append({"y": col, "x": "tcsa_cm2", "fit_on": "usable", "n": len(good),
                     "exponent": round(b, 2), "factor": round(float(np.exp(a)), 4), "r2": round(r2, 2),
                     "residual_sd_log": round(sd, 3)})
        res = np.log(use[col]) - (a + b * np.log(use.tcsa_cm2))
        for t, r, v in zip(use.tree, res, use.verdict):
            if v == "usable" and abs(r) > 2 * sd:   # young/borderline trees are expected to fall short
                flags.append({"tree": t, "verdict": v, "metric": col, "ratio_to_fit": round(float(np.exp(r)), 2)})
        for k, v in enumerate(["usable", "borderline", "young"]):
            s = use[use.verdict == v]
            ax.scatter(s.tcsa_cm2, s[col], s=22, marker=MARKERS[k], c=SLOTS[k], edgecolors="white",
                       linewidths=0.6, label=f"{v} ({len(s)})", zorder=3)
        xs = np.geomspace(use.tcsa_cm2.min(), use.tcsa_cm2.max(), 50)
        ax.plot(xs, np.exp(a) * xs ** b, color=INK, lw=1.2, zorder=4)
        ax.fill_between(xs, np.exp(a - 2 * sd) * xs ** b, np.exp(a + 2 * sd) * xs ** b, color=GRID, alpha=0.6,
                        lw=0, zorder=1)
        ax.text(0.03, 0.95, f"robust fit on usable trees: y ∝ TCSA$^{{{b:.2f}}}$, R² = {r2:.2f}\nband: ±2 robust sd",
                transform=ax.transAxes, va="top", fontsize=8, color=INK)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Trunk cross-section at 0.3 m (cm²)", fontsize=9, color=INK)
        ax.set_ylabel(lab, fontsize=9, color=INK)
        style(ax)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_allometry.png", dpi=180)
    plt.close(fig)
    return pd.DataFrame(fits), pd.DataFrame(flags)


def distributions(df):
    use = df[df.verdict == "usable"]
    cols = [MAIN[i] for i in (0, 1, 3, 4, 7, 8, 9, 10)]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, (col, lab, unit) in zip(axes.ravel(), cols):
        data = [use[use["plot"] == p][col].dropna() for p in PLOTS]
        for k, (p, d) in enumerate(zip(PLOTS, data)):
            jitter = (np.random.default_rng(k).random(len(d)) - 0.5) * 0.35
            ax.scatter(np.full(len(d), k) + jitter, d, s=12, c=SLOTS[k], marker=MARKERS[k],
                       edgecolors="white", linewidths=0.4, zorder=3)
            if len(d):
                ax.hlines(np.median(d), k - 0.3, k + 0.3, color=INK, lw=1.5, zorder=4)
        ax.set_xticks(range(len(PLOTS)), [f"{p}\n({len(d)})" for p, d in zip(PLOTS, data)], fontsize=8)
        ax.set_title(f"{lab}" + (f" ({unit})" if unit else ""), fontsize=9, color=INK)
        style(ax)
        ax.grid(False, axis="x")
    fig.suptitle("Usable trees per plot (dots = trees, bar = median)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_distributions.png", dpi=180)
    plt.close(fig)


def orders(df):
    use = df[(df.verdict == "usable") & (df["plot"] != "given")]
    labs = ["trunk", "order 1", "order 2", "order 3", "order 4+"]
    lcols = ["length_order0_m", "length_order1_m", "length_order2_m", "length_order3_m", "length_order4plus_m"]
    vcols = ["volume_trunk_l", "volume_order1_l", "volume_order2_l", "volume_order3_l", "volume_order4plus_l"]
    order_col = ["#5b3a1e", "#d1495b", "#2e86ab", "#3aa66b", "#edae49"]  # same as the order figures
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for row, (cols, name) in enumerate([(vcols, "wood volume"), (lcols, "branch length")]):
        share = use[cols].div(use[cols].sum(axis=1), axis=0).median()
        share = share / share.sum()
        left = 0
        for k, v in enumerate(share):
            ax.barh(row, v, left=left, color=order_col[k], edgecolor="white", linewidth=2, height=0.6,
                    label=labs[k] if row == 0 else None)
            if v > 0.06:
                ax.text(left + v / 2, row, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if k in (0, 1, 2) else INK)
            left += v
    ax.set_yticks([0, 1], ["wood volume", "branch length"], fontsize=9)
    ax.set_xlim(0, 1); ax.set_xticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.05))
    ax.set_title(f"Median share per branch order, usable trees (n={len(use)})", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_orders.png", dpi=180)
    plt.close(fig)


def maps(df):
    for p in ["MIR1", "MIR2", "MIR3"]:
        s = df[df["plot"] == p]
        if s.empty:
            continue
        x0, y0 = s.base_x.min(), s.base_y.min()
        fig, ax = plt.subplots(figsize=(8, 8))
        for k, v in enumerate(VERDICTS):
            t = s[s.verdict == v]
            for _, r in t.iterrows():
                ax.add_patch(Ellipse((r.base_x - x0, r.base_y - y0), r.crown_diameter_max_m,
                                     r.crown_diameter_perp_m, fc=SLOTS[k], ec="white", lw=0.8, alpha=0.85))
            ax.scatter([], [], s=60, c=SLOTS[k], marker="o", label=f"{v} ({len(t)})")
        ax.set_aspect("equal"); ax.autoscale()
        ax.set_xlabel("x (m, EPSG:25830, from the plot corner)", fontsize=9, color=INK)
        ax.set_ylabel("y (m, north)", fontsize=9, color=INK)
        ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_title(f"{p}: crowns to scale (ellipse = max and perpendicular crown diameter; "
                     "orientation not drawn)", fontsize=9, color=INK)
        style(ax)
        fig.tight_layout()
        fig.savefig(OUT / f"fig_map_{p}.png", dpi=150)
        plt.close(fig)


def md(t):
    """Markdown table without extra dependencies."""
    t = t.astype(object).where(t.notna(), "")
    lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    return "\n".join(lines)


def main():
    df = pd.read_csv(OUT / "qsm_all.csv", keep_default_na=True)
    df["twin"] = df["twin"].fillna("")
    s = summary_by_plot(df)
    tw = twins(df)
    fits, flags = allometry(df)
    distributions(df)
    orders(df)
    maps(df)
    s.to_csv(OUT / "summary_by_plot.csv", index=False)
    tw.to_csv(OUT / "twins.csv", index=False)
    pd.concat([fits, flags], keys=["fit", "outlier"]).to_csv(OUT / "allometry.csv")
    with open(OUT / "summary.md", "w") as f:
        f.write("# Tree metrics summary\n\nMedian [interquartile range], usable trees only.\n\n")
        f.write(md(s))
        f.write("\n\n## Twins: hand-cut tree / extracted twin\n\nSame tree cut two ways; tests repeatability "
                "of extraction, not accuracy.\n\n")
        f.write(md(tw))
        f.write("\n\n## Allometry against trunk cross-section\n\n")
        f.write(md(fits))
        f.write(f"\n\nUsable trees more than 2 robust sd from the fit ({len(flags)}):\n\n")
        f.write(md(flags) if len(flags) else "none")
        f.write("\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
