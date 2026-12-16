"""Compare our QSM (stage 6) with TreeQSM on the same clean clouds.

    python baselines/treeqsm/compare.py [--work work/treeqsm] [--fig-dir <dir>]

Needs work/treeqsm/<tree>/treeqsm_*.csv (MATLAB TreeQSM, Nov; same format as work/pytlidar/). For each tree it reports three columns:
  ours          stage-6 metrics (06_qsm_tree.json)
  tq_native     TreeQSM's own model and branch orders (its trunk runs to the top)
  tq_ourrule    TreeQSM's cylinders relabelled with OUR order rule (06_qsm.label), so the order
                counts differ only because of the geometry, not because of the convention
Writes compare.csv (long format), compare_summary.csv (one row per tree and metric, with the
relative difference) and, with --fig-dir, a side-by-side figure per tree coloured by order.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("qsm", ROOT / "pipeline" / "06_qsm.py")
qsm = importlib.util.module_from_spec(spec); spec.loader.exec_module(qsm)

TCSA_Z = qsm.TCSA_HEIGHT_M


def treeqsm_skeleton(cyl):
    """Node graph from TreeQSM cylinders, in the format 06_qsm.label expects.
    Each cylinder adds its end node; a cylinder that is not the extension of its parent (the first
    cylinder of a branch) also adds its start node, hung from the parent's end node."""
    n = len(cyl)
    s = cyl[["sx", "sy", "sz"]].to_numpy()
    e = s + cyl[["ax", "ay", "az"]].to_numpy() * cyl[["length_m"]].to_numpy()
    par = cyl["parent"].to_numpy().astype(int) - 1          # MATLAB 1-based, 0 = none
    ext = cyl["extension"].to_numpy().astype(int) - 1
    rad = cyl["radius_m"].to_numpy()
    nodes = [{"id": 0, "xyz": s[0].tolist(), "radius": float(rad[0]), "parent": -1}]
    end_node = np.full(n, -1)
    cyl_of_node = [0]
    for i in range(n):                                       # TreeQSM lists parents before children
        p = par[i]
        if p < 0:
            start = 0 if i == 0 else None
            if start is None:   # a second root: attach to the base node
                start = 0
        elif ext[p] == i:
            start = end_node[p]
        else:
            start = len(nodes)
            nodes.append({"id": int(start), "xyz": s[i].tolist(), "radius": float(rad[i]), "parent": int(end_node[p])})
            cyl_of_node.append(i)
        end_node[i] = len(nodes)
        nodes.append({"id": int(end_node[i]), "xyz": e[i].tolist(), "radius": float(rad[i]), "parent": int(start)})
        cyl_of_node.append(i)
    return {"nodes": nodes}, end_node


def trunk_diameter_at(cyl, order_col, z=TCSA_Z):
    """Trunk diameter around height z: mean of the trunk cylinders in z +/- 0.1 m, each weighted by
    its overlap with that band. A single height is fragile in TreeQSM: it can fall in a gap between
    trunk cylinders, or on a short, tilted base cylinder fitted to a partly seen trunk."""
    t = cyl[cyl[order_col] == 0]
    z0 = t["sz"].to_numpy(); z1 = z0 + t["az"].to_numpy() * t["length_m"].to_numpy()
    lo, hi = np.minimum(z0, z1), np.maximum(z0, z1)
    w = np.clip(np.minimum(hi, z + 0.1) - np.maximum(lo, z - 0.1), 0, None)
    return float(200 * np.sum(w * t["radius_m"].to_numpy()) / w.sum()) if w.sum() > 0 else np.nan


def per_order(length, order, prefix):
    out = {}
    for o in range(4):
        out[f"{prefix}length_order{o}_m"] = float(length[order == o].sum())
    out[f"{prefix}length_order4plus_m"] = float(length[order >= 4].sum())
    return out


def treeqsm_metrics(d):
    cyl = pd.read_csv(d / "treeqsm_cylinders.csv")
    br = pd.read_csv(d / "treeqsm_branches.csv")
    td = dict(pd.read_csv(d / "treeqsm_treedata.csv").itertuples(index=False))
    L = cyl["length_m"].to_numpy(); R = cyl["radius_m"].to_numpy()
    e_z = cyl["sz"] + cyl["az"] * cyl["length_m"]
    nat = {"height_m": float(max(cyl["sz"].max(), e_z.max())),
           "trunk_diameter_cm": trunk_diameter_at(cyl, "order"),
           "total_branch_length_m": float(L.sum()),
           "volume_total_l": float(1000 * np.sum(np.pi * R ** 2 * L)),
           "n_branches_order1": int((br["order"] == 1).sum()),
           "max_order": int(br["order"].max()),
           **per_order(L, cyl["order"].to_numpy(), "")}

    sk, end_node = treeqsm_skeleton(cyl)
    order, qbranch, starts, info = qsm.label(sk)
    cyl["our_order"] = order[end_node]
    _, by_order = qsm.summarise(sk, order, qbranch, starts, info)
    our = {**nat,
           "trunk_diameter_cm": trunk_diameter_at(cyl, "our_order"),
           "n_branches_order1": int(by_order.get(1, {}).get("branches", 0)),
           "n_scaffolds": len(info["scaffolds"]),
           "crotch_height_m": info["crotch_height_m"],
           "max_order": int(order.max()),
           **per_order(L, cyl["our_order"].to_numpy(), "")}
    runs = pd.read_csv(d / "treeqsm_runs.csv")
    spread = {f"runs_cv_{k}": float(runs[k].std() / runs[k].mean()) for k in ("TotalVolume", "TotalLength")
              if k in runs and runs[k].mean() > 0}
    return nat, our, cyl, {**spread, "n_runs": len(runs), "treeqsm_DBHqsm_cm": 100 * td.get("DBHqsm", np.nan)}


def our_metrics(t):
    plot = t.split("_")[0]
    m = json.loads((ROOT / "work" / plot / "trees" / t / "06_qsm_tree.json").read_text())["metrics"]
    keys = ["height_m", "total_branch_length_m", "volume_total_l", "n_branches_order1", "n_scaffolds",
            "crotch_height_m", "max_order", "length_order0_m", "length_order1_m", "length_order2_m",
            "length_order3_m", "length_order4plus_m"]
    out = {k: m[k] for k in keys}
    out["trunk_diameter_cm"] = m["trunk_diameter_skeleton_cm"]      # same kind (circle) as TreeQSM's
    out["trunk_diameter_outline_cm"] = m["trunk_diameter_equiv_cm"]
    return out


def side_view(ax, segs, title, azim_deg=-60):
    import matplotlib.pyplot as plt  # noqa: F401
    a = np.radians(azim_deg)
    for p0, p1, r, o in segs:
        u0 = p0[0] * np.cos(a) + p0[1] * np.sin(a); u1 = p1[0] * np.cos(a) + p1[1] * np.sin(a)
        ax.plot([u0, u1], [p0[2], p1[2]], color=qsm.ORDER_COLOURS[min(o, 6)],
                lw=max(0.4, 120 * r), solid_capstyle="round")
    ax.set_title(title, fontsize=11, loc="left"); ax.set_aspect("equal"); ax.axis("off")


def figure(t, cyl_tq, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plot = t.split("_")[0]
    ours = pd.read_csv(ROOT / "work" / plot / "trees" / t / "06_qsm_cylinders.csv")
    s_o = [((r.x0, r.y0, r.z0), (r.x1, r.y1, r.z1), 0.5 * (r.radius_start_m + r.radius_end_m), int(r.order))
           for r in ours.itertuples()]
    s = cyl_tq[["sx", "sy", "sz"]].to_numpy(); e = s + cyl_tq[["ax", "ay", "az"]].to_numpy() * cyl_tq[["length_m"]].to_numpy()
    s_t = [(a, b, r, int(o)) for a, b, r, o in zip(s, e, cyl_tq["radius_m"], cyl_tq["our_order"])]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    side_view(axs[0], s_o, f"(a) ours: {t}"); side_view(axs[1], s_t, "(b) TreeQSM, same order rule")
    hs = [Line2D([], [], color=c, lw=3) for c in qsm.ORDER_COLOURS[:5]]
    fig.legend(hs, ["trunk", "order 1", "order 2", "order 3", "order 4+"], loc="lower center", ncol=5,
               frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work" / "treeqsm")
    ap.add_argument("--fig-dir", type=Path)
    args = ap.parse_args()
    rows, extra = [], []
    for d in sorted(p.parent for p in args.work.glob("*/treeqsm_cylinders.csv")):
        t = d.name
        nat, our_rule, cyl, ex = treeqsm_metrics(d)
        ours = our_metrics(t)
        for src, m in (("ours", ours), ("tq_native", nat), ("tq_ourrule", our_rule)):
            rows += [{"tree": t, "source": src, "metric": k, "value": v} for k, v in m.items()]
        extra.append({"tree": t, **ex})
        if args.fig_dir:
            args.fig_dir.mkdir(parents=True, exist_ok=True)
            figure(t, cyl, args.fig_dir / f"treeqsm_vs_ours_{t.lower()}.png")
    long = pd.DataFrame(rows)
    long.to_csv(args.work / "compare.csv", index=False)
    wide = long.pivot_table(index=["tree", "metric"], columns="source", values="value").reset_index()
    wide["rel_diff_ourrule"] = (wide["tq_ourrule"] - wide["ours"]) / wide["ours"].abs()
    wide.to_csv(args.work / "compare_summary.csv", index=False)
    pd.DataFrame(extra).to_csv(args.work / "treeqsm_runs_summary.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(wide.round(3).to_string(index=False))
        print(pd.DataFrame(extra).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
