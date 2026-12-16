"""Hybrid QSM: our trunk and crotch, PyTLidar (TreeQSM) branches grafted on above the crotch.

    python baselines/hybrid/hybrid.py [--trees MIR1_T07 ...] [--no-render] [--summary-only]

Per tree:
  1. Ours (02_skeleton.json + the stage-6 rule) is kept up to the top of the crotch zone: the nodes
     reachable from the base without leaving the zone, plus one node where each limb crosses the
     zone top (the "exit").
  2. PyTLidar's optimum model is smoothed into continuous branches (smooth.py) and turned into a
     node graph; loose branches (no parent within reach) are dropped. Its own trunk and crotch
     (everything reachable from its base below the zone top) are discarded. What is left is a set
     of subtrees, each starting where PyTLidar's wood crosses the zone top.
  3. Graft: each subtree is hung from the nearest exit of ours if its crossing point is within
     max(EXIT_TOL_M, 2 exit diameters); otherwise from the nearest kept node of ours within
     max(ATTACH_TOL_M, 3 x its radius); otherwise it is dropped (no invented bridges). Radii in a
     grafted subtree are capped by the radius at the graft.
  4. An exit of ours that received no subtree keeps OUR limb if PyTLidar does not already cover it
     (less than COVERED_SHARE of its length within COVERED_M of grafted wood); if it is covered
     (PyTLidar reaches that wood from another limb) the stub is pruned.
  5. Stage 6 (order rule, metrics) runs unchanged on the hybrid graph.
Writes work/hybrid/<tree>/: hybrid_skeleton.json (02_skeleton format, plus `source` per node),
06_qsm_graph.json, 06_qsm_tree.json, 06_qsm_cylinders.csv, mesh_hybrid.{obj,ply}; the table
work/hybrid/hybrid_summary.csv (ours | pytlidar smoothed | hybrid) and figures in work/figs/hybrid/.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "treeqsm"))   # compare, export_meshes, smooth, twig_check
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pipeline_paths import tree_dir  # noqa: E402  (given trees live in work/given/)
import compare  # noqa: E402
import export_meshes as em  # noqa: E402
import smooth  # noqa: E402
import twig_check as tc  # noqa: E402

ROOT = compare.ROOT
qsm = compare.qsm
PTL = ROOT / "work" / "pytlidar"
OUT = ROOT / "work" / "hybrid"
FIGS = ROOT / "work" / "figs" / "hybrid"
_spec = importlib.util.spec_from_file_location("branches", Path(__file__).parent / "hybrid_graft.py")
c2 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(c2)   # the graft itself (stage 2c)


def measures(seg, cloud, kd):
    a, b, r = seg
    L = np.linalg.norm(b - a, axis=1); s = tc.support(seg, kd); thin = r < tc.THIN_R
    return {"length_m": round(float(L.sum()), 1), "volume_l": round(float(1000 * np.sum(np.pi * r ** 2 * L)), 1),
            "thin_len_m": round(float(L[thin].sum()), 1),
            "unsupported_len_m": round(float(L[s < 0.5].sum()), 1),
            "support": round(float(np.average(s, weights=L)), 2),
            "cloud_explained": round(tc.explained(seg, cloud), 2)}


def summary_rows(t, hy, m, cloud):
    """hybrid_summary.csv rows of one tree: ours | PyTLidar smoothed | hybrid."""
    kd = cKDTree(cloud); rows = []
    ours = json.loads((tree_dir(t) / "06_qsm_tree.json").read_text())["metrics"]
    tq = smooth.treeqsm_branches(PTL / t, 1, 0.10)
    _, tq_rule, _, _ = compare.treeqsm_metrics(PTL / t)
    o_seg, _ = tc.segments(t)
    for name, seg, mm in (("ours", o_seg, ours), ("pytlidar_smooth", smooth.as_segments(tq), tq_rule),
                          ("hybrid", graph_segments(hy["nodes"]), m)):
        rows.append({"tree": t, "model": name, **measures(seg, cloud, kd),
                     **{k: mm.get(k) for k in ("crotch_height_m", "n_scaffolds", "n_branches_order1", "max_order",
                                               "length_order0_m", "length_order1_m", "length_order2_m",
                                               "length_order3_m", "length_order4plus_m")}})
    return rows


def graft_row(t, stats):
    return {"tree": t, **{k: v for k, v in stats.items() if k != "length_by_source_m"},
            **{f"len_{k}_m": v for k, v in stats["length_by_source_m"].items()}}


def graph_segments(nodes):
    xyz = np.array([n["xyz"] for n in nodes]); rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes]); c = np.where(par >= 0)[0]
    return xyz[par[c]], xyz[c], 0.5 * (rad[par[c]] + rad[c])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-geodesic", action="store_true", help="old behaviour: drop pieces instead of connecting them")
    ap.add_argument("--summary-only", action="store_true",
                    help="rebuild the two tables from the hybrids already in work/hybrid (no graft)")
    args = ap.parse_args()
    trees = args.trees or sorted(p.parent.name for p in PTL.glob("*/treeqsm_cylinders.csv"))
    rows, gstats = [], []
    if args.summary_only:
        for t in trees:
            d = OUT / t
            if not (d / "hybrid_skeleton.json").exists():
                print(t, "no hybrid, skipped"); continue
            cloud = np.asarray(o3d.io.read_point_cloud(str(tree_dir(t) / "01_clean.ply")).points)
            qt = json.loads((d / "06_qsm_tree.json").read_text())
            rows += summary_rows(t, json.loads((d / "hybrid_skeleton.json").read_text()), qt["metrics"], cloud)
            gstats.append(graft_row(t, qt["graft"])); print(t, "summarised", flush=True)
        trees = []
    for t in trees:
        w = tree_dir(t)
        sk = json.loads((w / "02_skeleton.json").read_text())
        cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
        hy, stats, info0 = c2.graft(sk, PTL / t, cloud, geodesic=not args.no_geodesic)
        d = OUT / t; d.mkdir(parents=True, exist_ok=True)
        (d / "hybrid_skeleton.json").write_text(json.dumps(hy))

        # stage 6 on the hybrid graph, unchanged
        order, qbranch, starts, info = qsm.label(hy)
        branches, by_order = qsm.summarise(hy, order, qbranch, starts, info)
        graph = {"source": hy["source"], **info, "n_scaffolds": len(info["scaffolds"]), "by_order": by_order,
                 "nodes": [{**n, "order": int(order[n["id"]]), "qsm_branch": int(qbranch[n["id"]])} for n in hy["nodes"]],
                 "branches": branches}
        (d / "06_qsm_graph.json").write_text(json.dumps(graph))
        meta = json.loads((w / "metadata.json").read_text()) if (w / "metadata.json").exists() else {}
        val = json.loads((w / "validation.json").read_text()) if (w / "validation.json").exists() else None
        m, cyl = qsm.tree_metrics(hy, order, starts, info, cloud, meta, val)
        (d / "06_qsm_tree.json").write_text(json.dumps({"tree": t, "metrics": m, "graft": stats}, indent=1))
        np.savetxt(d / "06_qsm_cylinders.csv", cyl, delimiter=",", header=",".join(qsm.CYL_COLUMNS), comments="",
                   fmt=["%d", "%d"] + ["%.4f"] * 6 + ["%.4f", "%.4f", "%.4f", "%.6f", "%d"])
        em.write(d / "mesh_hybrid", *smooth.tube_mesh(smooth.our_branches(t, graph)))

        rows += summary_rows(t, hy, m, cloud); gstats.append(graft_row(t, stats))
        if not args.no_render:
            FIGS.mkdir(parents=True, exist_ok=True)
            subprocess.run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "figures" / "render_glb.py"), "--",
                            str(FIGS / f"hybrid3d_{t.lower()}.png"), str(ROOT / "work" / "treeqsm" / t / "mesh_ours_tube.ply"),
                            str(PTL / t / "mesh_pytlidar_smooth.ply"), str(d / "mesh_hybrid.ply"), "--size", "2400"],
                           check=True, capture_output=True)
        print(t, "done", flush=True)
    df, gs = pd.DataFrame(rows), pd.DataFrame(gstats)
    if args.trees:                                   # a subset: replace its rows, keep the other trees
        for name, new in (("hybrid_summary.csv", df), ("graft_stats.csv", gs)):
            if (OUT / name).exists():
                old = pd.read_csv(OUT / name); old = old[~old["tree"].isin(args.trees)]
                new = pd.concat([old, new], ignore_index=True).sort_values("tree", kind="stable")
            new.to_csv(OUT / name, index=False)
    else:
        df.to_csv(OUT / "hybrid_summary.csv", index=False); gs.to_csv(OUT / "graft_stats.csv", index=False)
    with pd.option_context("display.width", 250):
        print(gs.to_string(index=False)); print(df.to_string(index=False))


if __name__ == "__main__":
    main()
