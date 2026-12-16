"""Scorecard: our own evaluation of tree models, by what a plausible, usable tree needs (docs/notes/scorecard.md).

    python evaluation/scorecard.py cuts   [--trees ...] [--jobs 6]   # 1 structure: controlled cuts, whole methods (~30 min)
    python evaluation/scorecard.py score  [--trees ...] [--all] [--jobs 8]   # 2-5 per tree and method (~5 min)
    python evaluation/scorecard.py report                            # tables -> work/metrics/scorecard/scorecard.md

Methods: ours (02_skeleton / 06_qsm_graph), PyTLidar (the baseline), hybrid (our trunk + PyTLidar branches),
on the trees PyTLidar was run on; ours alone on every tree with --all.

Why not point fit (PCC at 2 cm) as the headline: it scores how close the scan points lie to the model
surface, noise included. Cylinders fitted to every patch of points win it, and every step that makes a
tree plausible loses it: smoothing, a never-thickening taper, removing false links. On our trees the
radii that fit the points best triple the wood volume and break the volume ~ trunk cross-section
allometry (R² 0.61 -> 0.28; PyTLidar's own unmodified radii give 6.4 x its final volume). The scorecard
asks instead:

  1 STRUCTURE    Is each limb joined to the right parent? Controlled cuts (classical_limit.cut_cases):
                 a stretch of a well-scanned limb is cut out of the cloud, the whole method is rerun on
                 what is left, and the model is followed from each cut-off point down to where it
                 rejoins the intact tree: right (at the cut, within ROUTE_TOL_M along the wood), wrong
                 (another limb), lost (not modelled, or a loose piece). Truth is known; nothing is tuned
                 on it. PyTLidar runs with the parameters it chose for the intact tree.
  2 BIOLOGY      Does the wood follow tree allometry? Wood volume and length against the trunk cross-
                 section (TCSA, from the trunk outline: the same x for every method), fitted per method
                 on the usable trees (R², robust spread); pipe-model ratio at forks above the crotch zone
                 (parent cross-section / children's, 1 = da Vinci's rule).
  3 PLAUSIBILITY Hanging wood, U-turns, loose pieces, implausible bridges, invented wood (quality_metric).
  4 COVERAGE     Has the model wood where the scan has wood? Share of the scan within REACH_M of the
                 model surface (LINK_M: the distance at which the scan itself counts two points as
                 connected), joined well (connected to the base, not beyond a fault). Radius errors of a
                 few cm do not count; missing limbs do. Ours: the scan our raw skeleton covered and the
                 cleaned one does not is split by the cleaning rule that removed it.
  5 SURFACE FIT  PCC at 2 cm (quality_metric), kept for comparison with the literature.

Writes work/metrics/scorecard/cuts.csv, scores.csv, scorecard.md (+ cut models in cuts/<case>/).
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "evaluation"))
from pipeline_paths import MAIN_WORK, WORK, all_plots, plot_trees, stage_args, tree_dir  # noqa: E402
import quality_metric as qm  # noqa: E402
import classical_limit as cl  # noqa: E402

_spec = importlib.util.spec_from_file_location("clean", ROOT / "pipeline" / "02b_clean_skeleton.py")
cs = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cs)
sys.path.insert(0, str(ROOT / "metrics"))
from analyze import fit_power  # noqa: E402

OUT = WORK / "metrics" / "scorecard"   # a variant (ORCHARD_WORK) keeps its own
MAIN_OUT = MAIN_WORK / "metrics" / "scorecard"
PYT_PY = os.environ.get("PYTLIDAR_PY", sys.executable)   # a Python with PyTLidar (baselines/README.md)
METHODS = ["ours", "pytlidar", "hybrid"]
CUT_SITES = 3                 # cut sites per tree (classical_limit picks them, seeded per tree)
CUT_LENGTHS = (0.2, 0.5, 1.0)  # gap lengths: inside, at and past the classical limit (0.5 m)
REACH_M = qm.LINK_M           # coverage: within this of the model surface
NODE_SNAP_M = qm.LINK_M       # a model node sits on the scan point nearest to it within this (else: air)


def pyt_trees():
    return sorted(p.parent.name for p in (ROOT / "work" / "pytlidar").glob("*/treeqsm_cylinders.csv"))


# ---------------------------------------------------------------- 1 structure: controlled cuts

def axis_samples(M):
    """Points every 1 cm along each wood edge, with the edge's child node and radius."""
    xyz, par, er, wood = M["xyz"], M["par"], M["er"], M["wood"]
    ed = np.where(wood)[0]; S, O = [], []
    for e in ed:
        a, b = xyz[par[e]], xyz[e]; k = max(2, int(np.linalg.norm(b - a) / 0.01) + 1)
        S.append(a + np.linspace(0, 1, k)[:, None] * (b - a)); O.append(np.full(k, e))
    return np.vstack(S), np.concatenate(O)


def follow(M, Q, part, scored, held, err):
    """Each scored cut-off point -> nearest model wood within REACH_M of its surface -> down the model to the
    first node sitting on wood still joined to the base: right / wrong by the route error there; lost when
    the point is not modelled or its wood never comes back (a loose piece)."""
    xyz, par, er = M["xyz"], M["par"], M["er"]
    if not M["wood"].any():
        return {"right": 0.0, "wrong": 0.0, "unmodelled": 1.0, "loose": 0.0}
    d, v = cKDTree(Q).query(xyz)
    on = np.where(d > NODE_SNAP_M, 0, np.where(part[v], 1, np.where(held[v], 2, 0)))   # 0 air/other, 1 part, 2 held
    entry = np.full(len(par), -2)                       # memo: -1 never rejoins
    def walk(n):
        path = []
        while n >= 0 and entry[n] == -2 and on[n] != 2:
            path.append(n); n = par[n]
        e = -1 if n < 0 else (entry[n] if entry[n] != -2 else v[n])
        for p in path:
            entry[p] = e
        if n >= 0:
            entry[n] = e
        return e
    S, O = axis_samples(M)
    pts = Q[scored]
    ds, j = cKDTree(S).query(pts)
    out = np.empty(len(pts), object)
    for i in range(len(pts)):
        n = O[j[i]]
        if ds[i] > er[n] + REACH_M:
            out[i] = "unmodelled"; continue
        e = walk(n)
        out[i] = "loose" if e < 0 else ("right" if err[e] <= cl.ROUTE_TOL_M else "wrong")
    return {k: float((out == k).mean()) for k in ("right", "wrong", "unmodelled", "loose")}


def write_cloud(path, pts):
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(pts)
    o3d.io.write_point_cloud(str(path), pc)


def cut_key():
    """What a cut's own skeleton depends on: stage 2 / 2b code and the run's options. A cached cut skeleton built with
    another key is rebuilt (Dec 16: the main run reused 327 cut skeletons of the previous defaults)."""
    import hashlib
    h = hashlib.sha256()
    for f in ("02_skeleton.py", "02b_clean_skeleton.py", "pipeline_paths.py"):
        h.update((ROOT / "pipeline" / f).read_bytes())
    opts = WORK / "options.json"
    h.update(json.dumps([stage_args("02_skeleton"), stage_args("02b_clean_skeleton"),
                         json.loads(opts.read_text()).get("constants", {}) if WORK != MAIN_WORK and opts.exists() else {}]).encode())
    return h.hexdigest()[:16]


def cuts_tree(job):
    i, t = job
    w = tree_dir(t); rng = np.random.default_rng(i)
    vox = np.asarray(o3d.io.read_point_cloud(str(w / "01_voxel40mm.ply")).points)
    clean = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
    lab, b, _, _ = qm.fragments(vox)
    piece_idx = np.flatnonzero(lab == b)
    _, vi = cKDTree(vox).query(clean)
    rows = []
    for k in cl.cut_cases(t, rng):
        if k["site"] >= CUT_SITES:
            break
        if k["L"] not in CUT_LENGTHS:
            continue
        P, rest, band, part, scored, held, err = (k[x] for x in ("P", "rest", "band", "part", "scored", "held", "err"))
        keep = ~band
        Q = np.vstack([P[keep], rest])
        q = lambda m, fill: np.r_[m[keep], np.full(len(rest), fill)]
        qpart, qscored, qheld, qerr = q(part, False), q(scored, False), q(held, False), q(err, np.inf)
        band_vox = np.zeros(len(vox), bool); band_vox[piece_idx[band]] = True
        cut_clean = clean[~band_vox[vi]]
        case = f"{t}_s{k['site']}_L{k['L']}"
        d = OUT / "cuts" / case; d.mkdir(parents=True, exist_ok=True)
        row = {"tree": t, "site": k["site"], "L": k["L"], "part_points": int(part.sum()), "scored_points": int(scored.sum())}
        try:
            key = cut_key()
            if not (d / "02_skeleton.json").exists() or not (d / "cut_key.txt").exists() \
                    or (d / "cut_key.txt").read_text() != key:
                write_cloud(d / "01_voxel40mm.ply", Q); write_cloud(d / "01_clean.ply", cut_clean)
                py = sys.executable
                subprocess.run([py, str(ROOT / "pipeline" / "02_skeleton.py"), str(d), *stage_args("02_skeleton")],
                               check=True, capture_output=True)
                subprocess.run([py, str(ROOT / "pipeline" / "02b_clean_skeleton.py"), str(d), *stage_args("02b_clean_skeleton")],
                               check=True, capture_output=True)
                (d / "cut_key.txt").write_text(key)
            main_pyt = MAIN_OUT / "cuts" / case / "pyt"          # a variant reuses the main run's PyTLidar (same cut)
            if OUT != MAIN_OUT and not (d / "pyt").exists() and (main_pyt / "treeqsm_cylinders.csv").exists():
                (d / "pyt").symlink_to(main_pyt)
            if not (d / "pyt" / "treeqsm_cylinders.csv").exists():
                np.savetxt(d / "points.txt", cut_clean, fmt="%.4f")
                subprocess.run([str(PYT_PY), str(ROOT / "baselines" / "treeqsm" / "run_pytlidar.py"), "--points", str(d / "points.txt"),
                                "--params-from", str(ROOT / "work" / "pytlidar" / t / "treeqsm_inputs.txt"), "--out", str(d / "pyt")],
                               check=True, capture_output=True)
            models = {"ours": qm.graph_model(json.loads((d / "02_skeleton.json").read_text())["nodes"]),
                      "pytlidar": qm.cylinder_model(d / "pyt" / "treeqsm_cylinders.csv")}
            for m, M in models.items():
                for kk, vv in follow(M, Q, qpart, qscored, qheld, qerr).items():
                    row[f"{kk}_{m}"] = round(vv, 3)
        except subprocess.CalledProcessError as e:
            row["error"] = (e.stderr or b"").decode()[-300:]
        finally:                                          # keep the models, not the clouds
            for f in ("01_voxel40mm.ply", "01_clean.ply", "points.txt", "02_skeleton_raw.obj", "02_skeleton.obj"):
                (d / f).unlink(missing_ok=True)
        rows.append(row)
    return rows


def cmd_cuts(args):
    trees = args.trees or pyt_trees()
    order = {t: i for i, t in enumerate(pyt_trees())}
    jobs = [(order.get(t, 1000 + k), t) for k, t in enumerate(trees)]
    rows = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for rs in ex.map(cuts_tree, jobs):
            rows += rs
            if rs:
                print(rs[0]["tree"], len(rs), "cuts", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "cuts.csv"
    if args.trees and f.exists():
        df = pd.concat([pd.read_csv(f).query("tree not in @trees"), df])
    df.to_csv(f, index=False)
    print(summarise_cuts(df).to_string())


def summarise_cuts(df):
    out = []
    for m in ("ours", "pytlidar"):
        if f"right_{m}" not in df:
            continue
        for L, g in list(df.groupby("L")) + [("all", df)]:
            g = g.dropna(subset=[f"right_{m}"])
            out.append({"method": m, "L": L, "cuts": len(g), "right (>= 90% of part)": round(float((g[f"right_{m}"] >= cl.RIGHT_SHARE).mean()), 3),
                        **{f"{k} share": round(float(g[f"{k}_{m}"].mean()), 3) for k in ("right", "wrong", "unmodelled", "loose")},
                        "right among joined": round(float(g[f"right_{m}"].sum() / max((g[f"right_{m}"] + g[f"wrong_{m}"]).sum(), 1e-9)), 3)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 2-5 per tree and method

def removed_by_rule(w, kd):
    """02b's removals replayed on the raw skeleton: raw node -> the rule that removed it ('' = kept)."""
    nodes = json.loads((w / "02_skeleton_raw.json").read_text())["nodes"]
    xyz = np.array([n["xyz"] for n in nodes]); rad = np.array([n["radius"] for n in nodes]); par = np.array([n["parent"] for n in nodes])
    ids = np.arange(len(par)); why = np.full(len(par), "", object)
    steps = [("bridge", lambda x, r, p, a: cs.remove_bridges(x, r, p, a, kd)), ("parallel", cs.remove_parallel),
             ("basal", lambda x, r, p, a: cs.remove_basal(x, p, a)), ("stub", lambda x, r, p, a: cs.prune_stubs(x, p, a))]
    for name, f in steps:
        alive = np.ones(len(par), bool); f(xyz, rad, par, alive)
        why[ids[~alive]] = name; ids = ids[alive]
        xyz, rad, par = cs.compact(xyz, rad, par, alive)
    return qm.graph_model(nodes), why


def pipe_ratios(M, z_min):
    """Parent cross-section / sum of the children's at each fork above z_min (edge radii)."""
    par, er, wood = M["par"], M["er"], M["wood"]
    kids = [[] for _ in par]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    def down_radius(c):                       # a child joint (cylinder models) takes its first wood edge
        while not wood[c] and kids[c]:
            c = kids[c][0]
        return er[c]
    out = []
    for n in range(len(par)):
        if len(kids[n]) >= 2 and wood[n] and M["xyz"][n, 2] > z_min:
            r = [down_radius(k) for k in kids[n]]
            if all(x > 0 for x in r):
                out.append(er[n] ** 2 / sum(x ** 2 for x in r))
    return out


def score_tree(t):
    w = tree_dir(t)
    try:
        info = json.loads((w / "06_qsm_tree.json").read_text())["metrics"]
        graph = json.loads((w / "06_qsm_graph.json").read_text())
    except FileNotFoundError:
        return []
    cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points); kd = cKDTree(cloud)
    z_fork = graph.get("crotch_zone_top_m") or 0.0
    rows = []
    models = qm.load_models(t, METHODS)
    for m, M in models.items():
        ed = np.where(M["wood"])[0]
        L = np.linalg.norm(M["xyz"][ed] - M["xyz"][M["par"][ed]], axis=1)
        r = qm.analyse(M, cloud, kd); fate2 = r.pop("fate")
        qm.SURF_TOL = REACH_M
        far = qm.analyse(M, cloud, kd)["fate"]
        qm.SURF_TOL = 0.02
        pr = pipe_ratios(M, z_fork)
        row = {"tree": t, "plot": t.split("_")[0], "method": m, "verdict": info.get("verdict"), "tcsa_cm2": info.get("tcsa_cm2"),
               "volume_l": round(1e3 * float(np.sum(np.pi * M["er"][ed] ** 2 * L)), 1), "length_m": round(float(L.sum()), 1),
               # branch wood only: edges ending above the crotch zone (ours, for every method); the trunk shares its
               # thickness with TCSA, so total volume ~ TCSA is partly the trunk measured twice
               "branch_volume_l": round(1e3 * float(np.sum((np.pi * M["er"][ed] ** 2 * L)[M["xyz"][ed, 2] > z_fork])), 1),
               "pipe_ratio": round(float(np.median(pr)), 3) if pr else None, "forks": len(pr),
               "hanging_share": r["C1_hanging_share"], "uturns": r["C5_uturns"], "loose_pieces": r["B2_loose_pieces"],
               "loose_len_m": r["B2_loose_len_m"], "bridges_implausible": r["C_bridges_implausible"],
               "invented_share": r["invented_share"],
               "cov_well": round(float((far == 0).mean()), 4), "cov_any": round(float((far < 3).mean()), 4),
               "cov_bad": round(float((far == 1).mean()), 4), "cov_loose": round(float((far == 2).mean()), 4),
               "PCC": round(float((fate2 == 0).mean()), 4)}
        if m == "ours":
            raw, why = removed_by_rule(w, kd)
            S, O = axis_samples(raw)
            ds, j = cKDTree(S).query(cloud); n = O[j]
            raw_cov = ds <= raw["er"][n] + REACH_M
            lost = raw_cov & (far == 3)
            for k in ("bridge", "parallel", "basal", "stub"):
                row[f"lost_{k}"] = round(float((lost & (why[n] == k)).mean()), 4)
            row["lost_other"] = round(float((lost & (why[n] == "")).mean()), 4)
            row["never_modelled"] = round(float((~raw_cov & (far == 3)).mean()), 4)
        rows.append(row)
    return rows


def cmd_score(args):
    trees = args.trees or (sorted({t for p in all_plots() for t in plot_trees(p)}) if args.all else pyt_trees())
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = [r for rs in ex.map(score_tree, trees) for r in rs]
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "scores.csv"
    if f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[~old.set_index(["tree", "method"]).index.isin(df.set_index(["tree", "method"]).index)], df])
    df.sort_values(["tree", "method"]).to_csv(f, index=False)
    print(f"{df.tree.nunique()} trees, {len(df)} rows -> {f}")


# ---------------------------------------------------------------- report

def allometry(df, col):
    u = df[(df.verdict == "usable") & (df.tcsa_cm2 > 0) & (df[col] > 0)]
    if len(u) < 5:
        return None
    a, b, r2, sd = fit_power(u.tcsa_cm2, u[col])
    return {"n": len(u), "exponent": round(b, 2), "R2": round(r2, 2), "sd_log": round(sd, 2)}


def md_table(df):
    rows = [list(map(str, df.columns))] + [[str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|---" * len(rows[0]) + "|"] + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def cmd_report(args):
    sc = pd.read_csv(OUT / "scores.csv")
    cuts = pd.read_csv(OUT / "cuts.csv") if (OUT / "cuts.csv").exists() else None
    both = sorted(set(sc[sc.method == "pytlidar"].tree))
    lines = ["# Scorecard (evaluation/scorecard.py)", ""]
    groups = [(f"Trees with PyTLidar ({len(both)})", sc[sc.tree.isin(both)], METHODS),
              (f"All trees, ours ({sc[sc.method == 'ours'].tree.nunique()})", sc, ["ours"])]
    for title, d, methods in groups:
        lines += [f"## {title}", "", "| | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
        def add(label, f):
            lines.append(f"| {label} | " + " | ".join(f(d[d.method == m]) for m in methods) + " |")
        if cuts is not None and title.startswith("Trees"):
            for L in CUT_LENGTHS:
                c = cuts[cuts.L == L]
                lines.append(f"| 1 cuts right, {L} m gap ({len(c)}) | " + " | ".join(
                    f"{100 * (c[f'right_{m}'] >= cl.RIGHT_SHARE).mean():.0f}%" if f"right_{m}" in c else "-" for m in methods) + " |")
            lines.append("| 1 cut-off points lost (not modelled / loose) | " + " | ".join(
                f"{100 * cuts[f'unmodelled_{m}'].mean():.0f}% / {100 * cuts[f'loose_{m}'].mean():.0f}%" if f"unmodelled_{m}" in cuts else "-"
                for m in methods) + " |")
        for col, lab in (("volume_l", "volume"), ("branch_volume_l", "branch volume (above the crotch)"), ("length_m", "wood length")):
            fits = {m: allometry(d[d.method == m], col) for m in methods}
            lines.append(f"| 2 {lab} ~ TCSA: R² (spread) | " + " | ".join(
                f"{f['R2']:.2f} ({f['sd_log']:.2f})" if f else "-" for f in fits.values()) + " |")
        add("2 median volume (l)", lambda x: f"{x.volume_l.median():.0f}")
        add("2 pipe ratio, median (1 = da Vinci)", lambda x: f"{x.pipe_ratio.median():.2f}")
        add("3 hanging share / trees > 5%", lambda x: f"{x.hanging_share.mean():.3f} / {(x.hanging_share > 0.05).sum()}")
        add("3 U-turns per tree", lambda x: f"{x.uturns.mean():.1f}")
        add("3 loose pieces per tree", lambda x: f"{x.loose_pieces.mean():.1f}")
        add("3 implausible bridges per tree", lambda x: f"{x.bridges_implausible.mean():.1f}")
        add("3 invented wood share", lambda x: f"{x.invented_share.mean():.2f}")
        add(f"4 coverage within {REACH_M} m, joined well", lambda x: f"{100 * x.cov_well.mean():.1f}%")
        add("4 ... joined badly / loose", lambda x: f"{100 * x.cov_bad.mean():.1f}% / {100 * x.cov_loose.mean():.1f}%")
        add("5 PCC (2 cm surface fit)", lambda x: f"{100 * x.PCC.mean():.1f}%")
        o = d[d.method == "ours"]
        if "lost_bridge" in o:
            lines += ["", "Ours, scan not covered, by cause (share of the scan): " + ", ".join(
                f"{k.replace('lost_', 'removed: ')} {100 * o[k].mean():.1f}%" for k in
                ("lost_bridge", "lost_parallel", "lost_basal", "lost_stub", "lost_other")) +
                f", never in the raw skeleton {100 * o.never_modelled.mean():.1f}%"]
        lines.append("")
    if cuts is not None:
        lines += ["## Cuts", "", md_table(summarise_cuts(cuts)), ""]
    (OUT / "scorecard.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cuts", "score", "report"])
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--all", action="store_true", help="score: every tree (ours; PyTLidar/hybrid where they exist)")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    {"cuts": cmd_cuts, "score": cmd_score, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
