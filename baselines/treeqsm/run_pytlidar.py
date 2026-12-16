"""Run PyTLidar (the Python port of TreeQSM) the way TreeQSM runs itself (parameter search, optimum choice).

    $PYTLIDAR_PY baselines/treeqsm/run_pytlidar.py [--trees MIR1_T07 ...] [--nrep 3] [--jobs 3]

Reads work/treeqsm/<tree>/points.txt (the same input MATLAB got) and writes to
work/pytlidar/<tree>/ the files a MATLAB TreeQSM run wrote (runner removed Dec 16, in git history), in the same format (MATLAB's 1-based
indices, 0 = none), so compare.py, twig_check.py and smooth.py read them unchanged:
  treeqsm_cylinders.csv, treeqsm_branches.csv, treeqsm_treedata.csv, treeqsm_runs.csv,
  treeqsm_inputs.txt, plus timing.txt (seconds per repeat).
Per tree: define_input gives 2 x 2 x 2 patch sizes, every combination runs NREP times, and the
optimum is chosen as in select_optimum('all_mean_dis'): the parameter set with the smallest mean
point-to-cylinder distance averaged over its repeats, then its best single model.
--points/--params-from/--out: one model with fixed parameters on another cloud (the controlled cuts of
evaluation/scorecard.py).
PyTLidar pins numba, so it may need its own environment; evaluation/scorecard.py runs it with $PYTLIDAR_PY
(default: the running Python).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "work" / "treeqsm"
OUT = ROOT / "work" / "pytlidar"
RUN_FIELDS = ["TotalVolume", "TrunkVolume", "BranchVolume", "TreeHeight", "TrunkLength", "BranchLength",
              "TotalLength", "NumberBranches", "MaxBranchOrder", "DBHqsm", "DBHcyl"]


def write_model(d, m):
    c = m["cylinder"]
    ext = np.asarray(c["extension"]).astype(int)
    pd.DataFrame({
        "sx": c["start"][:, 0], "sy": c["start"][:, 1], "sz": c["start"][:, 2],
        "ax": c["axis"][:, 0], "ay": c["axis"][:, 1], "az": c["axis"][:, 2],
        "length_m": c["length"], "radius_m": c["radius"], "unmod_radius_m": c["UnmodRadius"],
        "parent": np.asarray(c["parent"]).astype(int) + 1,          # -1 (base) -> 0
        "extension": np.where(ext > 0, ext + 1, 0),                 # 0 (tip) stays 0
        "added": np.asarray(c["added"]).astype(int),
        "branch": np.asarray(c["branch"]).astype(int) + 1,
        "order": c["BranchOrder"], "pos_in_branch": c["PositionInBranch"],
        "mad": c["mad"], "surf_cov": c["SurfCov"],
    }).to_csv(d / "treeqsm_cylinders.csv", index=False)
    b = m["branch"]
    pd.DataFrame({
        "order": b["order"], "parent": np.asarray(b["parent"]).astype(int) + 1,
        "diameter_m": b["diameter"], "volume_l": b["volume"], "length_m": b["length"],
        "angle_deg": b["angle"], "height_m": b["height"], "azimuth_deg": b["azimuth"], "zenith_deg": b["zenith"],
    }).to_csv(d / "treeqsm_branches.csv", index=False)
    td = {k: float(v) for k, v in m["treedata"].items() if np.ndim(v) == 0 and np.isreal(v)}
    pd.DataFrame({"name": list(td), "value": list(td.values())}).to_csv(d / "treeqsm_treedata.csv", index=False)


def run_tree(t, nrep):
    from PyTLidar import build_inputs, run_qsm
    d = OUT / t
    d.mkdir(parents=True, exist_ok=True)
    P = np.loadtxt(SRC / t / "points.txt")
    inp = build_inputs(P, n_patchdiam=(2, 2, 2), names=[t], savemat=0, savetxt=0, plot=0, disp=0, savepdf=0)[0]
    models, rows, secs = [], [], []
    for r in range(1, nrep + 1):
        inp["model"] = r
        t0 = time.time()
        ms, _ = run_qsm(P, inp, results_dir=str(d))
        secs.append(time.time() - t0)
        for m in ms:
            models.append(m)
            rows.append({"PatchDiam1": m["PatchDiam1"], "PatchDiam2Min": m["PatchDiam2Min"],
                         "PatchDiam2Max": m["PatchDiam2Max"], "model": r,
                         **{k: float(m["treedata"][k]) for k in RUN_FIELDS},
                         "mean_dis": float(m["pmdistance"]["mean"])})
    runs = pd.DataFrame(rows)
    runs.to_csv(d / "treeqsm_runs.csv", index=False)
    keys = ["PatchDiam1", "PatchDiam2Min", "PatchDiam2Max"]
    best = runs.groupby(keys)["mean_dis"].mean().idxmin()
    sel = runs[(runs[keys] == best).all(axis=1)]
    opt = models[sel["mean_dis"].idxmin()]
    write_model(d, opt)
    i = [list(inp[k]).index(v) for k, v in zip(("PatchDiam1", "PatchDiam2Max"), (best[0], best[2]))]
    (d / "treeqsm_inputs.txt").write_text(
        f"PatchDiam1 {best[0]:.4f}\nPatchDiam2Min {best[1]:.4f}\nPatchDiam2Max {best[2]:.4f}\n"
        f"BallRad1 {inp['BallRad1'][i[0]]:.4f}\nBallRad2 {inp['BallRad2'][i[1]]:.4f}\n")
    (d / "timing.txt").write_text(f"points {len(P)}\nmodels {len(models)}\nseconds_per_repeat "
                                  + " ".join(f"{s:.0f}" for s in secs) + "\n")
    return t, len(P), len(models), sum(secs)


def run_fixed(points, params_file, out):
    """One model with a tree's chosen parameters (its treeqsm_inputs.txt) on another cloud, e.g. a
    controlled cut (evaluation/scorecard.py cuts). Writes treeqsm_cylinders.csv etc. to out."""
    from PyTLidar import build_inputs, run_qsm
    P = np.loadtxt(points)
    inp = build_inputs(P, n_patchdiam=(1, 1, 1), names=["cut"], savemat=0, savetxt=0, plot=0, disp=0, savepdf=0)[0]
    for line in Path(params_file).read_text().splitlines():
        k, v = line.split()
        inp[k] = np.array([float(v)]) if k.startswith("Patch") else [float(v)]
    inp["model"] = 1
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ms, _ = run_qsm(P, inp, results_dir=str(out))
    write_model(out, ms[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--points", help="with --params-from and --out: one model on this cloud (N x 3 text)")
    ap.add_argument("--params-from", help="a treeqsm_inputs.txt")
    ap.add_argument("--out")
    ap.add_argument("--nrep", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--redo", action="store_true", help="rerun trees that already have a model")
    args = ap.parse_args()
    if args.points:
        run_fixed(args.points, args.params_from, args.out)
        return
    trees = args.trees or sorted(p.parent.name for p in SRC.glob("*/points.txt"))
    if not args.redo:
        trees = [t for t in trees if not (OUT / t / "treeqsm_cylinders.csv").exists()]
    failed = []
    with ProcessPoolExecutor(args.jobs) as ex:                 # one failing tree must not stop the others
        futs = {ex.submit(run_tree, t, args.nrep): t for t in trees}
        for f in as_completed(futs):
            try:
                t, n, k, s = f.result()
                print(f"{t}: {n} points, {k} models, {s:.0f} s", flush=True)
            except Exception as e:
                failed.append(futs[f]); print(f"{futs[f]}: FAILED ({e})", flush=True)
    if failed:
        print("failed:", " ".join(failed))


if __name__ == "__main__":
    main()
