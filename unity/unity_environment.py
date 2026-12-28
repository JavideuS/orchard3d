"""Unity environment: a plot's orchard as a walkable scene (plain Unity + URP, no Meta XR needed).

Writes into <unity-project>/Assets/Environments/<PLOT>/:
    terrain.bytes        the plot's ground (Stage 0 DTM, 00_dtm.npz) cropped to the trees plus a
                         margin and averaged to CELL_M: float32 heights, row j (along UTM y) after
                         row j-1, each row nx values along UTM x, metres above the scene origin
    Trees/<Tree_ID>.glb  the trees to place (default: usable, borderline and young: young trees
                         are real orchard trees too; rejected ones are gappy and would look broken)
    Trees/<Tree_ID>.glb is the 25k 'near' version (04_tree_lod0.glb) when it exists: the scenery
                         trees are never cut, so the 60k cuttable mesh isn't needed here
    Trees/<Tree_ID>_lod1.glb, _lod2.glb  lighter versions for distance (pipeline/make_lods.py, run
                         here in Blender for trees whose LODs are missing or older; --no-lods skips)
    environment.json     scene origin (UTM), grid, and per tree its trunk-base position (UTM)
Unity's EnvironmentSceneBuilder (Assets/Environments/Editor) then builds
Assets/Environments/<PLOT>/Orchard_<PLOT>.unity: terrain mesh, trees at their real positions with
the bark material, a sun, a procedural sky, colour grading, lighting presets (morning, noon,
evening, night; keys 1-4 or T in Play) and a desktop walk/fly camera. With --build it runs here
in Unity batch mode (needs the project free: Unity and Unity Hub closed); otherwise use
Tools > Tree Pipeline > Build Environment Scenes, or just open Unity: it rebuilds a scene older
than its environment.json.

Positions: Unity = (-dx, dz, -dy) for a UTM offset (dx, dy, dz) from the origin, the same axis
change glTFast applies to the trees, so trees and terrain line up.

Usage:
    python unity/unity_environment.py MIR3 [--verdicts usable borderline young]
        [--cell 0.5 (default: by plot size)] [--margin 15] [--build] [--no-lods] [--unity-project ../My_VR_tree/My_VR_tree]
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import ROOT, UNITY_PROJECT, is_unity_project, plot_dir, plot_trees, tree_dir

MAX_GRID_POINTS = 60_000
UNITY = Path.home() / "Unity/Hub/Editor/{version}/Editor/Unity"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plot")
    ap.add_argument("--verdicts", nargs="+", default=["usable", "borderline", "young"])
    ap.add_argument("--cell", type=float, default=0.0,
                    help="terrain grid (m; the DTM is 0.1 m). Default: 0.5, coarser (0.75, 1, 1.5 m) for "
                         "large plots so the grid stays under MAX_GRID_POINTS (the ground is one mesh, "
                         "always drawn: MIR2 at 0.5 m was ~380 k triangles)")
    ap.add_argument("--margin", type=float, default=15.0, help="terrain beyond the outermost trunks (m)")
    ap.add_argument("--unity-project", type=Path, default=UNITY_PROJECT, help="default: UNITY_PROJECT (pipeline_paths)")
    ap.add_argument("--material", default="Assets/TreeBark/TreeBark.mat")
    ap.add_argument("--build", action="store_true", help="build the scene now with Unity in batch mode")
    ap.add_argument("--no-lods", action="store_true", help="no lighter distance versions (LOD0 only)")
    args = ap.parse_args()
    if not is_unity_project(args.unity_project):
        raise SystemExit(f"no Unity project at {args.unity_project} (set UNITY_PROJECT or --unity-project)")

    trees = []
    for t in plot_trees(args.plot):
        d = tree_dir(t)
        if not (d / "04_tree.glb").exists() or not (d / "validation.json").exists():
            continue
        verdict = json.loads((d / "validation.json").read_text())["verdict"]
        if verdict in args.verdicts:
            trees.append({"tree": t, "verdict": verdict, "file": f"Trees/{t}.glb",
                          "utm": json.loads((d / "metadata.json").read_text())["offset_xyz"]})
    if not trees:
        raise SystemExit(f"{args.plot}: no {'/'.join(args.verdicts)} trees with a mesh")
    if not args.no_lods:
        log = plot_dir(args.plot) / "logs" / "make_lods.log"
        log.parent.mkdir(exist_ok=True)
        with open(log, "w") as f:
            subprocess.run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "pipeline" / "make_lods.py"),
                            "--"] + [str(tree_dir(t["tree"])) for t in trees], stdout=f, stderr=subprocess.STDOUT)
        summary = [l for l in log.read_text().splitlines() if l.startswith("lods done")]
        print(f"LODs: {summary[-1][11:] if summary else 'failed, see ' + str(log)}")
        for t in trees:
            lods = [f"Trees/{t['tree']}_lod{k}.glb" for k in (1, 2)]
            if all((tree_dir(t["tree"]) / f"04_tree_lod{k}.glb").exists() for k in (1, 2)):
                t["lods"] = lods

    dtm = np.load(plot_dir(args.plot) / "00_dtm.npz")
    z, c0, x0, y0 = dtm["z"].astype(np.float64), float(dtm["cell"]), float(dtm["x0"]), float(dtm["y0"])
    xy = np.array([t["utm"][:2] for t in trees])
    lo, hi = xy.min(0) - args.margin, xy.max(0) + args.margin
    # crop (cell centres at x0 + (i + 0.5) * c0), then average blocks of k x k DTM cells
    cell_m = args.cell
    if cell_m <= 0:
        span = hi - lo
        cell_m = next((c for c in (0.5, 0.75, 1.0, 1.5) if (span[0] / c) * (span[1] / c) <= MAX_GRID_POINTS), 2.0)
    k = max(1, round(cell_m / c0))
    i0, j0 = (max(0, int((lo[0] - x0) / c0)), max(0, int((lo[1] - y0) / c0)))
    i1, j1 = (min(z.shape[0], int((hi[0] - x0) / c0) + 1), min(z.shape[1], int((hi[1] - y0) / c0) + 1))
    i1, j1 = i0 + (i1 - i0) // k * k, j0 + (j1 - j0) // k * k
    crop = z[i0:i1, j0:j1]
    grid = crop.reshape(crop.shape[0] // k, k, crop.shape[1] // k, k).mean(axis=(1, 3))  # [ix, iy]
    nx, ny = grid.shape
    cell = c0 * k
    gx0, gy0 = x0 + i0 * c0 + cell / 2, y0 + j0 * c0 + cell / 2  # UTM of grid point (0, 0)

    origin = [round(float((lo[0] + hi[0]) / 2), 3), round(float((lo[1] + hi[1]) / 2), 3),
              round(float(np.median(grid)), 3)]
    out = args.unity_project / "Assets" / "Environments" / args.plot
    (out / "Trees").mkdir(parents=True, exist_ok=True)
    wanted = {}  # file in Trees/ -> source
    for t in trees:
        near = tree_dir(t["tree"]) / "04_tree_lod0.glb"
        wanted[out / t["file"]] = near if near.exists() and not args.no_lods else tree_dir(t["tree"]) / "04_tree.glb"
        for k, f in enumerate(t.get("lods", []), 1):
            wanted[out / f] = tree_dir(t["tree"]) / f"04_tree_lod{k}.glb"
    for old in (out / "Trees").glob("*.glb"):
        if old not in wanted:
            old.unlink()
            Path(str(old) + ".meta").unlink(missing_ok=True)
    for dst, src in wanted.items():
        if not dst.exists() or dst.read_bytes() != src.read_bytes():
            shutil.copy2(src, dst)
    (grid.T - origin[2]).astype("<f4").tofile(out / "terrain.bytes")  # row j (y), then i (x)
    env = {"plot": args.plot, "origin_utm": origin, "material": args.material,
           "terrain": {"file": "terrain.bytes", "nx": nx, "ny": ny, "cell": cell,
                       "x0": round(gx0 - origin[0], 3), "y0": round(gy0 - origin[1], 3)},
           "trees": trees}
    (out / "environment.json").write_text(json.dumps(env, indent=1))
    counts = ", ".join(f"{sum(t['verdict'] == v for t in trees)} {v}" for v in args.verdicts)
    print(f"{out}: {len(trees)} trees ({counts}); terrain {nx} x {ny} at {cell} m "
          f"({nx * cell:.0f} x {ny * cell:.0f} m, height range {np.ptp(grid):.2f} m)")

    if args.build:
        version = (args.unity_project / "ProjectSettings" / "ProjectVersion.txt").read_text().split()[1]
        log = plot_dir(args.plot) / "logs" / "unity_environment.log"
        log.parent.mkdir(exist_ok=True)
        done = subprocess.run([str(UNITY).format(version=version), "-batchmode", "-quit", "-projectPath",
                               str(args.unity_project), "-executeMethod", "EnvironmentSceneBuilder.BuildAll",
                               "-logFile", str(log)])
        if done.returncode != 0:
            print(f"batch build failed (log {log}); the project is probably locked by Unity or Unity Hub. "
                  "Unity rebuilds the scene when it next opens the project, or use "
                  "Tools > Tree Pipeline > Build Environment Scenes.")
            return
        print(f"built Assets/Environments/{args.plot}/Orchard_{args.plot}.unity (log {log})")


if __name__ == "__main__":
    main()
