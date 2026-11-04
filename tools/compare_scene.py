"""Comparison orchard: two versions of the same trees side by side, for judging a mesher change.

Each tree of the chosen plot / verdicts stands twice on flat ground, 2.5 m apart: on the left (west,
as seen from the start camera, which looks north) 04_tree.glb, on the right 04_tree<tag>.glb, each
with a sign (tree id and triangle count). Pairs in rows of --per-row, 10 m apart, rows 9 m. No LODs, so both
versions are always drawn in full. Written as an orchard plot
(<unity-project>/Assets/Environments/<NAME>/environment.json, plus flat terrain.bytes and the
trees), so EnvironmentSceneBuilder builds it with the lighting / bark presets, walking, sway and
grass of the orchards; it is not in the plot switcher or the build (open the scene directly). Delete
the folder to remove it. Variants to compare: e.g. 03_mesh_blender.py ... --tag _x writes
04_tree_x.glb next to 04_tree.glb (the adaptive budget was checked this way on 2026-11-03).

Usage:
    python tools/compare_scene.py MIR2 --verdicts young --tag _adaptive
        [--name Compare_MIR2_young] [--per-row 7] [--unity-project ../My_VR_tree/My_VR_tree]
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import ROOT, plot_trees, tree_dir

PAIR_GAP_M = 2.5   # between the two versions of a tree
PAIR_STEP_M = 10.0  # from pair to pair along a row
ROW_STEP_M = 9.0
MARGIN_M = 15.0
CELL_M = 1.0


def glb_triangles(path):
    b = path.read_bytes()
    n, = struct.unpack_from("<I", b, 12)
    j = json.loads(b[20:20 + n])
    return sum(j["accessors"][p["indices"]]["count"] // 3 for m in j["meshes"] for p in m["primitives"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plot")
    ap.add_argument("--verdicts", nargs="+", default=["young"])
    ap.add_argument("--tag", default="_adaptive")
    ap.add_argument("--name")
    ap.add_argument("--per-row", type=int, default=7)
    ap.add_argument("--unity-project", type=Path, default=ROOT.parent / "My_VR_tree" / "My_VR_tree")
    ap.add_argument("--material", default="Assets/TreeBark/TreeBark.mat")
    args = ap.parse_args()
    name = args.name or f"Compare_{args.plot}_{'_'.join(args.verdicts)}"

    trees = []
    for t in plot_trees(args.plot):
        d = tree_dir(t)
        a, b = d / "04_tree.glb", d / f"04_tree{args.tag}.glb"
        if a.exists() and b.exists() and (d / "validation.json").exists() \
                and json.loads((d / "validation.json").read_text())["verdict"] in args.verdicts:
            trees.append((t, a, b))
    if not trees:
        raise SystemExit(f"{args.plot}: no {'/'.join(args.verdicts)} trees with 04_tree{args.tag}.glb")

    out = args.unity_project / "Assets" / "Environments" / name
    if out.exists():
        shutil.rmtree(out / "Trees", ignore_errors=True)
    (out / "Trees").mkdir(parents=True, exist_ok=True)
    entries = []
    rows = (len(trees) + args.per_row - 1) // args.per_row
    # scene: east = -x; the camera looks north (-z), so west (UTM -x) is on its left
    for i, (t, a, b) in enumerate(trees):
        col, row = i % args.per_row, i // args.per_row
        x = (col - (args.per_row - 1) / 2) * PAIR_STEP_M
        y = row * ROW_STEP_M  # rows go north, away from the camera
        for k, (src, dx) in enumerate([(a, -PAIR_GAP_M / 2), (b, PAIR_GAP_M / 2)]):
            f = f"Trees/{t}{'' if k == 0 else args.tag}.glb"
            shutil.copy2(src, out / f)
            tris = glb_triangles(src)
            entries.append({"tree": f"{t}{'' if k == 0 else args.tag}", "verdict": "usable", "file": f,
                            "utm": [x + dx, y, 0.0], "lods": [],
                            "label": f"{t.split('_')[-1]}  {tris / 1000:.0f}k"})
    span_x = args.per_row * PAIR_STEP_M + 2 * MARGIN_M
    span_y = rows * ROW_STEP_M + 2 * MARGIN_M
    nx, ny = int(span_x / CELL_M) + 1, int(span_y / CELL_M) + 1
    x0, y0 = -span_x / 2, -MARGIN_M
    np.zeros((ny, nx), "<f4").tofile(out / "terrain.bytes")
    env = {"plot": name, "origin_utm": [0.0, 0.0, 0.0], "material": args.material,
           "terrain": {"file": "terrain.bytes", "nx": nx, "ny": ny, "cell": CELL_M, "x0": x0, "y0": y0},
           "trees": entries}
    (out / "environment.json").write_text(json.dumps(env, indent=1))
    a_tris = sum(glb_triangles(a) for _, a, _ in trees)
    b_tris = sum(glb_triangles(b) for _, _, b in trees)
    print(f"{out}: {len(trees)} pairs; {a_tris / 1e6:.2f} M -> {b_tris / 1e6:.2f} M triangles "
          f"({100 * b_tris / a_tris:.0f} %)")


if __name__ == "__main__":
    main()
