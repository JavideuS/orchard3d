"""Show where the final meshes break: flying pieces in red on the grey mesh.

    python tools/flying_figs.py [--trees MIR1_T07 ...] [--top 12] [--gap-mm 20]

Reads each tree's 03_mesh_check.json (pipeline/check_mesh.py); by default takes the --top trees
with the largest share of the mesh in flying pieces. For each: the mesh with the flying parts red
(work/figs/flying/<tree>.png, rendered from the usual view and from 90 degrees) and a table
work/figs/flying/flying.csv (tree, flying parts, share, largest gap, and each piece's centre).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from pipeline_paths import tree_dir  # noqa: E402
import check_mesh  # noqa: E402

OUT = ROOT / "work" / "figs" / "flying"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--gap-mm", type=float, default=check_mesh.GAP_MM)
    args = ap.parse_args()
    trees = args.trees
    rows = []
    if not trees:
        cand = []
        for d in (ROOT / "work").glob("*/trees/*/03_mesh_check.json"):
            r = json.loads(d.read_text()); cand.append((r["flying_share"], d.parent.name))
        trees = [t for s, t in sorted(cand, reverse=True)[: args.top] if s > 0]
    OUT.mkdir(parents=True, exist_ok=True)
    for t in trees:
        w = tree_dir(t)
        m, tri_part, flying = check_mesh.check(w / "04_tree.glb", args.gap_mm, with_parts=True)
        r = check_mesh.check(w / "04_tree.glb", args.gap_mm)
        T = np.asarray(m.triangles); col = np.full((len(np.asarray(m.vertices)), 3), 0.72)
        fl = np.isin(tri_part, list(flying))
        col[T[fl].ravel()] = [0.85, 0.05, 0.05]
        m.vertex_colors = o3d.utility.Vector3dVector(col)
        V = np.asarray(m.vertices)                           # glTF is y-up; the renderer reads PLY as z-up
        m.vertices = o3d.utility.Vector3dVector(np.column_stack([V[:, 0], -V[:, 2], V[:, 1]]))
        ply = OUT / f"{t}_flying.ply"
        o3d.io.write_triangle_mesh(str(ply), m)
        for az, tag in ((-60, ""), (30, "_90")):
            subprocess.run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "tools" / "render_glb.py"), "--",
                            str(OUT / f"{t}{tag}.png"), str(ply), "--size", "1600", "--azim", str(az)],
                           check=True, capture_output=True)
        rows += [{"tree": t, "flying_parts": r["flying_parts"], "flying_share": r["flying_share"],
                  "max_gap_mm": r["flying_max_gap_mm"], **{f"piece_{k}": f"{p['centre']} ({p['tris']} tris, gap {p['gap_mm']} mm)"
                                                          for k, p in enumerate(r["flying"][:5])}}]
        print(t, r["flying_parts"], "flying parts", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "flying.csv", index=False)


if __name__ == "__main__":
    main()
