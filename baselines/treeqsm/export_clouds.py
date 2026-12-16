"""Export the clean tree clouds as plain N x 3 text for TreeQSM.

    python baselines/treeqsm/export_clouds.py [--trees MIR1_T08 MIR1_T07 ...] [--out work/treeqsm]

Writes work/treeqsm/<tree>/points.txt in the tree's local frame (metres, base at the origin),
the same frame as 06_qsm_cylinders.csv, so both QSMs can be compared without any transform.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from pipeline_paths import tree_dir  # noqa: E402  (given trees live in work/given/, not work/Tree/)
# two trees per plot: the three plots have very different point densities
# (MIR1 ~550k points per tree, MIR3 ~60k, MIR2 ~18k), which is part of the question
DEFAULT_TREES = ["MIR1_T08", "MIR1_T07", "MIR2_T133", "MIR2_T086", "MIR3_T48", "MIR3_T59"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+", default=DEFAULT_TREES)
    ap.add_argument("--out", type=Path, default=ROOT / "work" / "treeqsm")
    args = ap.parse_args()
    for t in args.trees:
        src = tree_dir(t) / "01_clean.ply"
        p = np.asarray(o3d.io.read_point_cloud(str(src)).points)
        d = args.out / t
        d.mkdir(parents=True, exist_ok=True)
        np.savetxt(d / "points.txt", p, fmt="%.4f")
        print(f"{t}: {len(p)} points -> {d / 'points.txt'}")


if __name__ == "__main__":
    main()
