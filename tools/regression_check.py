"""Check that pipeline outputs did not change: compare each tree's folder against a snapshot.

Usage:
    python tools/regression_check.py snapshot   [--dir backups/regression/<name>] [trees...]
    python tools/regression_check.py compare    [--dir backups/regression/<name>] [trees...]

Files a tree does not have (e.g. no mesh yet) are skipped; one that appears or disappears counts
as a change. The pipeline is deterministic, so "unchanged" means byte-identical, with one exception:
for .glb files the exporter's version label (asset.generator) is ignored, since Blender
updates change it without changing any geometry, colour or branch data.
"""
import argparse
import json
import shutil
import struct
from datetime import date
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import ROOT, tree_dir
FILES = ["metadata.json", "01_clean.ply", "01_voxel40mm.ply", "02_skeleton_raw.json",
         "02_skeleton.json", "validation.json", "06_qsm_graph.json", "06_qsm_tree.json",
         "06_qsm_cylinders.csv", "03_mesh_stats.json", "03_mesh_check.json", "04_tree.glb"]
DEFAULT_TREES = ["Tree_001", "Tree_002", "Tree_003", "Tree_004", "Tree_006", "Tree_007"]


def glb_parts(path):
    d = path.read_bytes()
    length = struct.unpack("<I", d[12:16])[0]
    meta = json.loads(d[20:20 + length])
    meta.get("asset", {}).pop("generator", None)
    return meta, d[20 + length:]


def same(a, b):
    if a.suffix == ".glb":
        return glb_parts(a) == glb_parts(b)
    return a.read_bytes() == b.read_bytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["snapshot", "compare"])
    ap.add_argument("trees", nargs="*", default=DEFAULT_TREES)
    ap.add_argument("--dir", type=Path, default=ROOT / "backups" / "regression" / date.today().strftime("%Y%m%d"))
    args = ap.parse_args()

    for tree in args.trees:
        src, snap = tree_dir(tree), args.dir / tree
        if args.action == "snapshot":
            snap.mkdir(parents=True, exist_ok=True)
            for f in FILES:
                if (src / f).exists():
                    shutil.copy(src / f, snap / f)
            continue
        diffs = [f for f in FILES if (snap / f).exists() != (src / f).exists()
                 or ((snap / f).exists() and not same(snap / f, src / f))]
        print(f"{tree}: {'unchanged' if not diffs else 'CHANGED: ' + ', '.join(diffs)}")
    if args.action == "snapshot":
        print(f"snapshot of {len(args.trees)} trees -> {args.dir}")


if __name__ == "__main__":
    main()
