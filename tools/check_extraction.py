"""Stage 0 accuracy against the hand-cut trees: how much of each reference tree was found, and what was added.

The given trees (Dataset/trees_unzipped/trees/Tree_*.laz) were cut by hand from MIR3, so they
are ground truth for 00_extract_trees.py there. For each one, the extracted tree whose trunk
seed is nearest is compared point by point (a point matches if one of the other set lies within
MATCH_M; both clouds come from the same scan, so matched points are the same points):
  recall     share of the reference's points present in the extracted tree
  precision  share of the extracted tree's points present in the reference
Unmatched extracted points are split into "below 0.2 m" (trunk base / ground), and higher ones
(crown parts the hand cut left out, or a neighbour's branches).

Usage:
    python tools/check_extraction.py [MIR3]
"""
import argparse
import json
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import ROOT, plot_dir, source_laz
REFS = ROOT.parent / "Dataset" / "trees_unzipped" / "trees"
MATCH_M = 0.005


def xyz(path):
    las = laspy.read(path)
    return np.vstack([las.x, las.y, las.z]).T, las


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plot", nargs="?", default="MIR3")
    args = ap.parse_args()
    work = plot_dir(args.plot)
    trees = json.loads((work / "00_metadata.json").read_text())["segmentation"]["trees"]
    seeds = np.array([t["seed_utm"] for t in trees])

    print(f"{'reference':9s} {'extracted':10s} {'ref pts':>8s} {'ext pts':>8s} {'recall':>7s} {'precision':>9s} "
          f"{'extra <0.2m':>11s} {'extra above':>11s}")
    rows = []
    for ref_path in sorted(REFS.glob("Tree_*.laz")):
        ref, _ = xyz(ref_path)
        z0 = ref[:, 2].min()
        c = np.median(ref[(ref[:, 2] > z0 + 0.3) & (ref[:, 2] < z0 + 0.8), :2], 0)
        k = int(np.argmin(np.linalg.norm(seeds - c, axis=1)))
        if np.linalg.norm(seeds[k] - c) > 1.0:
            print(f"{ref_path.stem:9s} not found (nearest trunk seed {np.linalg.norm(seeds[k] - c):.1f} m away)")
            continue
        ext, las = xyz(source_laz(trees[k]["name"]))
        hag = np.asarray(las.HeightAboveGround)
        recall = (cKDTree(ext).query(ref, distance_upper_bound=MATCH_M)[0] < MATCH_M).mean()
        hit = cKDTree(ref).query(ext, distance_upper_bound=MATCH_M)[0] < MATCH_M
        row = {"reference": ref_path.stem, "extracted": trees[k]["name"], "ref_points": len(ref),
               "ext_points": len(ext), "recall": round(float(recall), 3), "precision": round(float(hit.mean()), 3),
               "extra_low": int((~hit & (hag <= 0.2)).sum()), "extra_above": int((~hit & (hag > 0.2)).sum())}
        rows.append(row)
        print(f"{row['reference']:9s} {row['extracted']:10s} {row['ref_points']:8d} {row['ext_points']:8d} "
              f"{row['recall']:7.1%} {row['precision']:9.1%} {row['extra_low']:11d} {row['extra_above']:11d}")
    (work / "00_extraction_check.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
