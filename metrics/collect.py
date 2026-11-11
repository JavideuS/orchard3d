"""Collect the per-tree metrics (06_qsm_tree.json) into tables.

    python metrics/collect.py [PLOT ...]        (default: given MIR1 MIR2 MIR3)

Writes work/<PLOT>/qsm_<PLOT>.csv (one row per current tree of the plot) and
work/metrics/qsm_all.csv (all plots together). Trees without 06_qsm_tree.json are listed
and skipped; run pipeline/06_qsm.py on them first.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from pipeline_paths import WORK, plot_dir, plot_trees, tree_dir  # noqa: E402

PLOTS = ["given", "MIR1", "MIR2", "MIR3"]
TWINS = {"Tree_001": "MIR3_T58", "Tree_002": "MIR3_T56", "Tree_003": "MIR3_T51",
         "Tree_004": "MIR3_T47", "Tree_006": "MIR3_T46", "Tree_007": "MIR3_T50"}


def rows_for(plot):
    rows, missing = [], []
    for t in plot_trees(plot):
        f = tree_dir(t) / "06_qsm_tree.json"
        if not f.exists():
            missing.append(t)
            continue
        m = json.loads(f.read_text())["metrics"]
        rows.append({"tree": t, "plot": plot, "twin": TWINS.get(t, ""), **m})
    return rows, missing


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    plots = sys.argv[1:] or PLOTS
    everything = []
    for p in plots:
        rows, missing = rows_for(p)
        write(plot_dir(p) / f"qsm_{p}.csv", rows)
        everything += rows
        verdicts = {}
        for r in rows:
            verdicts[r.get("verdict")] = verdicts.get(r.get("verdict"), 0) + 1
        print(f"{p}: {len(rows)} trees {verdicts}" + (f", missing {len(missing)}: {missing[:5]}" if missing else ""))
    write(WORK / "metrics" / "qsm_all.csv", everything)
    print(f"-> {WORK / 'metrics' / 'qsm_all.csv'} ({len(everything)} rows)")


if __name__ == "__main__":
    main()
