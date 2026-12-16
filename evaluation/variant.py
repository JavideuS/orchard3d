"""A pipeline variant: the same trees rebuilt with other stage options, side by side with the main run.

    evaluation/variant.py make <name> --s2 "<02_skeleton args>" --s2b "<02b_clean_skeleton args>" [--note "..."]
    evaluation/variant.py run <name> [--trees ...] [--jobs 3] [--redo]
    evaluation/variant.py env <name>            prints ORCHARD_WORK=... for the other tools

make: work/variants/<name>/ with options.json (the stage arguments, read by pipeline_paths.stage_args; module constants
under "constants", pipeline_paths.apply_constants) and, per
plot, links to the plot-level files and to each tree's clouds (00_tree.laz, 01_*.ply, metadata.json) in work/,
so nothing is copied and Phase 1 is not rerun.
run: pipeline/run_all.sh (stages 2, 2b, validation, 06, mesh, mesh check) on every tree, in parallel, then
validate_trees.py --all (as run_plot.sh step 3). Logs in work/variants/<name>/logs/.

Then the usual tools, pointed at the variant, write into it (PyTLidar, hybrid, photos and reviews stay shared):
    ORCHARD_WORK=work/variants/<name> python evaluation/scorecard.py cuts|score --all|report
    ORCHARD_WORK=work/variants/<name> python evaluation/photo_compare.py ...
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from pipeline_paths import MAIN_WORK, all_plots, plot_of, plot_trees  # noqa: E402

TREE_FILES = ("00_tree.laz", "metadata.json")   # + every 01_* file


def vdir(name):
    return MAIN_WORK / "variants" / name


def link(src, dst):
    if not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src.resolve())


def cmd_make(a):
    d = vdir(a.name); d.mkdir(parents=True, exist_ok=True)
    opts = {"02_skeleton": shlex.split(a.s2), "02b_clean_skeleton": shlex.split(a.s2b), "note": a.note}
    f = d / "options.json"
    if f.exists():   # constants are edited in options.json by hand ({"constants": {"<module>": {NAME: value}}}): kept
        opts["constants"] = json.loads(f.read_text()).get("constants", {})
    if f.exists() and json.loads(f.read_text()) != opts and not a.force:
        sys.exit(f"{f} exists with other options (--force to replace; rebuild the trees after)")
    f.write_text(json.dumps(opts, indent=1))
    n = 0
    for plot in all_plots():
        src = MAIN_WORK / plot; (d / plot / "trees").mkdir(parents=True, exist_ok=True)
        for p in src.iterdir():
            if p.is_file():
                link(p, d / plot / p.name)
        for t in plot_trees(plot):
            st = src / "trees" / t; dt = d / plot / "trees" / t; dt.mkdir(exist_ok=True)
            for p in st.iterdir():
                if p.name in TREE_FILES or p.name.startswith("01_"):
                    link(p, dt / p.name)
            n += 1
    print(f"{d}: {n} trees linked; options {opts}")


def cmd_run(a):
    d = vdir(a.name)
    if not (d / "options.json").exists():
        sys.exit(f"no variant {d}: run make first")
    env = {**os.environ, "ORCHARD_WORK": str(d), "PY": os.environ.get("PY", sys.executable)}
    trees = a.trees or [t for p in all_plots() for t in plot_trees(p)]
    if not a.redo:   # an interrupted run carries on: skip trees whose mesh check is newer than the options
        opt = (d / "options.json").stat().st_mtime
        done = lambda t: (f := d / plot_of(t) / "trees" / t / "03_mesh_check.json").exists() and f.stat().st_mtime > opt
        skipped = [t for t in trees if done(t)]; trees = [t for t in trees if not done(t)]
        if skipped:
            print(f"{len(skipped)} trees already built with these options (--redo to rebuild)")
    (d / "logs").mkdir(exist_ok=True)

    def one(t):
        log = d / "logs" / f"{t}.log"
        r = subprocess.run([str(ROOT / "pipeline" / "run_all.sh"), t], cwd=ROOT, env=env, capture_output=True, text=True)
        log.write_text(r.stdout + r.stderr)
        bad = r.returncode != 0 or "Traceback" in r.stdout + r.stderr
        return t, bad

    failed = []
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (t, bad) in enumerate(ex.map(one, trees), 1):
            if bad:
                failed.append(t)
            if i % 20 == 0 or i == len(trees):
                print(f"{i}/{len(trees)} trees, {len(failed)} failed", flush=True)
    subprocess.run([env["PY"], str(ROOT / "pipeline" / "validate_trees.py"), "--all"], cwd=ROOT, env=env,
                   stdout=open(d / "logs" / "validate.log", "w"))
    if failed:
        print("failed (see logs/<tree>.log):", " ".join(failed))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("name"); m.add_argument("--s2", default=""); m.add_argument("--s2b", default="")
    m.add_argument("--note", default=""); m.add_argument("--force", action="store_true")
    r = sub.add_parser("run"); r.add_argument("name"); r.add_argument("--trees", nargs="+"); r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--redo", action="store_true")
    e = sub.add_parser("env"); e.add_argument("name")
    a = ap.parse_args()
    if a.cmd == "make":
        cmd_make(a)
    elif a.cmd == "run":
        cmd_run(a)
    else:
        print(f"ORCHARD_WORK={vdir(a.name)}")


if __name__ == "__main__":
    main()
