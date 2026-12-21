"""Lean copy of work/ for sharing (e.g. Google Drive): the results, without logs or rebuildable bulk.

Usage:
    python tools/export_work.py                    everything in work/, one zip per top folder
    python tools/export_work.py MIR3 given         only these top folders
    python tools/export_work.py --no-zip           plain folders instead of zips
    python tools/export_work.py --full             keep the heavy files too (still no logs)
    python tools/export_work.py --dry-run          only print what would go in and its size
    python tools/export_work.py --out <dir>        default: exports/work_<date>/

Never exported: logs/, *.log, *.blend1, archive/, __pycache__.
Left out unless --full (all rebuilt by the pipeline, or only useful for debugging):
    plot clouds (00_above_ground.laz, 00_trees_only.laz), 00_dtm.npz, rejected/,
    Blender scenes (*.blend), working clouds (01_*.ply), raw skeletons (02_skeleton_raw.*),
    03_node_colours.npz, LOD meshes (04_tree_lod*.glb), DEBUG preview PNGs,
    TreeQSM point dumps (points.txt).
Kept per tree: 00_tree.laz, 02_skeleton.{json,obj}, 03_mesh_stats.json, 04_tree.glb,
    06_qsm_*, metadata.json, validation.json. Kept per plot: 00_metadata.json, tree_ids.json,
    qsm_<PLOT>.csv, the 00_*.png overviews. Plus metrics/, figs/ and the QSM comparison folders.
Every export also gets README.txt (tools/export_README.txt): what each zip holds.
"""
import argparse
import shutil
import sys
import zipfile
from datetime import date
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
README = Path(__file__).with_name("export_README.txt")

NEVER_DIRS = {"logs", "archive", "__pycache__"}
NEVER_FILES = ["*.log", "*.blend1", "*.pyc"]
HEAVY_DIRS = {"rejected"}
HEAVY_FILES = [
    "00_above_ground.laz", "00_trees_only.laz", "00_dtm.npz",
    "*.blend",
    "01_*.ply", "02_skeleton_raw.*", "03_node_colours.npz", "04_tree_lod*.glb",
    "points.txt",
    "*_preview_*.png", "02_skeleton*.png",   # DEBUG=1 previews
]


def wanted(rel, full):
    """rel: path relative to work/."""
    dirs, name = set(rel.parts[:-1]), rel.name
    if dirs & NEVER_DIRS or any(fnmatch(name, p) for p in NEVER_FILES):
        return False
    if full:
        return True
    return not (dirs & HEAVY_DIRS or any(fnmatch(name, p) for p in HEAVY_FILES))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="*", help="top folders of work/ (default: all)")
    ap.add_argument("--out", type=Path, default=ROOT / "exports" / f"work_{date.today():%Y%m%d}")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folders = args.folders or sorted(p.name for p in WORK.iterdir() if p.is_dir())
    missing = [f for f in folders if not (WORK / f).is_dir()]
    if missing:
        sys.exit(f"not in work/: {', '.join(missing)}")
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)

    total_n = total_b = 0
    for folder in folders:
        files = sorted(p for p in (WORK / folder).rglob("*")
                       if p.is_file() and wanted(p.relative_to(WORK), args.full))
        size = sum(p.stat().st_size for p in files)
        all_size = sum(p.stat().st_size for p in (WORK / folder).rglob("*") if p.is_file())
        total_n += len(files)
        total_b += size
        print(f"{folder:10s} {len(files):5d} files  {size / 1e6:8.1f} MB  (of {all_size / 1e6:.1f} MB)")
        if args.dry_run or not files:
            continue
        if args.no_zip:
            for p in files:
                dst = args.out / p.relative_to(WORK)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        else:
            tmp = args.out / f"{folder}.zip.part"
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                for p in files:
                    z.write(p, p.relative_to(WORK))
            tmp.replace(args.out / f"{folder}.zip")

    print(f"{'total':10s} {total_n:5d} files  {total_b / 1e6:8.1f} MB")
    if not args.dry_run:
        shutil.copy2(README, args.out / "README.txt")
        out_size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
        print(f"written to {args.out}  ({out_size / 1e6:.1f} MB on disk)")


if __name__ == "__main__":
    main()
