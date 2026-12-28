"""Copy the files the project page serves but does not own: the showcase tree models and the reports.

    python site/update_assets.py [--full PATH] [--short PATH]

- Models: the LOD1 mesh (04_tree_lod1.glb) of every tree in pipeline_paths.SHOWCASE_TREES goes to
  site/models/<Tree_ID>.glb. LOD1 is the level a headset shows at mid distance, about 1 MB a tree,
  small enough for a web viewer.
- Reports: the full and the short report PDFs go to site/downloads/ under fixed names, so the links
  in the pages never change. By default they are read from the folder above the repository
  (report.pdf and report_short.pdf, where LaTeX writes them).

The figures in site/img/ are copied once by hand and kept in git; this script does not touch them.
Run it after a rebuild of the showcase trees or of a report, then commit site/.
"""
import argparse
import shutil
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE.parent / "pipeline"))
from pipeline_paths import ROOT, SHOWCASE_TREES, tree_dir  # noqa: E402

REPORTS = ROOT.parent
DOWNLOADS = {"full": "orchard3d_report_extended.pdf", "short": "orchard3d_report.pdf"}


def copy(src, dst):
    src = Path(src)
    if not src.exists():
        print(f"missing, skipped: {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"{src} -> {dst.relative_to(SITE.parent)} ({src.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", default=REPORTS / "report.pdf", help="full report PDF")
    ap.add_argument("--short", default=REPORTS / "report_short.pdf", help="short report PDF")
    a = ap.parse_args()
    for tid in SHOWCASE_TREES:
        copy(tree_dir(tid) / "04_tree_lod1.glb", SITE / "models" / f"{tid}.glb")
    copy(a.full, SITE / "downloads" / DOWNLOADS["full"])
    copy(a.short, SITE / "downloads" / DOWNLOADS["short"])


if __name__ == "__main__":
    main()
