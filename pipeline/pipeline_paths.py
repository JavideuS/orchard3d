"""Where things live in work/ (one place, so every script agrees).

    work/<PLOT>/                       plot level (Stage 0 and plot-wide steps)
        00_above_ground.laz, 00_dtm.npz, 00_trees_only.laz, 00_metadata.json, 00_*.png
        tree_ids.json                  stable tree names: name -> trunk position (00_extract_trees.py)
        rejected/<PLOT>_R<NN>.laz      big rejected objects, for checking
        logs/                          run logs (run_plot.sh, unity_check_scene.py)
        check_by_verdict.blend         Blender check scene (make_check_scene.py --by-verdict)
        trees/<Tree_ID>/               one folder per tree:
            00_tree.laz                the tree as cut by Stage 0 (Phase 1 input; not for given trees)
            metadata.json, 01_clean.ply, 01_voxel40mm.ply,
            02_skeleton_raw.{json,obj}, 02_skeleton.{json,obj},
            03_mesh_stats.json, 03_node_colours.npz, 04_tree.glb, validation.json
            (with DEBUG=1 also the preview PNGs and 03_tree.blend)
    work/given/trees/Tree_NNN/         the hand-cut trees (source: Dataset/trees_unzipped/trees/)

Variants (another set of stage options, side by side with the main run): ORCHARD_WORK=work/variants/<name>
points every script at that folder instead of work/ (evaluation/variant.py makes it: the trees' clouds are linked
from work/, options.json holds the extra arguments of each stage, stage_args()). Photos, PyTLidar, hybrid and
reviews stay shared.

Tree ids: <PLOT>_T<N> for Stage 0 trees (MIR2_T013), anything else (Tree_001) is "given".

Inputs (not in the repo) live in the data folder: ORCHARD_DATA, by default Dataset/ next to the repo.
    <DATA>/<PLOT>.laz                  a whole plot (Stage 0 input): run_plot.sh <PLOT>
    <DATA>/trees_unzipped/trees/<Tree_ID>.laz   single-tree clouds run by id (the hand-cut trees)
Any other single-tree cloud can be given to run_all.sh as a file; its outputs go to work/given/trees/<file name>/.

The Unity project the unity/ scripts write into (not in the repo): UNITY_PROJECT, by default My_VR_tree/My_VR_tree
next to the repo. Without one, those scripts skip (run_plot.sh step 6) or stop with a message.

As a command (for shell scripts):
    pipeline_paths.py dir <Tree_ID>      the tree's folder
    pipeline_paths.py source <Tree_ID>   its input cloud (Phase 1)
    pipeline_paths.py cloud <PLOT>       the plot's cloud (Stage 0)
    pipeline_paths.py trees <PLOT>       the plot's current tree ids, one per line
    pipeline_paths.py args <stage>       extra arguments of a stage in this variant (02_skeleton, 02b_clean_skeleton)
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_WORK = ROOT / "work"
WORK = Path(os.environ["ORCHARD_WORK"]).resolve() if os.environ.get("ORCHARD_WORK") else MAIN_WORK
GIVEN = "given"
DATA = Path(os.environ["ORCHARD_DATA"]).expanduser().resolve() if os.environ.get("ORCHARD_DATA") else ROOT.parent / "Dataset"
# The trees shown in the report and presentations (Dec 7): the four MIR3 trees Joao flew photo orbits
# around (DJI_202602251123_005, docs/notes/photo_analysis.md), so every model can be checked against the real
# tree. All four have verdict usable. Order: T51 first (most visible fine wood, reference orbit).
SHOWCASE_TREES = ["MIR3_T51", "MIR3_T16", "MIR3_T56", "MIR3_T11"]
GIVEN_SOURCES = DATA / "trees_unzipped" / "trees"
UNITY_PROJECT = (Path(os.environ["UNITY_PROJECT"]).expanduser().resolve() if os.environ.get("UNITY_PROJECT")
                 else ROOT.parent / "My_VR_tree" / "My_VR_tree")
# Metashape project each plot's cloud was exported from (next to the repo, not included). MIR3: the 287 orbit photos
# of DJI_202602251123_005, received Dec 20; their cameras are the photo checks' poses (evaluation/photo_cameras.py).
METASHAPE_PROJECTS = {"MIR3": ROOT.parent / "tree1feb.files" / "tree1feb.psx"}


def stage_args(stage):
    """Extra command-line arguments of a stage in the current variant (none in the main run)."""
    f = WORK / "options.json"
    return json.loads(f.read_text()).get(stage, []) if WORK != MAIN_WORK and f.exists() else []


def apply_constants(module, g):
    """A variant's own values for a module's constants (options.json "constants": {"<module>": {NAME: value}};
    a dict constant is updated, not replaced). Call it right after the constants, with globals()."""
    f = WORK / "options.json"
    every = json.loads(f.read_text()).get("constants", {}) if WORK != MAIN_WORK and f.exists() else {}
    unknown = sorted(m for m in every if not (ROOT / "pipeline" / f"{m}.py").exists())
    if unknown:   # a module renamed or removed: its values would be ignored without a word
        raise KeyError(f"{f}: constants for {', '.join(unknown)}, which is not a module in pipeline/")
    over = every.get(module, {})
    for k, v in over.items():
        if k not in g:
            raise KeyError(f"options.json: {module} has no constant {k}")
        g[k] = {**g[k], **v} if isinstance(g[k], dict) else v
    return over


def plot_of(tree_id):
    m = re.fullmatch(r"(.+)_T\d+", tree_id)
    return m.group(1) if m else GIVEN


def plot_dir(plot):
    return WORK / plot


def is_unity_project(path):
    """True if the folder is a Unity project (has ProjectSettings/ProjectVersion.txt)."""
    return (Path(path) / "ProjectSettings" / "ProjectVersion.txt").is_file()


def plot_cloud(plot):
    return DATA / f"{plot}.laz"


def tree_dir(tree_id):
    return plot_dir(plot_of(tree_id)) / "trees" / tree_id


def source_laz(tree_id):
    if plot_of(tree_id) == GIVEN:
        return GIVEN_SOURCES / f"{tree_id}.laz"
    return tree_dir(tree_id) / "00_tree.laz"


def plot_trees(plot):
    """Current trees of a plot: Stage 0's list (so trees it no longer finds are left out),
    or, for the given trees, the tree folders."""
    meta = plot_dir(plot) / "00_metadata.json"
    if meta.exists():
        return [t["name"] for t in json.loads(meta.read_text())["segmentation"]["trees"]]
    return sorted(p.name for p in (plot_dir(plot) / "trees").glob("*") if p.is_dir())


def all_plots():
    return sorted(p.name for p in WORK.glob("*") if (p / "trees").is_dir())


if __name__ == "__main__":
    cmd, arg = sys.argv[1:3]
    if cmd == "dir":
        print(tree_dir(arg))
    elif cmd == "source":
        print(source_laz(arg))
    elif cmd == "cloud":
        print(plot_cloud(arg))
    elif cmd == "args":
        print(" ".join(stage_args(arg)))
    elif cmd == "trees":
        print("\n".join(plot_trees(arg)))
    else:
        sys.exit(__doc__)
