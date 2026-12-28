"""Unity check scene: a plot's trees with bark, grouped by validator verdict (default: borderline and reject).

The Blender check shows shape only; with bark (Unity) borderline trees are easier to judge.
This copies each tree's 04_tree.glb into <unity-project>/Assets/TreeChecks/<PLOT>/ and writes
checks.json there (tree, verdict, reason, far_share). Unity's TreeCheckSceneBuilder then
builds Assets/TreeChecks/<PLOT>/TreeCheck_<PLOT>.unity: one row block per verdict, each tree
labelled with its id and reason, all with the bark material. It runs when checks.json
changes (Unity open), or by hand: Tools > Tree Pipeline > Build Tree Check Scenes; with
--build it is run here in batch mode (Unity must be closed).

Usage:
    python unity/unity_check_scene.py MIR3 [--verdicts borderline reject] [--build]
        [--unity-project ../My_VR_tree/My_VR_tree] [--material Assets/TreeBark/TreeBark.mat]
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import UNITY_PROJECT, is_unity_project, plot_dir, plot_trees, tree_dir
UNITY = Path.home() / "Unity/Hub/Editor/{version}/Editor/Unity"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plot")
    ap.add_argument("--verdicts", nargs="+", default=["borderline", "reject"])
    ap.add_argument("--unity-project", type=Path, default=UNITY_PROJECT, help="default: UNITY_PROJECT (pipeline_paths)")
    ap.add_argument("--material", default="Assets/TreeBark/TreeBark.mat")
    ap.add_argument("--build", action="store_true", help="build the scene now with Unity in batch mode")
    args = ap.parse_args()
    if not is_unity_project(args.unity_project):   # e.g. a fresh clone: nothing to write into
        print(f"{args.plot}: no Unity project at {args.unity_project}, check scene skipped "
              "(set UNITY_PROJECT or --unity-project)")
        return

    out = args.unity_project / "Assets" / "TreeChecks" / args.plot
    trees, copies = [], []
    for val in [tree_dir(t) / "validation.json" for t in plot_trees(args.plot)]:
        if not val.exists():
            continue
        v = json.loads(val.read_text())
        glb = val.parent / "04_tree.glb"
        if v["verdict"] not in args.verdicts or not glb.exists():
            continue
        copies.append((glb, f"{v['tree']}.glb"))
        reason = "; ".join(v["reasons"])
        if "review" in v:  # the user's verdict, with the automatic one for reference
            reason = f"reviewed ({v['auto_verdict']} by rule): {v['review']}"
        trees.append({"tree": v["tree"], "verdict": v["verdict"], "reason": reason,
                      "far_share": v["metrics"].get("far_share", 0.0), "file": f"{v['tree']}.glb"})
    if not trees and not out.exists():
        print(f"{args.plot}: no {' or '.join(args.verdicts)} trees, no Unity check scene")
        return
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.glb*"):
        old.unlink()
    for glb, name in copies:
        shutil.copy2(glb, out / name)
    trees.sort(key=lambda t: (args.verdicts.index(t["verdict"]), t["tree"]))
    (out / "checks.json").write_text(json.dumps(
        {"plot": args.plot, "material": args.material, "verdicts": args.verdicts, "trees": trees}, indent=2))
    counts = ", ".join(f"{sum(t['verdict'] == v for t in trees)} {v}" for v in args.verdicts)
    print(f"{out}: {len(trees)} trees ({counts})")

    if args.build:
        version = (args.unity_project / "ProjectSettings" / "ProjectVersion.txt").read_text().split()[1]
        log = plot_dir(args.plot) / "logs" / "unity_check.log"
        log.parent.mkdir(exist_ok=True)
        done = subprocess.run([str(UNITY).format(version=version), "-batchmode", "-quit", "-projectPath",
                               str(args.unity_project), "-executeMethod", "TreeCheckSceneBuilder.BuildAll",
                               "-logFile", str(log)])
        if done.returncode != 0:
            # usually the project lock: Unity, or Unity Hub, has the project open
            print(f"batch build failed (log {log}); the project is probably locked by Unity or Unity Hub.\n"
                  "Nothing lost: Unity rebuilds the scene itself when it next opens the project "
                  "(the scene is older than checks.json), or use Tools > Tree Pipeline > Build Tree Check Scenes.")
            return
        print(f"built Assets/TreeChecks/{args.plot}/TreeCheck_{args.plot}.unity (log {log})")


if __name__ == "__main__":
    main()
