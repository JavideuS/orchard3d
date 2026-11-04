# tools/

Development checks. None of them is needed to run the pipeline.

| File | What it checks |
|---|---|
| `regression_check.py snapshot\|compare` | Reruns must give byte-identical files: snapshot the tree folders, change code, rerun, compare (defaults to the 6 hand-cut trees) |
| `check_extraction.py [PLOT]` | Stage 0 against the hand-cut trees: recall and precision per tree, point by point |
| `check_diamonds.py <skeleton.json>` | Skeleton loops: node pairs close in 3D but far apart along the tree |
| `render_closeups.py` | **Runs inside Blender.** Grey close-ups of twig junctions, to compare mesher versions |
| `compare_scene.py <PLOT> --tag <tag>` | A Unity scene with two versions of each tree side by side (e.g. after a mesher change) |

Typical use before committing a change to a stage:

```bash
python tools/regression_check.py snapshot --dir backups/regression/before
# ... change code, rerun pipeline/run_all.sh on the trees ...
python tools/regression_check.py compare --dir backups/regression/before
```
