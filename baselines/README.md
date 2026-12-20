# baselines/

Other tree models, run on the same clean clouds and judged with the same evaluation (`evaluation/`).

## treeqsm/: TreeQSM and PyTLidar (the baseline)

PyTLidar is the Python port of TreeQSM (Raumonen et al.) and the baseline of the report since Dec 7, 2026. Since Dec 20 it runs on
the same clean clouds as our pipeline (`export_clouds.py` writes them from each tree's `01_clean.ply`).
MATLAB TreeQSM (GPLv3, not included) was run first on 6 trees and dropped on Dec 7; its runner
(`run_treeqsm.m`) is in the git history (tag `hybrid-stage-2c`). PyTLidar writes the same files, so the scripts here read both.

| File | What it does |
|---|---|
| `export_clouds.py [--trees ...]` | Clean tree clouds as N x 3 text in the tree's frame -> `work/treeqsm/<tree>/points.txt` |
| `run_pytlidar.py [--trees ...]` | PyTLidar with TreeQSM's own parameter search and optimum choice -> `work/pytlidar/<tree>/` |
| `compare.py` | Our stage-7 metrics against TreeQSM's, also with TreeQSM's cylinders relabelled by our order rule |
| `smooth.py` | TreeQSM / PyTLidar cylinders smoothed into continuous branches (used by the quality metric and the hybrid) |
| `twig_check.py` | Point support of each cylinder (are thin cylinders backed by scan points?) |
| `export_meshes.py` | Tube meshes of both models coloured by branch order, for viewing |

PyTLidar pins numba, so it may need its own environment: `PYTLIDAR_PY=/path/to/python` tells
`evaluation/scorecard.py` which Python to run it with.

## hybrid/: our trunk + PyTLidar branches (superseded)

PyTLidar's limbs looked cleaner than ours above the crotch, so in November we grafted them onto our trunk
and crotch. The hybrid led on point fit, but in December the photo check showed our limb axes 3-4 cm off the
bark; since the Dec 16 defaults (bark re-centring, median radius) our own model beats both the hybrid and
PyTLidar on structure (`docs/history.md`). It is kept because the scorecard and photo tables still report it.
The tag `hybrid-stage-2c` marks the last commit where its code sat in `pipeline/`.

| File | What it does |
|---|---|
| `hybrid.py [--trees ...] [--no-render]` | Builds the hybrid of each tree from `work/pytlidar/` -> `work/hybrid/<tree>/` + summary tables |
| `hybrid_graft.py` | The graft itself (`graft()`): trunk and crotch from our skeleton and the crotch rule, PyTLidar branches above, pieces joined through the cloud |
