# pipeline/

The pipeline itself: from a plot scan to packaged trees. Entry points are the two shell scripts; the Python files are the stages they call, each also runnable on its own (usage at the top of every file).

## Entry points

| Script | Runs |
|---|---|
| `run_plot.sh <PLOT>` | a whole plot: Stage 0, every tree that changed, validation, packaging, exports, check scenes |
| `run_all.sh <Tree_ID> ...` | stages 1–3 and validation for single trees |

Both use `python` from the active environment (`PY=...` to override) and `blender` from `PATH`. Environment flags: `REDO=1`, `FROM=<n>`, `DEBUG=1` (see the main README).

## Stages

| File | Input → output (in `work/`) | Notes |
|---|---|---|
| `00_extract_trees.py` | `<data folder>/<PLOT>.laz` → `<PLOT>/trees/<id>/00_tree.laz`, `00_dtm.npz`, `tree_ids.json` | Streams the plot in chunks; calls `pdal` for the ground filter; reads `configs/<PLOT>.json` |
| `01_prepare.py` | tree `.laz` → `01_clean.ply`, `01_voxel40mm.ply`, `metadata.json` | Trunk base moved to (0, 0, 0); UTM offset kept in `metadata.json` |
| `crotch_rule.py` | (module) | The crotch (where the trunk ends) from the cloud's slices and the skeleton fork; used by `06_qsm.py`, `trunk_measures.py`, the label tools and the hybrid baseline |
| `shape_checks.py` | (module) | U-turn check on any skeleton; used by the quality metric (C5) |
| `02_skeleton.py` | `01_clean.ply` (2.5 cm working cloud, in memory) → `02_skeleton_raw.json` | Level-set skeleton with gap bridging (`--bridge route`, route links, default since Dec 8; `--bridge chain`, the default before; docs/notes/quality_metric.md). Since Dec 16: 4 cm slices, Taubin smoothing, no cluster merging (docs/notes/photo_analysis.md; the settings before are in the script's docstring) |
| `02b_clean_skeleton.py` | → `02_skeleton.json` | Branches, depths, radii, trunk profile: the structure every later step uses. Since Dec 16 the axis is re-centred on the bark and the radius is the median bark distance (`--radius-from-bark 50`; 0 = the run before) |
| `validate_trees.py` | → `validation.json` | Verdict per tree; `reviews/<PLOT>.json` overrides it |
| `03_mesh_blender.py` | → `04_tree.glb`, `03_mesh_stats.json` | **Runs inside Blender.** Fused wood + twig tubes, colour, branch data per vertex |
| `make_lods.py` | → `04_tree_lod0/1/2.glb` | **Runs inside Blender.** Lighter versions for scenery trees |
| `04_package.py` | → `packages/<PLOT>/TreePackages/` | `tree.glb`, `branches.json`, `colliders.json`, `tree_info.json` + manifest for the simulator's loader |
| `05_export_clouds.py` | → `exports/<PLOT>/` | The tree clouds with the sky tint replaced, for sharing |
| `make_check_scene.py` | → `work/<PLOT>/check_by_verdict.blend` | **Runs inside Blender.** All trees in a grid, grouped by verdict, for a visual check |

`pipeline_paths.py` is the one place that knows where files live (`work/` layout, tree ids, sources); the other scripts import it. Tree ids: `<PLOT>_T<N>` for extracted trees (`MIR3_T12`), `Tree_NNN` for the hand-cut reference trees.

Blender scripts are run as `blender -b --factory-startup --python pipeline/<script>.py -- <args>`.
