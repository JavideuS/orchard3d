# orchard3d

Turns drone photogrammetry point clouds of an orchard into game-ready trees for a VR pruning simulator: one closed mesh per tree that knows its own branches, so a cut removes exactly the wood beyond it.

Built for leafless pistachio plots scanned with a drone and reconstructed in Metashape (LAZ with RGB, UTM 30N), at CAR-CSIC (2026).

```
plot.laz ──► 0 Extract ──► 1 Clean ──► 2 Skeleton ──► 3 Mesh ──► 4 Validate ──► 5 Package ──► 6 Orchard
           one cloud      recentred   branch graph   closed mesh   usable /      tree.glb +    Unity scene
           per tree       4 cm cloud  with radii     + branch data  reject        branches.json per plot
```

## Repository

```
pipeline/   stages 0–5, validation and the run scripts (run_plot.sh, run_all.sh)
unity/      stage 6: orchard scene data for Unity, bark import, copying trees to a Quest
metrics/    stage 7 across trees: per-plot tables, twin check, allometry, figures
tools/      development checks: regression, extraction recall, renders, comparison scenes
configs/    per-plot settings (only values that differ from the defaults)
reviews/    visual verdicts per plot, which override the validator
```

Each folder has a short README with its files and formats.

## Setup

Requirements:

- **Python 3.12** with the packages in `requirements.txt`
- **Blender 5.2 LTS** on `PATH` as `blender` (meshing runs headless)
- **PDAL 2.10** on `PATH` as `pdal` (ground filter in Stage 0)

```bash
python -m venv ~/.venvs/orchard3d        # or any environment you already use
source ~/.venvs/orchard3d/bin/activate
pip install -r requirements.txt
```

The scripts use `python` from the active environment; set `PY=/path/to/python` to override.

**Folder layout.** The scripts expect the data and the Unity project next to the repo:

```
code/
├── orchard3d/        this repo
├── Dataset/          <PLOT>.laz, and trees_unzipped/trees/Tree_NNN.laz (hand-cut reference trees)
└── My_VR_tree/       Unity project (only for the orchard scenes, step 6)
```

## Running

One plot, end to end:

```bash
pipeline/run_plot.sh MIR3          # Stage 0 + every tree + validation + packages + exports + check scenes
pipeline/run_plot.sh given         # the hand-cut reference trees
```

The run is resumable: only trees whose input changed are rebuilt. Logs go to `work/<PLOT>/logs/`.

| Variable | Effect |
|---|---|
| `REDO=1` | rebuild every tree |
| `FROM=<n>` | start at step n (e.g. `FROM=3` only revalidates and repackages) |
| `DEBUG=1` | keep debug output: skeleton PNGs, `03_tree.blend`, preview renders (~5 MB per tree) |

Single trees: `pipeline/run_all.sh MIR3_T012 Tree_002`.

## How it works

| Stage | Script (in `pipeline/` unless noted) | What it does |
|---|---|---|
| 0 Extract | `00_extract_trees.py` | Ground filter (PDAL CSF) and terrain model; trunks found as narrow clusters 0.3–0.8 m above ground; floating crown pieces attached to their trunk; a shape test rejects roofs, cars, poles and fences. Tree ids stay stable between runs. |
| 1 Clean | `01_prepare.py` | Moves the trunk base to the origin, removes outliers and soil, writes a 4 cm working cloud. |
| 2 Skeleton | `02_skeleton.py`, `02b_clean_skeleton.py` | Level-set skeleton: geodesic slices from the trunk base, one node per cluster centre, so hollow bark rings give the branch axis. Scan gaps are bridged by a spanning tree that follows branch direction. Cleaning removes false links and parallel duplicates, re-centres the axis on the bark, measures radii from the bark points (pipe model for twigs) and lofts the trunk profile. |
| 3 Mesh | `03_mesh_blender.py` | Spheres and cylinders fused by voxel remesh into one closed wood surface, smooth tubes for twigs, colour from the scan with a sky-tint correction. Every vertex stores branch id, depth, distance along the branch and radius (glTF `uv2`, `uv3`). |
| 4 Validate | `validate_trees.py` | Verdict per tree: **usable**, **borderline**, **young** (too small, kept as scenery) or **reject** (too many gaps). Review files in `reviews/` override it. |
| 5 Package | `04_package.py`, `make_lods.py`, `05_export_clouds.py` | `tree.glb`, `branches.json`, `colliders.json`, `tree_info.json` per tree and a manifest for the simulator's runtime loader; lighter versions for scenery; recoloured point clouds for sharing. |
| 6 Orchard | `unity/unity_environment.py`, `unity/ground_ortho.py`, `unity/make_ambience.py` | Unity scene per plot: terrain, ground photo from the scan, grass, light presets, sound, trees at their real positions. |
| 7 Structure | `06_qsm.py`, `metrics/collect.py`, `metrics/analyze.py`, `tools/render_order.py` | Branch order per skeleton node (crotch = first major fork, scaffolds = limbs leaving the crotch zone with ≥ 10% of the branch length), cylinder table and one row of metrics per tree (height, crown, TCSA, scaffolds, length and volume per order). Collected per plot and analysed in `work/metrics/`. Run by `run_all.sh`; details in `metrics/README.md`. |

## Outputs

| Where | What |
|---|---|
| `work/<PLOT>/trees/<Tree_ID>/` | every intermediate file of one tree (layout in `pipeline/pipeline_paths.py`) |
| `packages/<PLOT>/TreePackages/` | what the simulator's runtime loader reads |
| `exports/<PLOT>/` | recoloured point clouds with their own README |
| `work/metrics/` | metrics of all trees (`qsm_all.csv`), summary tables and figures |

None of these are tracked by git.

## Checks

- `tools/regression_check.py snapshot|compare`: the pipeline is deterministic, so a rerun must give byte-identical files.
- `tools/check_extraction.py MIR3`: how many points of each hand-cut tree Stage 0 recovers (99.6–100% on MIR3).

## Known limitations

- Twigs the drone missed stay missing; trees with too many gaps are rejected, not repaired.
- Radii and branch lengths are not yet checked against field measurements or another QSM (TreeQSM comparison pending). Lengths are lower bounds; thin-branch radii come out too thick (blur).
- Thresholds were tuned on one species, against one reviewer's labels.
- The simulator's cutting tool still splits by mesh pieces, so it over-cuts thick fused wood until it uses the branch data.
