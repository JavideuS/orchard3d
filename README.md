# orchard3d

Turns drone photogrammetry point clouds of an orchard into game-ready trees for a VR pruning simulator: one closed mesh per tree that knows its own branches, so a cut removes exactly the wood beyond it. The same tree model gives structure metrics per tree (crotch, scaffolds, branch order, wood volume).

Built for leafless pistachio plots scanned with a drone and reconstructed in Metashape (LAZ with RGB, UTM 30N), at CAR-CSIC (Nov-Dec 2026).

<img src="docs/img/photo_model_mir3_t56.gif" width="420" alt="Drone photos of tree MIR3 T56 from four sides, flicking with the 3D model drawn over them">

*Tree MIR3 T56 from four sides: the drone photo, then the 3D model (`04_tree.glb`) drawn over it with that photo's
own camera (`evaluation/photo_model.py`).*

```
plot.laz ──► 0 Extract ──► 1 Clean ──► 2 Skeleton ──► 3 Mesh ──► 4 Validate ──► 5 Package ──► 6 Orchard
           one cloud      recentred,   branch graph   closed mesh   usable /      tree.glb +    Unity scene
           per tree       deduplicated with radii     + branch data  reject        branches.json per plot
                                            └──► 7 Structure: crotch, scaffolds, branch order, metrics per tree
```

## Videos and project page

- [Overview](https://youtu.be/29R4cKRYuQg): the project in short
- [Part 1, how to use](https://youtu.be/NWreRvFCK9o): from a fresh clone to a tree and a whole plot
- [Part 2, how to read the results](https://youtu.be/8VyHIa52xg8): verdicts, packages, Unity, structure metrics, scorecard

Project page with the 3D trees, the results and the reports: <https://javideus.github.io/orchard3d/> (built from `site/`).

## Repository

```
pipeline/    stages 0-5 and 7, validation, the run scripts (run_plot.sh, run_all.sh)
unity/       stage 6: orchard scene data for Unity, bark import, copying trees to a Quest
metrics/     stage 7 across trees: per-plot tables, twin check, allometry, figures
evaluation/  scorecard, quality metric, hand labels, photo check, pipeline variants
baselines/   PyTLidar / TreeQSM runners (the baseline) and the superseded hybrid
figures/     report figures and renders
tools/       development checks: regression, extraction recall, export of work/ for sharing
configs/     per-plot settings (only values that differ from the defaults)
reviews/     visual verdicts per plot (override the validator), crotch/scaffold and photo hand labels
docs/        method.md, evaluation.md, history.md; lab notebooks in docs/notes/
```

Each folder has a short README with its files and formats.

## Quick start

Requirements:

- **Python 3.12** with the packages in `requirements.txt` (optional extras for the baselines and the photo masks are listed there)
- **Blender 5.2 LTS** on `PATH` as `blender` (meshing runs headless)
- **PDAL 2.10** on `PATH` as `pdal` (ground filter in Stage 0)

```bash
git clone https://github.com/JavideuS/orchard3d.git && cd orchard3d
python -m venv .venv && source .venv/bin/activate     # or any environment you already use
pip install -r requirements.txt
```

The scripts use `python` from the active environment; set `PY=/path/to/python` to override.

### Where files go

The point clouds are not in the repository. The scripts read them from a **data folder**: `Dataset/` next to
the repository, or any folder named by `ORCHARD_DATA`. Everything the pipeline writes goes to `work/`,
`packages/` and `exports/` inside the repository (ignored by git).

```
Dataset/                       the data folder (or: export ORCHARD_DATA=/path/to/your/folder)
├── <PLOT>.laz                 a whole plot, e.g. MIR3.laz: input of run_plot.sh <PLOT>
└── trees_unzipped/trees/      single-tree clouds run by name, e.g. Tree_002.laz: run_all.sh Tree_002
orchard3d/                     this repository
├── work/<PLOT>/trees/<id>/    every file of one tree (cloud, skeleton, mesh 04_tree.glb, verdict)
├── packages/<PLOT>/           what the simulator loads (usable trees only)
└── exports/<PLOT>/            recoloured point clouds
```

A cloud must be a LAZ or LAS file in metres with RGB colour, z up. Photogrammetry clouds work as they come.

### Three ways to run

```bash
pipeline/run_all.sh path/to/mytree.laz     # 1. one tree from any single-tree cloud (about 1-3 min);
                                           #    outputs in work/given/trees/mytree/
pipeline/run_plot.sh MIR3                  # 2. a whole plot: finds the trees, then builds, checks and packages each
pipeline/run_all.sh MIR3_T51               # 3. one tree of a plot again, after step 2 has cut it out
```

A plot tree (`MIR3_T51`) has no cloud until `run_plot.sh MIR3` has cut it from the plot, so (3) only works
after (2). Open `04_tree.glb` in Blender or any glTF viewer to see the result.

## Results (Dec 20, 2026; all 286 trees)

Verdicts: 117 usable, 41 borderline, 82 young (whole but small), 46 rejected (too many scan gaps).
Our model against the baseline (PyTLidar, the Python port of TreeQSM) on the 46 trees that have both
models, all built from the same clean clouds. The photo F1 is the median over the 280 scored drone photos of four trees:

| | ours | PyTLidar | hybrid |
|---|---|---|---|
| cut limbs put back on the right limb, 0.2 / 0.5 / 1.0 m gap | **75 / 54 / 20%** | 20 / 3 / 5% | - |
| wood volume ~ trunk cross-section, R² | **0.73** | 0.65 | 0.66 |
| U-turns / loose pieces per tree | **0.5 / 0** | 10.0 / 33.7 | 6.2 / 0 |
| scan within 0.12 m of the model, joined to the tree | **93%** | 66% | 90% |
| point fit (PCC, 2 cm) | **70%** | 54% | 63% |
| photo silhouette F1 | 0.83 | **0.84** | 0.82 |

What the measures mean and where they favour us: `docs/evaluation.md`.

## Limitations

- Twigs the drone missed stay missing. Gaps longer than ~0.75 m cannot be decided from the scan
  (20% right at 1.0 m), and trees with too many gaps are rejected, not repaired.
- Nothing is checked against field measurements yet. The drone photos are the only independent check,
  on four trees.
- Thresholds were tuned on one species, against one reviewer's labels and visual verdicts.
- The simulator's cutting tool still splits by mesh pieces. Until it uses the per-vertex branch data, it
  over-cuts thick fused wood.

## History in short

| When | What |
|---|---|
| Nov 4 | v0.1: stages 0-6 end to end |
| Nov 11-24 | Stage 7 (branch order, metrics), crotch rule, hand labels, scaffold definition 2.1, gravity links; PyTLidar branches grafted onto our trunk (the hybrid) |
| Dec 7-8 | PyTLidar as the baseline, quality metric, classical limit, route links, the scorecard, pipe-model radii |
| Dec 7-16 | Photo check: our limb axes were 3-4 cm off the bark; Taubin smoothing, bark re-centring and median radius fixed it, and our model now beats PyTLidar and the hybrid on structure. The hybrid moved to `baselines/` (tag `hybrid-stage-2c`) |

The full story: `docs/history.md`.

## Running

```bash
pipeline/run_plot.sh MIR3          # Stage 0 + every tree + validation + packages + exports + check scenes
pipeline/run_plot.sh given         # the hand-cut reference trees
pipeline/run_all.sh MIR3_T51 Tree_002    # single trees: stages 1-3, validation, stage 7, mesh check
```

The run is resumable: only trees whose input changed are rebuilt. Logs go to `work/<PLOT>/logs/`.

| Variable | Effect |
|---|---|
| `REDO=1` | rebuild every tree |
| `FROM=<n>` | start at step n (e.g. `FROM=3` only revalidates and repackages) |
| `DEBUG=1` | keep debug output: skeleton PNGs, `03_tree.blend`, preview renders (~5 MB per tree) |

**A variant** (other options for stages 2 / 2b, side by side with the main run, without touching it):

```bash
python evaluation/variant.py make <name> --s2 "<02_skeleton args>" --s2b "<02b_clean_skeleton args>" --note "why"
python evaluation/variant.py run <name>         # stages 2-7 on every tree, in work/variants/<name>/
ORCHARD_WORK=work/variants/<name> python evaluation/scorecard.py score --all    # any script, on the variant
```

Module constants go in the variant's `options.json` under `"constants": {"<pipeline module>": {NAME: value}}`;
a module name that does not exist in `pipeline/` stops the run. A variant's clouds are linked from `work/`.

## Outputs

| Where | What |
|---|---|
| `work/<PLOT>/trees/<Tree_ID>/` | every intermediate file of one tree (layout in `pipeline/pipeline_paths.py`) |
| `packages/<PLOT>/TreePackages/` | what the simulator's runtime loader reads |
| `exports/<PLOT>/` | recoloured point clouds with their own README |
| `work/metrics/` | metrics of all trees (`qsm_all.csv`), scorecard, quality metric, summary tables and figures |

None of these are tracked by git. Every pipeline stage is deterministic:
`tools/regression_check.py snapshot|compare` checks that a code change left the outputs byte-identical.

## Handover

**Environment.**
- The pipeline needs Python 3.12 with `requirements.txt`, Blender 5.2 and PDAL 2.10.
- PyTLidar (baseline) pins numba, so it may need its own environment: set `PYTLIDAR_PY` to that Python.
- The SAM 2 photo masks need torch + transformers (`SAM_PY`) and the SAM 2.1 base-plus weights in
  `work/models/`.

**Data** (not in the repo), expected next to it:

```
code/
├── orchard3d/                  this repo
├── Dataset/                    MIR1.laz, MIR2.laz, MIR3.laz; trees_unzipped/trees/Tree_NNN.laz (6 hand-cut trees)
├── DJI_202602251123_005/       287 drone photos of four MIR3 trees (photo check only)
└── My_VR_tree/                 Unity project (only for the orchard scenes, stage 6)
```

**Not included:**
- TreeQSM (GPLv3);
- the point clouds and the photos;
- the SAM weights;
- `work/` and every output (rebuild them with the run scripts; `tools/export_work.py` makes a lean copy to
  hand over).

**Where to start.**
1. Read `docs/method.md`, then `docs/evaluation.md`; `docs/workflows.md` says which script does which job.
2. Run one plot.
3. To change a stage, make a variant, judge it on the scorecard (`evaluation/README.md`), and check with
   `tools/regression_check.py` that the main run only changes where intended.

**Open items** (also in `docs/evaluation.md`):
- field measurements;
- a second rater for the labels;
- generative completion of the wood the scan misses past the classical limit;
- the simulator's cutting tool.

## License

- **Code:** MIT (`LICENSE`).
- **Reports, figures, project page and videos** (`site/`, `docs/img/`): CC BY 4.0, free to reuse with credit.
- **Not included and not covered:** the point clouds, the drone photos and the Unity simulator project.

Project page: `site/` (published by `.github/workflows/pages.yml`; `site/update_assets.py` refreshes the
models and reports it serves).
