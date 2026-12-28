# Workflows: which script for which job

Every script in the repo appears in one of these jobs, or is a library another script imports. Commands
run from the repo root, in the environment of `requirements.txt`. The folder READMEs list every option.

## 1. Build the trees of a plot

```bash
pipeline/run_plot.sh MIR3                 # stage 0, every tree, validation, packages, exports, check scenes
```

- **A new plot:** put `<PLOT>.laz` in the data folder (`../Dataset/`, or the folder `ORCHARD_DATA` names). If stage 0 misses or merges trunks, set overrides in
  `configs/<PLOT>.json` (`configs/README.md`).
- **Check the verdicts by eye:** open `work/<PLOT>/check_by_verdict.blend`, or the Unity check scene.
  Write your verdicts in `reviews/<PLOT>.json`, then `FROM=3 pipeline/run_plot.sh <PLOT>`.
- **Stage 0 against the hand-cut trees** (MIR3 only): `python tools/check_extraction.py MIR3`.

## 2. Tree metrics for a plot or all plots

Stage 7 runs inside `run_all.sh`; the tables come after:

```bash
python metrics/collect.py                 # -> work/<PLOT>/qsm_<PLOT>.csv, work/metrics/qsm_all.csv
python metrics/analyze.py                 # -> work/metrics/summary.md, allometry, figures
```

What each metric means and how far to trust it: `metrics/README.md`.

## 3. Change a stage and find out whether it is better

Never on the main run first. Make a variant, judge it, then adopt it.

```bash
python evaluation/variant.py make try1 --s2 "<02_skeleton options>" --s2b "<02b options>" --note "why"
python evaluation/variant.py run try1                         # every tree, in work/variants/try1/
export ORCHARD_WORK=work/variants/try1
python evaluation/scorecard.py cuts && python evaluation/scorecard.py score --all && python evaluation/scorecard.py report
python evaluation/eval_labels.py                              # crotch and scaffold counts against the labels
python evaluation/photo_compare.py ../DJI_202602251123_005    # the four photo trees
unset ORCHARD_WORK
```

Compare the variant's `work/variants/try1/metrics/scorecard/scorecard.md` with the main one in
`work/metrics/scorecard/`. Then:
- **Adopt it:** make its options the defaults in the stage scripts and rerun every plot (`REDO=1`).
- **Drop it:** delete `work/variants/try1/`.

New stage options need an argument in the stage script. New constants can be set without code, in the
variant's `options.json` (`README.md`, "Running").

## 4. Change code that should not change any output (refactor, speed-up)

```bash
python tools/regression_check.py snapshot --dir backups/regression/before MIR3_T51 MIR2_T040 Tree_002
# change the code, then rerun those trees:
pipeline/run_all.sh MIR3_T51 MIR2_T040 Tree_002
python tools/regression_check.py compare --dir backups/regression/before MIR3_T51 MIR2_T040 Tree_002
```

## 5. Label more trees (crotch and scaffolds)

```bash
python evaluation/label_crotch.py --plots MIR2 --n 20     # local page; read the definition in reviews/README.md first
python evaluation/eval_labels.py --recompute              # score the rules; --tune refits the crotch rule
```

`python evaluation/scaffold_gallery.py` draws the trees where the scaffold count and the label disagree.

`--tune` prints new parameters for `pipeline/crotch_rule.py`. Change them only if the leave-one-plot-out
error improves.

## 6. Rebuild the baseline (after the clouds changed)

```bash
python baselines/treeqsm/export_clouds.py --trees <ids>             # -> work/treeqsm/<id>/points.txt
$PYTLIDAR_PY baselines/treeqsm/run_pytlidar.py --trees <ids>         # -> work/pytlidar/<id>/
python baselines/hybrid/hybrid.py --trees <ids> --no-render          # only if the hybrid column is still wanted
```

Then rerun the scorecard (job 3, on the main run).

## 7. Photo check of new drone photos

```bash
P=../<photo folder>
python evaluation/photo_trees.py $P --plot MIR3           # which tree each photo shows (EXIF pose)
python evaluation/photo_pose.py $P --plot MIR3            # refine the camera angles against the scan
python evaluation/photo_segment.py $P                     # tree masks from ground parallax
$SAM_PY evaluation/photo_sam.py $P                        # cleaned masks (SAM 2 weights in work/models/)
python evaluation/photo_compare.py $P --trees <ids>       # every model against the photos
python evaluation/photo_model.py $P --trees <ids> --gif   # the 3D model (04_tree.glb) rendered over the same photos
```

`evaluation/photo_label.py` checks the masks against hand clicks; it is only needed if the masking
changes.

## 8. Trees into the simulator

```bash
pipeline/run_plot.sh MIR3                                 # packages/MIR3/TreePackages/ (usable trees)
python unity/ground_ortho.py MIR3                         # once per plot: ground photo for the terrain
python unity/unity_environment.py MIR3 --build            # orchard scene in the Unity project
unity/quest_trees.sh push                                 # copy trees onto a Quest headset
```

Once per Unity project: `python unity/make_ambience.py` (orchard sounds) and
`python unity/import_bark.py <texture folder> --name <Name>` (a bark material).

## 9. Figures

| Figure | Command |
|---|---|
| Report figures (stages, extraction, crotch, validation) | `python figures/report_figures.py <out_dir>` |
| Qualitative rows: input, skeleton, QSM, distance to the QSM | `python figures/qualitative_figures.py --trees MIR1_T08 MIR2_T133 MIR3_T59` |
| One tree in 3D: cloud, skeleton, hanging wood | `blender -b --factory-startup --python figures/render_scene.py -- out.png MIR3_T51 --model` |
| One tree coloured by branch order | `blender -b --factory-startup --python figures/render_order.py -- <tree_dir>` |
| The scorecard and photo figures | written by `scorecard.py report` and `photo_compare.py` |

## 10. Hand over data

`python tools/export_work.py --dry-run`, then without `--dry-run`. This makes a lean zip of `work/` per
plot, without the files the pipeline rebuilds.

Field sheets for ground-truth measurements: `python evaluation/ground_truth_sheet.py <tree> [<tree> ...]`
(`work/ground_truth/<tree>/sheet.pdf` for the field team; `model_values.json` stays with us, so the
measurement is blind).
