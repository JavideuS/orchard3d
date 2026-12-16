# metrics/: tree structure metrics across plots

Per-tree metrics are computed by `pipeline/06_qsm.py` (stage 6, report stage 7). This folder
collects them across trees and analyses them.

```bash
# per tree (also part of pipeline/run_all.sh)
for d in work/*/trees/*/; do python pipeline/06_qsm.py "$d"; done
python metrics/collect.py      # -> work/<PLOT>/qsm_<PLOT>.csv, work/metrics/qsm_all.csv
python metrics/analyze.py      # -> work/metrics/summary.md, tables and figures
blender -b --factory-startup --python figures/render_order.py -- work/given/trees/Tree_002   # 3D figure
```

## Per tree (`work/.../trees/<id>/`)

| File | Content |
|---|---|
| `06_qsm_graph.json` | Nodes with branch order, branches of the order rule (parent, length, base radius, attach height, scaffold flag), scaffolds, length per order |
| `06_qsm_tree.json` | One row of metrics (units in the names), the trust classes and the parameters used |
| `06_qsm_cylinders.csv` | One row per skeleton edge: both ends, length, radii, frustum volume, order |
| `06_qsm_order.png` | With `--plot`: side and top views over the cloud, coloured by order |

## Metrics and how far to trust them

| Metric | Source | Trust |
|---|---|---|
| `height_m`, `crown_*` (max and perpendicular diameter, projected area, hull volume, depth) | Point cloud; crown = points above the crotch | Good, no modelling. Height is from z = 0: the terrain model for extracted trees, the lowest point for the hand-cut ones (about 0.25 m apart) |
| `tcsa_cm2`, `trunk_diameter_equiv_cm` at 0.3 m | Trunk outline (24 directions, shoelace area); `tcsa_source = skeleton_circle` where stage 2 has no outline (sparse scans, mostly MIR2) | Good where `outline`; the circle agrees with the outline to a median ratio of 0.94 (IQR 0.72–1.05) |
| `crotch_height_m` | First major fork: two children each with ≥ 10% of the branch length | Good |
| `n_scaffolds`, `scaffold_*` (angle from vertical, azimuth from grid north, base diameter, share) | Order rule; direction over the first 30 cm after the crotch zone | Good: identical counts on the 6 twin pairs |
| `total_branch_length_m`, `length_order*`, `n_branches_order*`, `max_order` | Skeleton | Lower bound: twigs missing from the scan are missing here |
| `volume_*` | Frustum per edge; trunk below the outline top from the outline | Thick wood fitted; thin wood (< 12 mm) modelled but only ~1% of volume (`volume_thin_wood_l`) |
| `branching_angle_order2_median_deg`, `pipe_ratio_*` | Skeleton forks above the crotch zone | Diagnostic only |
| `base_x/y/z`, `crs` | Base node + offset in `metadata.json` | Good |
| `verdict`, `far_share`, `fragments`, `wood_m` | `validation.json` | Filter with these |

## Analysis (`work/metrics/`)

- `summary.md` / `summary_by_plot.csv`: median and IQR per plot, usable trees.
- `twins.csv`: each hand-cut tree against its extracted twin (repeatability of extraction, not accuracy).
- `allometry.csv`, `fig_allometry.png`: branch length and wood volume against TCSA, robust (Theil–Sen) power-law fit on usable trees; usable trees more than 2 robust sd away are listed for checking.
- `fig_distributions.png`, `fig_orders.png`, `fig_map_<PLOT>.png`: per-plot distributions, share of length and volume per order, crowns to scale on the plot.
