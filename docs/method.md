# Method

From a plot scan to one tree model per tree. Each step lives in one script in `pipeline/`; every script's
docstring has the details, parameters and where each threshold came from. This page is the overview.

**Input.** Drone photogrammetry of leafless pistachio plots (Metashape, LAZ with RGB, UTM 30N): sparse,
mostly seen from above and one side, noisy, with gaps along thin limbs.

## Stages

| Stage | Script | In short |
|---|---|---|
| 0 Extract | `00_extract_trees.py` | Ground filter (PDAL CSF) and terrain model; trunks = narrow clusters 0.3-0.8 m above ground; crown pieces attached to their trunk; a shape test rejects roofs, cars, poles. Tree ids stay stable between runs |
| 1 Clean | `01_prepare.py` | Trunk base to the origin, outliers and soil removed, then exact duplicate points |
| 2 Skeleton | `02_skeleton.py` | Level-set skeleton (below) |
| 2b Clean skeleton | `02b_clean_skeleton.py` | False links, stubs, branches, radii, trunk outline (below) |
| 4 Validate | `validate_trees.py` | Verdict per tree (below); `reviews/<PLOT>.json` overrides it |
| 3 Mesh | `03_mesh_blender.py` | Closed wood surface (spheres + cylinders fused by voxel remesh), twig tubes, scan colour; every vertex stores branch id, depth, distance along the branch and radius, so a cut in VR knows what falls |
| 5 Package | `04_package.py`, `make_lods.py`, `05_export_clouds.py` | Simulator packages, lighter versions for scenery, recoloured clouds |
| 6 Orchard | `unity/` | Unity scene per plot (terrain, ground photo, trees at their positions) |
| 7 Structure | `06_qsm.py` | Branch order, crotch, scaffolds, cylinder table, per-tree metrics (`metrics/README.md`) |

Stage numbers follow the README's diagram; the script numbers are older (`06_qsm.py` is stage 7).

## Stage 2: the skeleton

1. **Graph and gaps.** A k-nearest-neighbour graph over a 2.5 cm working cloud. The scan breaks thin limbs
   into pieces, which have to be joined:
   - **route links:** a limb piece joins where its whole route from the base is shortest (wood plus a
     penalty per metre of gap), not at its nearest point;
   - crumbs are chained along the branch direction;
   - **gravity links:** a part reached from above through a gap is linked to wood below it instead.
2. **Level sets.** Geodesic distance from the trunk base. The graph is cut into 4 cm slices and each
   slice is split into connected clusters. One node per cluster centre, so a hollow ring of bark
   points gives the branch axis. The parent of a cluster is where its shortest path comes from.
3. **Smoothing.** One non-shrinking Taubin pass. Laplacian smoothing, used until Dec 16, cut corners at
   bends and forks.
4. **Radius.** A circle fitted to the bark points across the branch where the ring is resolved; else
   the median distance to the axis.

## Stage 2b: cleaning, branches, radii

1. **False links.** A segment of 12 cm or more with under 50% scan support is a false link, and its
   subtree goes if it is short. Exception: the piece is kept when its scan-free run is within the
   scan's own link distance and the join is plausible (no turn back over 90°, not thicker than its
   parent, not hanging). Parallel duplicates and basal stubs are removed.
2. **Branches.** At each fork the child with the longest subtree continues the branch.
3. **Bark re-centring** (since Dec 16). Each node moves across its branch until its bark points lie one
   radius away; the moves are averaged along the wood. Then the radius is measured again (median
   distance), twice. This fixed limb axes that sat 3-4 cm off the bark.
4. **Radii.** Smoothed along each branch, never thickening towards the tip, capped at the parent's
   radius. Below 2 cm the scan only shows its own blur, so the radius follows the pipe model:
   radius ~ growth length^0.37, fitted on the tree's own thick wood, never thicker than measured.
5. **Trunk.** The trunk's outline (24 directions per level) up to the crotch; resampling keeps forks and
   tips.

## Stage 7: crotch and scaffolds

- **Crotch** (`crotch_rule.py`): where the trunk ends. Found where the cloud's slices start widening
  above the trunk's own width. If that widening lies far below the skeleton's first major fork, it is
  a false split of a sparse scan, and the fork minus 0.1 m is used. Tuned on the hand labels
  (`evaluation/eval_labels.py --tune`).
- **Scaffolds:** the primary limbs off the main path up to just above the fork, each carrying at least
  10% of the tree's branch length.
- **Order:** at every fork the child carrying the most wood keeps the order, the others get order + 1.

## The validator

Continuity decides, not point count. A tree whose cloud breaks into a main piece plus far fragments is
rejected: no linking rule turns that into a good tree. The thresholds:

| Measure | Usable | Borderline | Out |
|---|---|---|---|
| `far_share` (points in fragments farther than 15% of the tree height, at least 0.6 m, from the main piece) | ≤ 0.15 | 0.15-0.22 | > 0.22: reject |
| `wood_m` (skeleton length) | ≥ 21.4 m | 16.7-21.4 m | < 16.7 m: young (whole but small, kept as scenery) |
| flying mesh pieces (share of triangles) | ≤ 1% | > 1% | |

The limits sit between the visual checks of 29 trees (passed ≤ 0.137, bad ≥ 0.239). The wood limits
were scaled by 1.336 on Dec 16 for the longer skeletons. Hanging wood is reported but never decides.
Visual verdicts in `reviews/` override the rule.

## What the method does not do

- **Missing wood stays missing.** Twigs the drone missed are not invented, and gaps longer than ~0.75 m
  are beyond what the scan can decide (`docs/notes/classical_limit_summary.md`): a learned prior or more
  data is needed there.
- **One species, one reviewer.** Thresholds were tuned on pistachio, against one person's labels.
- **No field data.** Nothing is checked against field measurements yet. The drone photos are the only
  independent check, on four trees.
