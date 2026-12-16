# Quality metric: how much the pipeline improves on the raw cloud and on TreeQSM

Status: **draft v0 (Nov 25, 2026); first run on the 6 comparison trees Nov 26 with `evaluation/quality_metric.py` (see "First run" at the end: definitions changed there take precedence). Classical limit defined and measured Dec 7: section "Classical limit: definition and tests". Metric v1 (U-turns, long bridges no longer faults) Dec 8. Route links are the stage 2 default since Dec 8 ("Route links adopted").** Asked for by Joao at the Nov 25 meeting:
define a metric, with written rules and a stated calculation,
that shows how much the pipeline improves over the raw point cloud and over TreeQSM. It goes into the
report and, through it, the paper. A second goal from the same meeting: use it to state **where the
deterministic (rule-based) pipeline stops working**, past which learned/generative methods are
reasonable.

## Why connectivity alone is not enough

Any method that joins everything into one piece scores 100% on connectivity, even if it ignores the
scan or invents wood. Some connections are wrong (a limb attached upside down through a scan gap,
a 1 m bridge across empty space). So the metric has to score, on the same scan, four things together:

1. **Fidelity**: does the model follow the scan points?
2. **Continuity**: is the scanned wood joined into one tree?
3. **Plausibility**: are the joins ones a real tree could have?
4. **Fate of the scanned wood**: what happened to each piece of the scan: kept and joined properly,
   kept but joined badly, left loose, or dropped?

## What already exists (reuse, don't rewrite)

| Quantity | Where | Notes |
|---|---|---|
| Point support of a model segment (share of 1 cm samples along the axis with a scan point within radius + 1.5 cm) | `baselines/treeqsm/twig_check.py: support()` | length-weighted mean = `support`; length with support < 0.5 = `unsupported_len_m` |
| Share of scan points within 2 cm of the model surface | `twig_check.py: explained()` | = `cloud_explained` |
| Both, for ours / PyTLidar smoothed / hybrid, 46 trees (Dec 7) | `baselines/hybrid/hybrid.py: measures()` -> `work/hybrid/hybrid_summary.csv` | |
| Raw-cloud fragments (points linked within `LINK_M` = 0.12 m on `01_voxel40mm.ply`), `main_share`, `far_share`, gaps | `pipeline/validate_trees.py` -> `validation.json` | |
| Hanging wood (part > 0.5 m below its attachment, >= 3% of the wood, mostly below it) | `validate_trees.hanging()`, same rule in `evaluation/hanging_figs.py`, `figures/render_scene.py` | `hanging_share` |
| Mesh flying pieces (nothing within 20 mm) | `pipeline/check_mesh.py` -> `03_mesh_check.json` | |
| TreeQSM cylinders -> node graph | `baselines/treeqsm/compare.py: treeqsm_skeleton()` | MATLAB TreeQSM output only for the 6 comparison trees (`work/treeqsm/<tree>/treeqsm_cylinders.csv`; the ~50 other folders hold only `points.txt`); PyTLidar on 43 trees (`work/pytlidar/`). Not usable for B: it hangs every cylinder from its parent's end and second roots from the base, so loose pieces disappear |
| Our order rule on any graph | `pipeline/06_qsm.py: label()` | |

The 6 comparison trees (two per plot): MIR1_T07, MIR1_T08, MIR2_T086, MIR2_T133, MIR3_T48, MIR3_T59
(`twig_check.DEFAULT_TREES`).

## Metric v0

### Inputs, all on the same cleaned cloud (`01_clean.ply`)

| Representation | Wood | How pieces are formed |
|---|---|---|
| **Raw cloud** (baseline 0) | the points themselves | points linked within `LINK_M` |
| **TreeQSM** (MATLAB, raw output; baseline 1) | cylinders | parent links that actually touch (gap <= `JOIN_TOL`) |
| PyTLidar smoothed (optional) | smoothed segments | same |
| **Ours** (stage 2 skeleton + radii, i.e. 06 graph) | segments | same |
| Hybrid (optional) | segments | same |

All model quantities are computed on line segments with radii (a, b, r), as `twig_check` does, so
every method goes through the same code.

### A. Fidelity (does it follow the scan?)

- **A1 Coverage** = share of scan points within `SURF_TOL` (2 cm) of the model surface.
  Raw cloud: 1 by definition.
- **A2 Support** = length-weighted point support. **Invented wood** = 1 - A2, also reported in metres.
  Raw cloud: 1.

### B. Continuity (is it one tree?)

- **B1 Connected coverage** = share of scan points within `SURF_TOL` of wood that is connected to
  the trunk base. Raw cloud: `main_share` (share of points in the piece containing the base).
- **B2 Loose wood** = number of pieces not connected to the base, and their length.

### C. Plausibility (are the joins real?)

A **bridge** is a run of model segments with support < 0.5 (no points along it). Every bridge is
checked; one that fails any check is **implausible**, and everything hanging from it counts as
implausibly joined:

- **C1 Hanging**: the part beyond the bridge hangs (existing rule). `hanging_share` reported as is.
- **C2 Long bridge**: bridge length > `BRIDGE_MAX` (start: 0.5 m, the longest gap the gravity
  links bridge; the remaining hanging gaps have a median of ~0.9 m). **v1 (Dec 8): counted, no longer
  implausible** (`LONG_IS_FAULT = False`): the limit is the current rule's own reach, and the visual check
  preferred long joins to the right limb. See "Metric v1: shape checks".
- **C3 Kink**: the bridge turns more than `KINK_MAX` (start: 90°) from the direction of the wood
  before it (real limbs don't fold back).
- **C4 Radius inversion**: the radius grows away from the trunk by more than 20% across the join
  (pipe-model / da Vinci rule; reported on all wood as well, as a realism measure).
- **C5 U-turn** (v1, Dec 8; on all wood, not only bridges): the wood turns back on itself, more than
  135° between the direction 0.2 m (or 0.5 m) before a node and 0.2 m (0.5 m) after it
  (`pipeline/shape_checks.py`). Everything beyond the U-turn counts as joined badly, as for hanging parts.

### D. Fate of the scanned wood (kept, joined, dropped)

Split the scan into the raw-cloud fragments (validator linking). Give each scan point one fate,
summing to 100%:

| Fate | Meaning |
|---|---|
| **joined well** | explained (A1) by wood connected to the base (B1) through no implausible bridge (C) |
| joined badly | explained by connected wood, but reached through an implausible bridge (hanging, long, kinked) |
| loose | explained by wood not connected to the base (TreeQSM's loose sticks) |
| dropped | not explained by any wood |

Reported per tree and per plot, as a stacked bar per method (raw | TreeQSM | ours | hybrid). The raw
cloud's bar is `main_share` joined well and the rest loose (its fragments are neither joined nor
dropped).

### Headline number

**Plausibly connected coverage (PCC) = share of scan points that are "joined well".** It rises only
when real scanned wood is followed *and* joined to the tree in a plausible way: joining without
following points doesn't raise it, following points with loose pieces doesn't, and implausible joins
are excluded. It is always shown **next to invented wood (1 - A2)**, so a method cannot buy PCC with
made-up wood unnoticed.

**Improvement is reported in percentage points**, e.g. "PCC: raw 32% -> TreeQSM X% -> ours Y%
(+Z pp)", per plot median and on the 6 comparison trees. Relative % is avoided because it blows up on
the sparse trees, where the raw baseline is small.

### The deterministic limit, measured

What the rules cannot reach is visible in the fate table: points left **dropped** or **joined badly**
because their fragment is more than `BRIDGE_MAX` from the tree. Report, per plot:
- the share of scan points in fragments farther than `BRIDGE_MAX` (the ceiling no rule can pass), and
- how much of the remaining gap each method closes.

That turns "rules are enough up to ~0.5 m gaps; past that, a generative model" into a number per plot
(expected: small on MIR1, large on sparse MIR2).

## Parameters to settle (defaults and where they come from)

| Name | Default | Source |
|---|---|---|
| `SURF_TOL` | 0.02 m | `twig_check.explained` (already used in the review numbers) |
| support tolerance | radius + 0.015 m | `twig_check.TOL` |
| `LINK_M` (raw fragments) | 0.12 m | validator, = 3 x 40 mm voxel |
| `JOIN_TOL` (model pieces touch) | 0.02 m | `check_mesh.GAP_MM` |
| `BRIDGE_MAX` | 0.5 m | `02_skeleton.GRAV_GAP_M` (longest gap the gravity links bridge) |
| `KINK_MAX` | 90° | to justify (look at the distribution on dense MIR1 trees, where joins are mostly real) |
| radius inversion | +20% | to justify the same way |

Open choices: points vs length as the unit for B and D (points proposed: the scan is the common
ground, and it does not reward long invented wood); raw MATLAB TreeQSM vs smoothed PyTLidar as the
baseline (settled Dec 7: raw PyTLidar, see First run); whether the raw cloud's fragments are taken
on `01_clean.ply` or `01_voxel40mm.ply` (the validator uses the voxel cloud).

## Checking the metric itself

1. **Against my verdicts:** PCC should separate usable / borderline / reject (`reviews/MIR2.json`, `MIR3.json`;
   MIR1 was checked by eye on Oct 28, not recorded here; `validation.json` holds the verdicts) at least as well as `far_share` does.
2. **Degradation:** thin the cloud (keep 50%, 25%, 10%) and hide one side; PCC should fall
   smoothly, not jump. This is also the degradation-test todo.
3. **By eye:** a fate-coloured render per method for 3 trees (dense MIR1_T08, sparse MIR2_T133,
   hanging MIR2_T181) with `figures/render_scene.py`: scan points coloured by fate.
4. **Limits stated:** everything is measured against the scan, not the real tree. It shows
   consistency with the data and plausibility, not truth; sizes (diameters, crotch) wait for the
   December field data.

## Plan

1. `evaluation/quality_metric.py --trees ... | --plot ... | --all` computing A-D for every representation
   available for a tree; writes `work/metrics/quality/<tree>.json` and a summary CSV (one row per
   tree x method).
2. Run on the 6 trees, look at the numbers and the fate renders, fix the parameters.
3. Run on all trees with TreeQSM (~50) and on all 286 for ours.
4. Report section: definitions (this file, rewritten as prose), one table (per plot medians), the
   fate stacked bars, and the deterministic-limit paragraph.

## First run (Nov 26, 6 comparison trees)

`python evaluation/quality_metric.py --fig` (17 s) -> `work/metrics/quality/<tree>.json`,
`summary_comparison6.csv`, fate figures in `work/metrics/quality/figs/`. Methods: raw, treeqsm (MATLAB),
pytlidar (raw cylinders), pytlidar_smooth, ours, hybrid. A1 and A2 match `twig_check.explained` /
`support` exactly (same samples, same rule).

### Changes to v0, and why

- **Draft vs code.** The validator's `main_share` is the *largest* piece and its pieces come from 10
  nearest neighbours with edges <= `LINK_M` (not every point within `LINK_M`). The tool takes the piece
  holding the lowest points as the base (it is the largest on all 6 trees, recorded as
  `base_is_largest_piece`). Fragments are computed on `01_voxel40mm.ply`, as the validator does, and
  each clean point takes its nearest voxel point's fragment (settles that open choice: on the dense
  clean cloud the 10 neighbours never reach across a gap).
- **Model pieces (cylinders):** two cylinders touch when their *surfaces* come within `JOIN_TOL` at the
  child's start (distance to the parent axis minus both radii). Without the child's radius, a 4-5 cm
  offset between two trunk cylinders at 0.2-0.9 m cut the whole crown off (MIR1_T08: 1 m of 140 m
  connected).
- **Bridges are measured on the 1 cm support samples**, not on whole segments: a bridge = a stretch of
  model with no scan point within r + 1.5 cm, longer than `LINK_M` (a gap the raw cloud does not link),
  followed across segment ends. With per-segment support, one segment at 67% support (a few points at
  its end) split a 0.52 m gap into two short runs that passed C2 (ours, MIR3_T59). TreeQSM cylinders are
  up to 0.7 m long, so segment support is too coarse for them anyway.
- **C1 hanging** marks every hanging part as joined badly, not only parts beyond a detected bridge
  (a hanging limb is reached through a gap even when its link passes near a few points).
- **Far = not reachable from the base piece in hops <= `BRIDGE_MAX`** (single linkage on the voxel
  cloud), not "gap to the base piece > `BRIDGE_MAX`": a fragment 0.2 m from a near fragment is reachable
  by rules that bridge one gap at a time.
- **PCC against the raw cloud is split:** `gain_pp` = scan points outside the raw base piece that the
  model joins well; `loss_pp` = base-piece points it does not follow or joins badly;
  PCC - PCC_raw = gain - loss.

### Decisions (Dec 7)

- **Baseline = PyTLidar (raw cylinders), not MATLAB TreeQSM.** It is the Python port of TreeQSM, it
  runs in our environment, and it exists for 43 trees (MATLAB: 6). MATLAB TreeQSM is dropped from the
  comparison (`--methods treeqsm` still computes it).
- **Against the raw cloud, report what each method gains and what it loses** (`gain_pp`, `loss_pp`),
  not a single net improvement: fairer, since the raw cloud covers every point by definition.
  `LINK_M` stays 0.12 m (the scale stage 2 builds its graph at).

### Numbers (6 comparison trees)

| Tree | PCC raw | PyTLidar | ours | hybrid | gain / loss vs raw (pp): PyTLidar | ours | hybrid |
|---|---|---|---|---|---|---|---|
| MIR1_T07 | 100 | 87 | 57 | 87 | +0 / -13 | +0 / -43 | +0 / -13 |
| MIR1_T08 | 91 | 50 | 60 | 81 | +2 / -43 | +5 / -35 | +7 / -17 |
| MIR2_T086 | 76 | 56 | 31 | 58 | +12 / -33 | +6 / -51 | +11 / -29 |
| MIR2_T133 | 67 | 50 | 39 | 62 | +4 / -22 | +6 / -35 | +16 / -22 |
| MIR3_T48 | 85 | 72 | 62 | 70 | +3 / -16 | +8 / -32 | +11 / -26 |
| MIR3_T59 | 81 | 61 | 34 | 40 | +1 / -21 | +3 / -50 | +6 / -47 |

Median PCC: raw 83, PyTLidar 58, ours 48, hybrid 66. PyTLidar leaves 18% of the scan loose (median), ours
and the hybrid none; ours drops 48% of the scan (PyTLidar 17%, hybrid 33%); invented wood 25-38% for all.

### Why ours drops so much (diagnosis, Dec 7)

Points ours misses, as a share of the scan: 23-46% lie in the crown 2-10 cm outside our surface (median
offset 4 cm from branches of radius ~2.5 cm); only 1-13% are more than 10 cm from any of our wood (twigs
we do not model, mostly MIR2; PyTLidar covers 50-89% of those). Per crown segment, the scan points sit at
a median 1.7-2.4 x our radius from our axis and mostly on one side of it (one-sidedness 0.54-0.67 vs
0.39-0.57 for PyTLidar): **our crown axes are off the centre of the points**, because stage 2 places them
at slice centroids of a branch the drone sees from one side. PyTLidar fits cylinders to the points, so
its surface lies on them. The hybrid replaces our crown with PyTLidar's, which is why it closes most of
the gap. Caveat: covering the points is not the same as being right; photogrammetric branches are
blurred and a cylinder fitted to them may be too thick. Only field data can settle radii.

MIR3_T59 is the exception: 42% of its scan lies below its crotch (2.84 m on a 4.8 m tree, 22.5 cm trunk;
not hand-labelled), 25% of it more than 2 cm *inside* our wood. The trunk label most likely runs up
through merged limbs, and the hybrid keeps our wood below the crotch, so it inherits the error. Check
by eye.

### What it says

1. **No model beats the raw cloud on PCC as defined.** At `LINK_M` = 0.12 m the raw base piece
   already holds 67-100% of the scan, and every model leaves 15-55% of the points more than 2 cm from
   its surface. The models gain 0-16 pp (fragments they join) and lose 11-51 pp (points they do not
   follow). The raw baseline also depends strongly on `LINK_M`: base share at 0.05 / 0.06 / 0.08 /
   0.12 m is 0.00 / 0.31 / 0.50 / 0.63 on MIR2_T133 and 0.34 / 0.37 / 0.65 / 0.84 on MIR1_T08.
   Decided Dec 7: keep `LINK_M` = 0.12 and report gain and loss separately.
2. **Ours is limited by coverage, not by connections.** Ours has no loose wood and little joined
   badly, but drops the most: crown axes off the centre of the points (see the diagnosis above). The
   hybrid is above ours on all 6 trees (+6 to +30 pp). Against PyTLidar it is level or better on 4 of
   6 (MIR1_T08 +31, MIR2_T133 +12: PyTLidar leaves whole limbs loose) and worse on MIR3_T59 (-21, our
   trunk/crotch there).
3. **Deterministic limit:** on these 6 usable trees almost nothing is far (0-4.4% of points, MIR3_T59);
   ours and the hybrid join none of it well, as `BRIDGE_MAX` implies. The limit has to be measured on
   the borderline / reject trees (step 3 of the plan).
4. **Parameters:** bridges have a median length of 0.20 m (90%: 0.49, 99%: 0.91). Bridge angle > 90°:
   8% of bridges on MIR1, 10% MIR3, 15% MIR2 (MIR1 95th percentile 97°): 90° is near the top of the dense
   trees' range; look at the flagged MIR1 bridges before fixing it. Radius inversion > 1.2 is rare
   (0.3-2.6% of bridges): keep it.

## Deterministic limit: first numbers (Dec 7, all 286 trees)

`python evaluation/quality_metric.py --all` (45 s) -> `work/metrics/quality/summary.csv`. New: per tree, the
**reach curve** = share of the scan reachable from the base piece when gaps up to h can be bridged
(`reach_<h>`; per point the minimax hop through the scan, `reach_hop()`).

- **Hard ceiling is small.** Points not reachable in hops <= 0.5 m: MIR1 and MIR3 ~0, MIR2 3.6% of all
  points (26 of 202 trees > 5%, 8 > 20%). Even reject trees reach 99% at 0.5 m (median). A crown is
  dense enough that some branch is always within 0.5 m, so "gaps longer than the gravity links bridge"
  does not show up as unreachable points.
- **The limit is wrong routes.** Share of the scan that needs a hop > 0.12 m (voxel-scale
  fragmentation): median 9% MIR1, 27% MIR2, 13% MIR3; 61% on reject trees. Ours' share joined badly
  rises with it: 0.1% (median) when < 10% of the scan is fragmented, 2-3% at 20-50%, 10% past 50%
  (54 trees, mostly MIR2 rejects); points dropped 41% -> 56%. Hanging > 5% of the wood: 35 MIR2 and 12
  MIR3 trees, none on MIR1.
- **Not measurable on the scan:** wood with no points at all (every metric here is against the
  scan). Needs the controlled gap test (hide a stretch of a limb on a dense tree, sweep its length).

## Showcase trees (Dec 7): scan metric next to the photo check

The report's showcase trees are the four photo-orbit trees (`pipeline_paths.SHOWCASE_TREES`). PyTLidar
and the hybrid were run on T16 / T51 / T56 for this (PyTLidar now on 46 trees);
`quality_metric.py --trees MIR3_T51 MIR3_T16 MIR3_T56 MIR3_T11` -> `summary_trees.csv`, rows merged into
`summary.csv` (previous copy in `archive/summary_2026-12-07_before_showcase_models.csv`).

| Tree | PCC ours / PyTLidar / hybrid | Coverage (A1) ours / PyTLidar / hybrid | Invented share ours / PyTLidar / hybrid |
|---|---|---|---|
| T51 | 0.29 / **0.78** / 0.75 | 0.52 / 0.82 / 0.75 | 0.17 / 0.06 / 0.06 |
| T16 | 0.58 / **0.73** / 0.49 | 0.58 / 0.83 / 0.71 | 0.23 / 0.09 / 0.11 |
| T56 | 0.63 / 0.81 / **0.82** | 0.63 / 0.85 / 0.82 | 0.14 / 0.05 / 0.06 |
| T11 | 0.68 / **0.89** / 0.87 | 0.68 / 0.93 / 0.89 | 0.21 / 0.09 / 0.11 |

T51 ours: 23% of the scan joined badly. T16 hybrid: 22% joined badly (graft), so its PCC drops below
ours although it covers more. Against the photos (`docs/notes/photo_analysis.md`, "Done: comparison") the
ranking is the same: PyTLidar first, the hybrid close, ours last, on recall and precision; so the
scan-based coverage gap of ours is real, not an artefact of comparing against blurred points.

## Classical limit: definition and tests (Dec 7)

`evaluation/classical_limit.py gaps | hanging | sweep | report` -> `work/metrics/classical/` (`gaps.csv`,
`hanging.csv`, `sweep.csv`, `report.json`, `figs/classical_limit.png`). Read only on the pipeline: stage 2
is rerun in scratch folders, nothing in the tree folders changes.

### Definition

- **Join decision.** Wherever the scan has a gap (no points closer than `LINK_M` = 0.12 m between a
  piece of wood and the rest of the tree), a model has to choose a route across it. Every QSM makes
  these decisions: ours with explicit chain and gravity links, PyTLidar implicitly through cover sets
  and segment parents.
- **Reliability.** The share of decisions a *general* rule gets right, measured where the answer is
  known: controlled gaps (below). General = the same rule for every tree, no tree-specific cases.
- **Classical limit.** The gap length past which the best general rule tested is wrong more often than
  right (reliability < 0.5). It is a property of the scan evidence, not of one implementation: it is
  where rules stop improving when they change.
- **Beyond the limit.** Scan points whose best route from the base piece needs a longer gap
  (`quality_metric.reach_hop`). Rules can join them, but not reliably to the right limb, and the scan
  does not show which joins are wrong.
- **Rule limit vs information limit.** A wrong decision that a better general rule fixes is a rule
  limit. One that no rule using scan geometry fixes is an information limit: the scan does not hold the
  evidence. Only rule limits are worth more engineering. Special cases for information limits are
  overfitting (as with the scaffold count).

### Test 3: controlled gaps (truth known)

On the 46 dense trees (base piece >= 90% of the scan: 40 usable plus the 6 given trees), about 12 sites
per tree, 7 cut lengths: 2,683 cuts.

- **The cut.** A stretch of limb is removed: one geodesic band of the intact base piece, widened 0.1 m
  to the whole limb section.
- **The rule run.** Stage 2's linking runs on what is left, with all other fragments kept as stepping
  stones and distractors.
- **Scoring.** Each cut-off point's new route is followed down to where it enters wood still joined to
  the base. It is right if that entry is within 0.5 m of the cut along the intact wood. A cut counts as
  put back when 90% of its points are right.
- **Scored points only.** Points with a nearly as short route that avoids the cut are not scored; they
  belong to another limb.

| Gap to the right wood | n | Chain only | Stage 2 (gravity 0.5 m) | Gravity 1.0 m | Bottom-first links |
|---|---|---|---|---|---|
| <= 0.25 m | 642 | 0.55 | 0.62 | 0.62 | **0.67** |
| 0.25-0.35 m | 546 | 0.48 | 0.60 | 0.60 | **0.64** |
| 0.35-0.5 m | 583 | 0.37 | 0.49 | 0.49 | **0.51** |
| 0.5-0.75 m | 433 | 0.21 | 0.25 | **0.32** | 0.27 |
| 0.75-1.0 m | 277 | 0.18 | 0.21 | **0.25** | 0.23 |
| > 1.0 m | 202 | 0.14 | 0.15 | **0.18** | 0.17 |

- **Classical limit = 0.5 m.** No rule reaches 50% past it. No gap length reaches 90%: even at gaps
  <= 0.25 m, a third of the cuts go to the wrong limb.
- **The knee at 0.5 m is robust.**
  - Counting "right" as within 1.0 / 1.5 m along the wood gives 81 / 87% at <= 0.25 m and 39 / 55% at
    0.5-0.75 m.
  - Small cut-off parts (< 60 points) do better below 0.5 m (69-72%) but not above it (26%).
- **What decides is competition, not length.**

  | At the cut | n | Rules right |
  |---|---|---|
  | Own limb clearly nearest | 925 | 0.78-0.85 |
  | Tie (within 20%) | 577 | 0.36-0.46 |
  | Another limb nearer | 1,181 | 0.06-0.21 |

  In these crowns a cut limb is often nearer to another limb than to its own stump (44% of the cuts).
- **Distance evidence does not help.** On a real scan only the distances are visible, not which
  candidate is right. Even when one candidate is clearly the nearest (>= 2x closer than any other
  route), it is the wrong limb about 60% of the time. No region defined by distance (nearest gap <= G
  and margin >= R) reaches 90% reliability. Other evidence does help: see "Separability test" below.
- **Variants of stage 2's links move it by +3 to +7 pp.**
  - Bottom-first links help most below 0.5 m: a piece links only from its lowest points to wood not
    higher (`chain_bottom`), the gravity prior applied to every piece.
  - Longer gravity links help most above 0.5 m.
  - None changes the shape of the curve. Route links (below) do: +16 pp.

Figure: `figs/classical_limit.png`. Left, reliability by gap per rule; right, scan by hardest gap.

### Test 1: evidence at our real hanging parts

- **Parts.** 69 hanging parts in 49 trees (50 MIR2, 16 MIR3, 3 given).
- **Gap.** From the part's bottom to wood below: median 0.65 m. Only **14 are <= 0.5 m** (within the
  limit); **55 are beyond it**.
- **Competition.** The next wood below on another route is a median of only 1.23x as far as the nearest:
  a tie, where the rules are right about 40% of the time.
- **Direction.** The gap leaves the part's own bottom direction at a median of 82°. The limb does not
  "point at" its stump.

So most hanging parts are past the limit: gaps too long, candidates too close to each other, no
directional cue. The 14 short ones are the only realistic targets for a rule.

### Test 2: other link rules in stage 2 (49 trees with hanging wood)

Stage 2 + 2b were rerun with each rule. The baseline rerun (gravity 0.5 m) reproduces the pipeline
(e.g. MIR2_T159: 0.56 hanging both ways). Mean change against it:

| Rule | Hanging share (base 0.186) | Hanging parts (base 69) | Trees fixed / worse | Implausible bridges per tree | PCC | Joined badly |
|---|---|---|---|---|---|---|
| Gravity 0.75 m | -0.043 | 56 | 18 / 0 | +0.41 (long) | +0.3 pp | -0.6 pp |
| Gravity 1.0 m | -0.064 | 50 | 24 / 0 | +0.65 (long) | +0.3 pp | -0.6 pp |
| Bottom-first | -0.027 | 58 | 21 / 11 | +1.04 (long) | -0.3 pp | -0.8 pp |
| Route links + gravity 0.5 m | -0.066 | 50 | 24 / 7 | +2.35 (long; kinks -0.1) | -0.6 pp | +0.3 pp |

- **Hanging is not the same as wrong.** Gravity 1.0 m removes a third of the hanging wood and makes
  nothing hang more. But the links it adds are 0.5-1.0 m long, where test 3 says the route is right 25%
  of the time. So most of the fixed hanging parts get a route that looks plausible (from below, no kink)
  but is likely on the wrong limb. The validator would stop flagging them while they stay wrong.
  **Don't raise `GRAV_GAP_M`.**
- **Bottom-first links are not adopted.** They win on controlled gaps, but on real trees they make 11
  trees hang more and add the most long bridges.
- **PCC barely moves (±0.3 pp) with any rule.** The scan-based metric cannot see route errors inside
  wood that is followed, which is why test 3 is needed.

### The scan behind each kind of decision

Scan points by the hardest gap on their best route from the base piece (pooled over points; quality
metric reach curves, all 286 trees):

| Plot | No decision (base piece) | Gap 0.12-0.5 m | Gap > 0.5 m | Estimated wrong routes |
|---|---|---|---|---|
| MIR1 | 92.7% | 7.3% | 0.0% | 3% |
| MIR2 | 62.0% | 33.5% | 4.4% | 19% |
| MIR3 | 92.3% | 7.5% | 0.2% | 4% |
| given | 97.6% | 2.4% | 0.0% | 1% |

How the "Estimated wrong routes" column is computed:
- It is the within-limit share x (1 - 0.55) plus the beyond share x (1 - 0.21). These are stage 2's
  reliabilities on controlled cuts with gaps of 0.12-0.5 m and > 0.5 m.
- It is an extrapolation from dense trees. MIR2's sparse trees are probably worse, since fragments
  there sit among more fragments.

### Separability test: the ceiling for rules (Dec 7)

`classical_limit.py links` -> `links.csv.gz`, `links_report.json`. Same 2,683 cuts.

- **Candidates.** For each cut, every 10 cm cell of wood still joined to the base within 1.5 m of the
  cut-off part (median ~400 per cut), linked from the part's nearest point. A candidate is right if it
  is within 0.5 m of the cut along the intact wood.
- **Features (observable on the cut scan only):**
  - gap, and gap relative to / minus the cut's nearest;
  - heights: link source above the part's bottom, target below the source, how far the part would
    hang;
  - local axis (PCA within 0.2 m) at both ends against the link, and the two axes against each other;
  - local thickness at both ends and their ratio;
  - point counts;
  - distance of the target from the base along the wood, and its height.
- **Models.** Each picks its top candidate per cut. Models are trained on 4/5 of the trees and scored
  on the other fifth (grouped 5-fold, never the same tree).

| Picks the own limb | All cuts | <= 0.25 m | 0.35-0.5 m | 0.5-0.75 m | > 1 m | Another limb nearer |
|---|---|---|---|---|---|---|
| Nearest wood | 47% | 68% | 51% | 32% | 10% | 7% |
| Stage 2's link cost (gap + direction) | 52% | 70% | 58% | 39% | 17% | 11% |
| Boosted trees, distance features only | 47% | 66% | 50% | 32% | 12% | 10% |
| Logistic, all features | 71% | 87% | 77% | 59% | 32% | 42% |
| **Boosted trees, all features (ceiling)** | **77%** | 85% | 84% | 73% | 44% | 59% |
| Minimise 2 x gap + distance from the base along the wood | 75% | | | | | |

- **The ceiling for rules on scan geometry is ~77%, not ~50%.** Distance alone gets nothing more, even
  with a flexible model. The gain is all from other evidence.
- **The strongest evidence is the route, not the gap.** The candidate's distance from the base along
  the wood counts against it; its height counts for it. The own stump is reached straight up the tree.
  A wrong limb that comes near the part has reached it by a detour through the crown.
- **That gives a one-parameter rule.** Join where 2 x gap + the wood route from the base is shortest:
  75% on candidates.
  - The factor is stable: 1.5-2.5 works in every plot, +20 to +35 pp over nearest per plot.
  - 2 is also stage 2's `GRAV_PENALTY`.
  - Direction and thickness add little on top. Thickness is noisy at 4 cm voxels.

### Route links: the rule in stage 2 (Dec 7)

`02_skeleton.route_links`, a variant of `chain_components`: in the pipeline behind
`02_skeleton.py --bridge route` since Dec 7 (default still `chain`, so nothing changes until it is
adopted). Tested via `classical_limit.py gaps --rules route route+grav`, `sweep --sweep-rules route
route+grav` and `trial` (the whole pipeline).

- **How it chooses.** Each loose piece is offered a link to every 10 cm cell of wood within 1.5 m, at
  cost 2 x gap. A directed shortest-path search from the base chooses. Links are usable only into the
  piece.
- **One link per piece.** The piece keeps the one link it was entered by, so the result has the shape
  of the chain links.
- **Limits that make it work on real trees.** Only pieces of >= 20 points (limbs, the stage 2 hanging
  threshold) get route links, and only links at most 0.5 m longer than the piece's nearest; crumbs keep
  the chain links.
- **Why those limits.** The first version (all pieces, links usable both ways) used fragments as
  shortcuts across the crown: on real trees PCC fell 0.33 -> 0.15 and invented wood rose 0.44 -> 0.76.

| Rule (controlled cuts, put back right) | All | <= 0.25 m | 0.25-0.35 | 0.35-0.5 | 0.5-0.75 | 0.75-1.0 | Another limb nearer | Tie |
|---|---|---|---|---|---|---|---|---|
| Stage 2 now | 45% | 62% | 60% | 49% | 25% | 21% | 15% | 41% |
| Route links + gravity 0.5 m | **61%** | 75% | 82% | 74% | 45% | 21% | 35% | 68% |

- **+16 pp overall, +20-25 pp at 0.25-0.75 m, in every plot** (MIR1 +24, MIR2 +11, MIR3 +16, given +20).
- Routes ending more than 0.5 m from the cut fall from 51% to 33% of cuts.
- **Nothing gained past 0.75 m.** The 0.5-1.5 m search window ends there, and past it the scan
  evidence is thin.
- **Classical limit with the best rule: 0.5 m** (stage 2 now: 0.35 m by the same rule, right < 50%).
- **On the real trees with hanging wood (test 2 table)** the scan metrics are about neutral:
  - hanging -0.066, the same as gravity 1.0 m;
  - kinks slightly fewer;
  - PCC -0.6 pp: 15 trees up, 20 down;
  - +2.3 long bridges per tree.

  The long bridges are by construction: the rule accepts a longer link to the right stump, and the
  metric flags every bridge > 0.5 m (`BRIDGE_MAX`). The scan metrics cannot see whether a route is
  right, so they cannot settle this. **A visual check of the trees where the route changes is the
  deciding test before stage 2 adopts it.**

### Route links: whole-pipeline trial (Dec 7)

`classical_limit.py trial` -> `work/metrics/classical/trial/` (`trial.csv`, scratch folders
`<chain|route>/<tree>/`, before / after figures in `figs/`).

- **Setup.** Stages 2, 2b, validation, 6, mesh and mesh check were run with the default rule and with
  `--bridge route` on 72 trees: the 49 with hanging wood, the showcase and comparison trees, and 15
  random others.
- **Reproducibility.** The default rerun reproduces the tree folders byte for byte (stage 2 / 2b checked
  on MIR2_T159 and Tree_001).

| 72 trees | Default | Route links | Trees better / worse |
|---|---|---|---|
| Hanging share | 0.127 | 0.081 | 30 / 13 |
| Hanging parts per tree | 0.96 | 0.69 | 19 / 1 |
| PCC | 0.388 | 0.384 | 27 up / 30 down |
| Joined badly | 0.089 | 0.091 | |
| Invented share | 0.412 | 0.421 | |
| Long bridges per tree | 4.4 | 6.3 | |
| Kinks per tree | 2.26 | 2.19 | |
| Verdict, scaffolds, flying mesh pieces | | unchanged | |

- **Where it changes things.** Route changes (wood whose route 1 m down moves > 0.3 m): median 4% of the
  scan, > 5% on 31 trees, almost all MIR2.
- **PCC drops come from "joined badly"** (correlation -0.65): one long link moves everything beyond it
  to joined badly (MIR2_T193: 0.02 -> 0.16). Whether such a link is wrong only the pictures show.
- **What the 12 figures show** (`figs/`; MIR2_T050, T108, T118, T120, T130, T155, T158, T159, T193, T196,
  T198, MIR3_T03):
  - Gains: crown pieces that hung from the crown top now grow up from a limb below (T108, T155, T198).
  - Losses:
    - a U-turn where a limb was smooth (T193);
    - a top piece joined by an unsupported link, then removed by 2b's bridge check (T118: PCC
      0.44 -> 0.34).
- **User's visual check (Dec 7), 12 trees:**

  | Verdict | Trees |
  |---|---|
  | Route links better | MIR2_T050 (clearly: default unrealistic, route avoids hanging), T120 (default has "pretzel" loops of limbs), T158 (more like the limbs beside it), T198 (slightly) |
  | Default better | MIR2_T118 (keeps and finishes the top branch), T155 (route makes a 3-way split at one point: not realistic), T193 (route makes a U-turn) |
  | Either / can't tell | MIR2_T159 (could even be two trees), T196 (both shady), MIR3_T03 (each has good and bad parts) |
  | Not judged | MIR2_T108, T130 |

  4-3: not enough to switch the default.

- **PCC did not follow the visual verdicts** (e.g. T120: preferred, PCC 0.34 -> 0.33).
  - PCC measures fidelity to the scan (surface near points, connected, no flagged bridge), not tree
    shape.
  - Its "long bridge > 0.5 m = implausible" rule is circular: 0.5 m is stage 2's own gravity reach.
  - Shape checks to add to metric C, from the cues used in the check: loops / limbs running alongside
    each other, 3-way splits at one point, U-turns, consistency with neighbouring limbs.
- **T118, conservative vs aggressive.**
  - Conservative (now): 2b drops an unsupported join carrying <= 0.6 m of wood.
  - Aggressive: fall back to the nearest join so the piece is kept.
  - Either is fine if stated.
- **Done Dec 8:** metric v1, a guard in route links, second trial (next two sections).

### Metric v1: shape checks (Dec 8)

`pipeline/shape_checks.py`, used by `evaluation/quality_metric.py` (C5) and by the route-links guard.

- **Kept: U-turns** (135°, at 0.2 m and 0.5 m). At least one in 8-10% of the 40 dense usable trees. On
  the judged trees they sided with the user in 3 of the 4 where the check fired differently between the
  two versions.
- **Tried and dropped** (fired on most good trees, missed the judged cases):
  - 3-way splits (82% of dense trees; missed T155);
  - pretzels as 3D proximity (32%; missed T120);
  - drooping fork arms (40%).
- **Long bridges no longer make wood joined badly** (C2 still counted).
- **PyTLidar.** Its children are attached where they start along the parent's axis, for this check only.
  Its U-turns are real zigzags of short cylinders, mostly at crotches; it has at least one in 96% of
  trees.
- **Effect, all 286 trees, v0 -> v1** (v0 archived in `work/metrics/quality/archive/v0_2026-12-07/`):

  | | PCC v0 | PCC v1 |
  |---|---|---|
  | ours (286) | 0.460 | 0.481 |
  | ours (46 with PyTLidar) | 0.511 | 0.516 |
  | PyTLidar (46) | 0.626 | 0.604 |
  | hybrid (46) | 0.643 | 0.637 |

  - **The change moves the comparison in our favour.** Report both versions; PyTLidar still leads.
  - It is a real fault where it fires. MIR3_T16 (ours): the skeleton crosses from one scaffold to the
    next and back at 2.5 m, and 34% of its wood hangs off that.

### Route links with a guard: second trial (Dec 8) - guard dropped

**Dropped the same day (user's look at the figures): the guarded version was a visual downgrade from plain
route links on most trees.** It was built around one tree (T193), and it cost 1.7 pp on the controlled
cuts. `--bridge route` is plain route links again. Outputs are archived in
`work/metrics/classical/trial/archive_guarded/`. T193 (U-turn) and T155 (3-way split) stay known failure
cases of route links. The text below records what was tried.


- **Guard** (was `02_skeleton.py --bridge route`, with `--bridge route_noguard` for the first trial; both removed):
  - Stage 2 builds the skeleton and looks for U-turns.
  - The route link entering a piece nearest a U-turn (within 1 m) is given back the default (chain)
    link, and the skeleton is rebuilt (up to 3 times).
- **Guards that did not work:**
  - The direction of the link itself: every route link enters its piece from below, and the U-turn
    only appears when stage 2 builds the skeleton.
  - Small pieces keep the nearest link: built on a wrong diagnosis of T118.
- **T118 is not a linking error.**
  - The only link that differs is in the trunk (a 0.66 m limb joined from 0.87 m instead of 1.02 m).
  - It shifts stage 2's level sets. 2b then drops the top branch: an unsupported join carrying
    <= 0.6 m of wood is removed.
  - The stated rule is 2b's, the conservative option, for every variant.
- **Controlled cuts** (share of cuts right):

  | Rule | All cuts | <= 0.25 m | 0.25-0.35 | 0.35-0.5 | 0.5-0.75 |
  |---|---|---|---|---|---|
  | Stage 2 | 44.8% | 0.62 | 0.60 | 0.49 | 0.25 |
  | Route links | 61.3% | 0.75 | 0.82 | 0.74 | 0.45 |
  | Route links + guard | 59.6% | 0.73 | 0.80 | 0.72 | 0.45 |

  The guard costs 1.7 pp and keeps the limit at 0.5 m.
- **Trial, 72 trees, default -> guarded** (metric v1):
  - hanging 0.127 -> 0.086;
  - PCC 0.415 -> 0.425 (31 up / 25 down);
  - joined badly 0.061 -> 0.052;
  - invented 0.412 -> 0.417;
  - U-turns per tree 0.49 -> 0.50 (unguarded: 0.74);
  - long bridges 4.4 -> 5.9;
  - verdicts and scaffolds unchanged.
- **Judged trees:**
  - T193 is back to the default (PCC 0.48 -> 0.46; the unguarded version had 0.33).
  - T198 keeps the default crown and only re-joins the two hanging limbs from below (hanging
    0.21 -> 0, PCC 0.38 -> 0.44): better than both.
  - T050, T120 (preferred with route links) unchanged.
  - T155 (3-way split, rejected) and T118 unchanged: not addressed.
- Figures: `trial/archive_guarded/figs_3rows/` (rows: default, unguarded, guarded).
- Old trial table: `trial/trial_v0_unguarded.csv` (metric v0).
- **Trial rescored with metric v1, default vs route links** (76 trees: the 72 plus the four MIR3 trees seen
  well in the photos):
  - hanging 0.120 -> 0.077;
  - PCC 0.427 -> 0.435 (32 up / 28 down);
  - joined badly 0.058 -> 0.048;
  - invented 0.400 -> 0.409;
  - U-turns per tree 0.46 -> 0.70;
  - verdicts unchanged.
  - `trial/trial.csv`.

### How good is the visual check? Photos and a blind test (Dec 8)

- **The photos cannot settle the linking rule.**
  - The four orbit trees (MIR3 T16, T51, T56, T11) are dense: route links change 0-0.1% of their scan.
  - Of the 10 MIR3 trees the photos show at >= 1.5% of the frame, only MIR3_T46 changes (6.9%).
    MIR3_T02 changes 4.7%, with 3 usable photos.
  - MIR2, where the route changes are, has no photos.
- **The three evaluators are each blind somewhere.**
  - Controlled cuts know the truth, but on artificial gaps in dense trees.
  - PCC sees fidelity to the scan, not routes.
  - The visual check sees shape, not truth, and it decides adoption.
- **Blind test** (`classical_limit.py blind`) -> `work/metrics/classical/blind/`:
  - 20 controlled cuts (gap 0.12-1.0 m, one per tree) where exactly one of stage 2 and route links is
    right, 10 each way.
  - Each pair shows the cut tree's skeleton under both rules, as A / B in random order: whole tree plus
    two close-ups. The cut-off limb is blue; wood joined differently is orange.
  - The user picks the one that joins the limb right.
  - `--score "1A 2B ..."` scores the picks against `key.json` (not opened before answering) ->
    `scored.csv`.
  - This measures how often realism in the eye agrees with the right limb, where the truth is known.
- **Result (user, Dec 8): 14 / 20 right (70%).**
  - 95% CI 48-85%; p = 0.06 against guessing.
  - 80% right when stage 2 was right, 60% when route links were right. Route links were picked in 40% of
    pairs: a lean towards the current pipeline's look.
  - Two pairs had a mixed impression. Pair 7: the y-z close-up favoured the right answer and the pick was
    wrong. Pair 5: the pick was right, though parts of the wrong one looked better.
  - **Where the two rules disagree (579 of 2,346 cuts with gaps of 0.12-1.0 m), route links are right in
    87%.** Always taking route links beats the visual check (70%) at choosing the limb.
  - **So the visual check carries real but limited information about routes. It should not decide
    adoption on its own.** It stays the judge of shape faults the metric cannot see (U-turns, 3-way
    splits, hanging), not of which limb is right. The controlled cuts decide the route question.
  - `blind/scored.csv`.

### Route links adopted (Dec 8)

- **Decision.** `02_skeleton.py` defaults to `--bridge route` (`--bridge chain` = the rule before).
  - The controlled cuts decide which limb is right: 61% vs 45%, and route links are right on 87% of the
    cuts where the two rules disagree.
  - The blind test showed the visual check is 70% accurate on that question.
  - Known failure cases: MIR2_T193 (U-turn), T155 (3-way split). T118 loses its top branch to 2b's stated
    rule (an unsupported join carrying <= 0.6 m of wood is dropped).
- **Rerun.**
  - 261 of 286 trees have limb pieces route links can join; the other 25 get identical links.
  - Stages 2-6, mesh and mesh check were rerun on those 261; then validation, packages, exports and check
    scenes for all plots (`run_plot.sh`, FROM=3); then `metrics/collect.py` + `analyze.py`.
  - The outputs before are in `work/_archive/chain_links_2026-12-08/` (+ `before_after.csv`,
    `scaffold_labels_before_after.csv`).
- **Before -> after:**

  | | Chain links | Route links |
  |---|---|---|
  | Verdicts usable / borderline / young / reject | 114 / 41 / 86 / 45 | 113 / 43 / 84 / 46 |
  | Trees with > 5% hanging wood (usable trees) | 48 (17) | 35 (12) |
  | Mean hanging share | 0.032 | 0.021 |
  | Trees with flying mesh pieces | 2 | 3 (+ MIR2_T159, reject) |
  | Scaffold count right vs labels (or N = right), all / definition 2.1 | 46/59, 22/25 | 44/59, 21/25 |

  - **Verdict changes:**
    - MIR2_T062 usable -> reject (review: double trunk from drone misregistration; also out of the
      scaffold labels).
    - MIR1_T05 and MIR2_T026 young -> borderline: 0.3-0.7 m more wood joined, just past the 12.5 m
      limit. MIR1_T05 is one of the validator's "too small" examples: a review entry can keep it young.
  - **Scaffold counts changed on 11 trees**, 9 of them unlabelled. Two labelled trees were lost and none
    gained:
    - MIR3_T48 (3 -> 2): the third limb was exactly at the 10% share threshold, now just under it.
    - MIR3_T03 (2 -> 3): a limb that reached the base through another scaffold now joins at the crotch
      itself; the trial rated T03 "either".
- **Quality metric v1, rerun on all 286 trees** (`work/metrics/quality/summary.csv`):

  | | Chain links | Route links |
  |---|---|---|
  | PCC ours (286) | 0.481 | 0.485 |
  | PCC ours (46 with PyTLidar) | 0.516 | 0.520 |
  | PCC PyTLidar / hybrid (46, unchanged) | 0.604 / 0.637 | 0.604 / 0.637 |

  - Ours by plot: MIR1 0.626, MIR2 0.461, MIR3 0.527, given trees 0.558.
  - Ours, route links: U-turns 0.33 per tree (19% of trees have one; PyTLidar 12.8, hybrid 8.4);
    invented share 0.39; joined badly (D_bad) 0.022.
  - The chain-links run of v1 on all trees was overwritten, so only PCC has a before value here. On the
    76 trial trees, U-turns per tree went 0.46 -> 0.70 under route links.

### Why PyTLidar leads on PCC (Dec 8): point fit, not tree quality

On the 46 PyTLidar trees, share of scan points within 2 cm of each model's surface:

| Model | within 2 cm | within 4 cm | wood length |
|---|---|---|---|
| PyTLidar | 80.5% | 91.8% | 72 m |
| PyTLidar smoothed (`pytlidar_smooth`) | 70.4% | 86.9% | 72 m |
| ours, stage 2 raw skeleton | 77.4% | | |
| ours, final (`06_qsm_graph.json` = `02_skeleton.json`) | 56.0% | 75.2% | 54 m |
| ours, delivered mesh (MIR3_T16 only) | 50.0% | | |

- Smoothing costs 10 pp of surface fit (PyTLidar raw -> smoothed); smoothed PyTLidar's PCC still rises
  (0.604 -> 0.639) because it re-attaches pieces.
- Our stage 2b loses 17.7% of the scan the raw skeleton covered: 5.8 pp wood removed (bridges, parallel
  "diamonds", stubs; MIR2_T025 23%, including what look like real limbs) and 11.9 pp where the axis
  stays but the cleaned radius is smaller (median 0.56 x raw).
- Each step of `clean_radii` lowers the 2 cm fit (raw radii 72.4% -> fork interpolation 64.9% ->
  smoothing 62.5% -> taper 60.5% -> cap 58.5% -> resample 56.9%; median residual +0.15 -> +1.28 cm).
- **But the cleaned radii are the better radii by every check that does not fit points** (107 usable
  trees; volume = pipeline trunk + branches above the crotch):

  | Radii | volume ~ TCSA R² | robust sd (log) | median volume | vs PyTLidar volume (39 trees) | pipe ratio |
  |---|---|---|---|---|---|
  | current cleaning | **0.61** | **0.38** | 113 l | 1.43 x | 0.70 |
  | fork fix (big forks only, no extrapolation) | 0.56 | 0.45 | 129 l | 1.65 x | 0.71 |
  | fork fix, no cap | 0.42 | 0.47 | 156 l | 1.94 x | 0.73 |
  | raw radii | 0.28 | 0.52 | 340 l | 4.24 x | 0.92 |

  - PyTLidar does the same: its unmodified cylinder radii give 6.4 x its final volume (TreeQSM's own
    radius correction). On the 38 usable trees with PyTLidar, volume ~ TCSA R²: ours 0.67, PyTLidar 0.58.
  - So raw, point-fitting radii inflate the wood (fork slices spanning limbs, halo noise); the cleaning
    is right to shrink them, and our volumes are already above PyTLidar's.
- **Conclusion: a 2 cm point-to-surface tolerance rewards fitting the scan, noise included, not a
  plausible tree.** It is kept as a secondary "surface fit" line (comparable with the literature), not
  the headline. What is open in our cleaning is the *removal* side (5.8 pp; real limbs on sparse MIR2
  trees), not the radii.
- **Our own evaluation instead: `docs/notes/scorecard.md`** (`evaluation/scorecard.py`, Dec 8).
- Follow-ups the same day (docs/notes/scorecard.md): the removal side was calibrated (scan-link exception in the
  bridge rule: cut-off scan missed 5.6 -> 4.8%), and the pipe ratio fixed (side branches start at their own
  radius; thin wood takes the pipe model): 0.63 -> 0.87, volume -9%. Graph models now give a side
  branch's first edge its own radius, which lowers PCC slightly (ours 52.0 -> 51.1%).
- Scripts: scratchpad `resid.py`, `miss.py`, `smoothtest.py`, `lost.py`, `ablate.py`, `fixtest.py`,
  `allo.py` (not in the repo).

### What it says (answer to "special cases, or a real limit?")

1. **The classical limit is real, but it was not where stage 2 sits.**
   - Stage 2 picks the right route 45% of the time.
   - Rules on scan geometry can reach ~77% (separability ceiling); a one-parameter route rule gets 61%
     end to end.
   - So there is real room for a better *general* rule. Special cases are still not the way.
2. **Past ~0.75 m nothing in the scan geometry helps** (all rules and the ceiling model fall to 20-45%).
   That part is an information limit: a prior on limb shape (learned) or more data (the photo orbits)
   is needed.
3. **Where it bites:** MIR2. A third of its scan sits behind a 0.12-0.5 m gap and 4% behind a longer
   one; on MIR1 and MIR3 it is 7-8%.

   Estimated points on a wrong route:

   | Plot | Stage 2 | Route links |
   |---|---|---|
   | MIR2 | 19% | 11% |
   | MIR1 | 3% | 2% |
   | MIR3 | 4% | 2% |

4. **For the report.**
   - Rule-based linking reconstructs the connected scan, > 90% of the points on dense trees.
   - Across gaps, the best general rule (route length, not nearest wood) picks the right limb about
     three times in four up to 0.5 m.
   - Past ~0.75 m the scan geometry cannot decide, and only a learned prior or more data can.

**Caveats.**
- The truth in test 3 is the route the intact scan shows. Limbs touching in the crown can make that
  route itself wrong; the "certain" filter removes the ambiguous points.
- Cuts are made on well-scanned limbs of dense trees. Real gaps are often twig crumbs, which test 3
  covers only through its small parts.
- "Right" is strict (0.5 m along the wood). The knee does not move with the tolerance; the levels do.
