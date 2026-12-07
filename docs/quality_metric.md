# Quality metric: how much the pipeline improves on the raw cloud and on TreeQSM

Status: **draft v0 (Nov 25, 2026); first run on the 6 comparison trees Nov 26 with `tools/quality_metric.py` (see "First run" at the end: definitions changed there take precedence). Classical limit defined and measured Dec 7: section "Classical limit: definition and tests".** Asked for by Joao at the Nov 25 meeting:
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
| Point support of a model segment (share of 1 cm samples along the axis with a scan point within radius + 1.5 cm) | `tools/treeqsm/twig_check.py: support()` | length-weighted mean = `support`; length with support < 0.5 = `unsupported_len_m` |
| Share of scan points within 2 cm of the model surface | `twig_check.py: explained()` | = `cloud_explained` |
| Both, for ours / PyTLidar smoothed / hybrid, 46 trees (Dec 7) | `tools/treeqsm/hybrid.py: measures()` -> `work/hybrid/hybrid_summary.csv` | |
| Raw-cloud fragments (points linked within `LINK_M` = 0.12 m on `01_voxel40mm.ply`), `main_share`, `far_share`, gaps | `pipeline/validate_trees.py` -> `validation.json` | |
| Hanging wood (part > 0.5 m below its attachment, >= 3% of the wood, mostly below it) | `validate_trees.hanging()`, same rule in `tools/hanging_figs.py`, `tools/render_scene.py` | `hanging_share` |
| Mesh flying pieces (nothing within 20 mm) | `pipeline/check_mesh.py` -> `03_mesh_check.json` | |
| TreeQSM cylinders -> node graph | `tools/treeqsm/compare.py: treeqsm_skeleton()` | MATLAB TreeQSM output only for the 6 comparison trees (`work/treeqsm/<tree>/treeqsm_cylinders.csv`; the ~50 other folders hold only `points.txt`); PyTLidar on 43 trees (`work/pytlidar/`). Not usable for B: it hangs every cylinder from its parent's end and second roots from the base, so loose pieces disappear |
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
  links bridge; the remaining hanging gaps have a median of ~0.9 m).
- **C3 Kink**: the bridge turns more than `KINK_MAX` (start: 90°) from the direction of the wood
  before it (real limbs don't fold back).
- **C4 Radius inversion**: the radius grows away from the trunk by more than 20% across the join
  (pipe-model / da Vinci rule; reported on all wood as well, as a realism measure).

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
   MIR1 checks are in `plan.md`; `validation.json` holds the verdicts) at least as well as `far_share` does.
2. **Degradation:** thin the cloud (keep 50%, 25%, 10%) and hide one side; PCC should fall
   smoothly, not jump. This is also the degradation-test todo.
3. **By eye:** a fate-coloured render per method for 3 trees (dense MIR1_T08, sparse MIR2_T133,
   hanging MIR2_T181) with `tools/render_scene.py`: scan points coloured by fate.
4. **Limits stated:** everything is measured against the scan, not the real tree. It shows
   consistency with the data and plausibility, not truth; sizes (diameters, crotch) wait for the
   December field data.

## Plan

1. `tools/quality_metric.py --trees ... | --plot ... | --all` computing A-D for every representation
   available for a tree; writes `work/metrics/quality/<tree>.json` and a summary CSV (one row per
   tree x method).
2. Run on the 6 trees, look at the numbers and the fate renders, fix the parameters.
3. Run on all trees with TreeQSM (~50) and on all 286 for ours.
4. Report section: definitions (this file, rewritten as prose), one table (per plot medians), the
   fate stacked bars, and the deterministic-limit paragraph.

## First run (Nov 26, 6 comparison trees)

`python tools/quality_metric.py --fig` (17 s) -> `work/metrics/quality/<tree>.json`,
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

`python tools/quality_metric.py --all` (45 s) -> `work/metrics/quality/summary.csv`. New: per tree, the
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
ours although it covers more. Against the photos (`docs/photo_analysis.md`, "Done: comparison") the
ranking is the same: PyTLidar first, the hybrid close, ours last, on recall and precision; so the
scan-based coverage gap of ours is real, not an artefact of comparing against blurred points.

## Classical limit: definition and tests (Dec 7)

`tools/classical_limit.py gaps | hanging | sweep | report` -> `work/metrics/classical/` (`gaps.csv`,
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
- **The evidence a rule can see does not help.** On a real scan only the distances are visible, not
  which candidate is right. Even when one candidate is clearly the nearest (>= 2x closer than any other
  route), it is the wrong limb about 60% of the time. No observable region (nearest gap <= G and margin
  >= R) reaches 90% reliability. This is the information limit: in an interwoven crown, proximity is not
  evidence of identity.
- **Better general rules move it by +3 to +7 pp.**
  - Bottom-first links help most below 0.5 m: a piece links only from its lowest points to wood not
    higher (`chain_bottom`), the gravity prior applied to every piece.
  - Longer gravity links help most above 0.5 m.
  - None changes the shape of the curve.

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

### What it says (answer to "special cases, or a real limit?")

1. **The classical limit is real and mostly information, not rule count.**
   - Past 0.5 m, rules are wrong 70-85% of the time.
   - Below 0.5 m, they are wrong 35-50% of the time in dense crowns.
   - The evidence a rule could use (distance, margin over the next candidate, direction) does not
     separate right from wrong. So there is no set of special cases to write: a special case needs a
     signal to trigger on, and the scan does not have one.
2. **Rule improvements are worth +3 to +7 pp and no more.** Two general changes were tested: bottom-first
   links and longer gravity links. Both stay well below 90%.
3. **Where the limit bites:** MIR2. A third of its scan sits behind a gap of 0.12-0.5 m and 4% behind a
   longer one; about 19% of its points are on a route the rules probably got wrong. On MIR1 and MIR3
   it is 3-4%.
4. **For the report.** Rule-based linking reconstructs the connected scan, and on dense trees (MIR1,
   MIR3) that covers > 90% of the points. Past that, it chooses routes the scan cannot confirm, right
   about half the time up to 0.5 m gaps and a quarter of the time beyond. Doing better needs a prior on
   what a pistachio limb looks like (a learned model) or more scan data, not more rules.

**Caveats.**
- The truth in test 3 is the route the intact scan shows. Limbs touching in the crown can make that
  route itself wrong; the "certain" filter removes the ambiguous points.
- Cuts are made on well-scanned limbs of dense trees. Real gaps are often twig crumbs, which test 3
  covers only through its small parts.
- "Right" is strict (0.5 m along the wood). The knee does not move with the tolerance; the levels do.
