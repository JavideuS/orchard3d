# Scorecard: how we evaluate tree models (Dec 8, 2026)

`evaluation/scorecard.py` (`cuts`, `score`, `report`); outputs in `work/metrics/scorecard/` (`cuts.csv`,
`scores.csv`, `scorecard.md`). Background and the point-fit diagnosis: `docs/notes/quality_metric.md`, section
"Why PyTLidar leads on PCC".

## The problem, and why we chose this evaluation

The goal of the pipeline is a **plausible, connected tree for VR and for tree measurements** (structure,
scaffolds, volume), built from drone scans that are sparse, one-sided and noisy, with gaps along the limbs.
There is no ground-truth skeleton for real trees.

The usual QSM evaluation is **point-to-model distance**: how close the scan points lie to the model
surface (TreeQSM's own `mean_dis`, FitTree's mean/RMS/Hausdorff, our PCC at 2 cm). We keep it, but not as
the headline, for three reasons:

1. **It rewards fitting the noise.** Cylinders fitted to every patch of points win it. Every step that makes
   a tree plausible loses it: smoothing (-10 pp on PyTLidar), a never-thickening taper, removing false links.
2. **Its best radii are not the right radii.** On our trees, the radii that fit the points best triple the
   wood volume and break the volume ~ trunk cross-section allometry (R² 0.61 -> 0.28). PyTLidar knows this:
   its own unmodified radii give 6.4 x its final volume, and TreeQSM corrects them before reporting.
3. **It cannot see the error that matters most on these scans: a limb joined to the wrong parent.** A
   wrong route lies on scan points just as well as the right one (route rules moved PCC by under 1 pp while
   moving the right-limb rate by 16 pp).

So the scorecard asks five questions, each answered with the same code and inputs for every method:

| # | Question | Measure | Why it is fair |
|---|---|---|---|
| 1 | Is each limb joined to the right parent? | Controlled cuts: a stretch of a well-scanned limb is cut out, the **whole method** is rerun, and each cut-off point is followed down the model to where it rejoins the intact tree: right / wrong limb / lost (not modelled or loose) | The truth is known; nothing is tuned on it; PyTLidar runs with the parameters it chose for the intact tree |
| 2 | Does the wood follow tree biology? | Wood volume and length against the trunk cross-section (TCSA), fitted per method on the usable trees (R², robust spread); pipe-model ratio at forks (parent / children cross-section; 1 = da Vinci's rule) | No point fitting; TCSA is measured once from the trunk outline and used as x for every method |
| 3 | Is it plausible? | Hanging wood, U-turns, loose pieces, implausible bridges, invented wood (`quality_metric.py`) | The same rules for every model graph |
| 4 | Is there wood where the scan has wood? | Share of the scan within 0.12 m of the model surface (`LINK_M`: the distance at which the scan itself counts two points as connected), joined well (connected to the base, not beyond a fault) | Radius errors of a few cm do not count; missing or loose limbs do |
| 5 | How close is the surface to the points? | PCC at 2 cm | Kept for comparison with the literature |

**Where it is skewed towards our model, said openly:**
- **It values connection.** A cut-off limb left loose counts as lost (1) and its points as not joined
  well (4). PyTLidar makes no join across gaps by design, which is a conservative choice, but in VR a loose
  limb is flying wood. A method aiming at a model of the visible wood only would not be judged this way.
- **The allometry is fitted on our trees and our TCSA.** It checks each method's consistency with the same
  trunk measurement; it is not an outside truth (no field volumes).
- **The coverage reach (0.12 m) is generous.** It ignores radius and centring errors that PCC catches, on
  purpose; PCC stays in the table for that.

**Where it is not skewed:**
- No criterion uses our pipeline's parameters. The cut rules come from the classical-limit test (defined
  before route links were adopted). The plausibility rules come from the validator and from my visual
  verdicts. The reach comes from the scan.
- It also reports where PyTLidar is better: there is less invented wood and its surface fit is tighter
  (before the pipe-model fix, its pipe ratio was closer to 1 as well).

## Results (Dec 8, final: route links, pipe-model radii, scan-link bridge exception)

Trees with PyTLidar (46; 327 cuts on all 46, one PyTLidar cut run failed). Every number comes from the same
pipeline version (all 286 trees and all cuts rerun Dec 8):

| | ours | PyTLidar | hybrid |
|---|---|---|---|
| 1 cuts put back on the right limb, 0.2 m gap (130) | **76%** | 15% | - |
| 1 ... 0.5 m gap (115) | **49%** | 2% | - |
| 1 ... 1.0 m gap (82) | **21%** | 2% | - |
| 1 cut-off points lost (not modelled / loose) | 5% / 0% | 3% / 66% | - |
| 1 right limb when joined, all gaps | **65%** | 50% | - |
| 2 volume ~ TCSA: R² (spread, log) | 0.66 (0.38) | 0.62 (0.43) | **0.67 (0.34)** |
| 2 branch volume (above the crotch) ~ TCSA: R² (spread) | 0.40 (0.57) | **0.43 (0.52)** | 0.41 (0.58) |
| 2 wood length ~ TCSA: R² (spread) | **0.28** (0.59) | 0.24 (0.52) | 0.23 (0.55) |
| 2 median volume (l) | 110 | 85 | 85 |
| 2 pipe ratio, median (1 = da Vinci) | **0.87** | 0.83 | 0.76 |
| 3 hanging share / trees > 5% hanging | **0.018** / 4 | 0.026 / 4 | 0.065 / 10 |
| 3 U-turns per tree | **0.6** | 12.8 | 8.4 |
| 3 loose pieces per tree | **0** | 38.2 | **0** |
| 3 implausible bridges per tree | **2.2** | 3.2 | 3.6 |
| 3 invented wood share | 0.33 | **0.23** | 0.25 |
| 4 scan within 0.12 m, joined well | **91.0%** | 73.3% | 89.4% |
| 4 ... joined badly / loose | 5.0% / 0% | 4.5% / 21.6% | 8.8% / 0% |
| 5 PCC (2 cm surface fit) | 51.1% | 60.4% | **62.9%** |

All 286 trees, ours:
- volume ~ TCSA R² 0.63; branch volume (above the crotch) 0.33;
- pipe ratio 0.86;
- hanging 0.020, with 34 trees > 5%;
- 0.4 U-turns, 1.6 implausible bridges per tree;
- scan within reach and joined well 90.1%;
- PCC 47.2%.

**Reading it:**
- **Ours leads on structure, plausibility, coverage and the pipe ratio**: it puts cut limbs back right 5-20
  times as often, has no loose pieces and few U-turns, covers the most scan joined well, and its forks are
  closest to the pipe model.
- **PyTLidar leads on surface fit and invented wood**, but a third of the scan it models is in loose pieces.
- **The hybrid leads on PCC**: PyTLidar's branches with our trunk and joins.
- **Allometry (volume ~ TCSA) ties all three**: it is the orchard's ceiling, not a ranking (see the last
  section).
- The 1.0 m cuts (21%) are the classical limit seen through the whole pipeline.
- Implausible bridges and invented wood rose with the Dec 8 fixes (1.6 -> 2.2, 0.28 -> 0.33). The pipe-model
  fix changed radii only, and those checks scale with the modelled radius. The bridge exception keeps short
  pieces behind weakly supported links, and each link is partly unsupported by definition.

**Ours, where the scan goes uncovered** (share of the scan, 46 / 286 trees; before the bridge exception: 2.4% /
4.0% by the bridge rule):

| Cause | 46 trees | 286 trees |
|---|---|---|
| removed by the bridge rule | 2.0% | 3.2% |
| removed as parallel duplicate | 0.6% | 0.5% |
| removed as basal stub | 0.1% | 0.1% |
| removed as tip stub | 0.2% | 0.2% |
| lost to radius change / resampling | 0.8% | 0.8% |
| never in the raw skeleton | 0.4% | 0.6% |

## Calibrating the cleaning (Dec 8: scan-link exception adopted)

**The rule to calibrate** (`02b_clean_skeleton.remove_bridges`): any segment >= 0.12 m with less than 50% scan
support along it is called a false link, and its subtree is removed if the subtree is <= 0.6 m. The rule
looks only at the link and the subtree's length, never at **the removed wood itself**. On sparse scans
(MIR2), a real short limb behind a real gap looks the same to it as a halo blob linked through air.

**Plan:**
1. **Measure what it removes.** For every removed subtree, record:
   - its own scan support and point count;
   - its thickness and direction against the parent;
   - the link's length, kink and radius ratio (`quality_metric` bridge checks);
   - whether route links chose that join.
   Look at the extremes on a few trees (MIR2_T025 first).
2. **Get truth on both sides.**
   - Real limbs: the controlled cuts already measure it (cut-off points not modelled by ours: 3% at
     0.2 m gaps, 7% at 0.5-1.0 m; how much of that is 2b still to be split out).
   - Noise: add synthetic distractors to cut clouds (halo and leaf blobs of realistic size and density
     near limbs, debris near the base). These should be removed.
3. **Candidate rules that decide on evidence, not length.**
   - Keep a subtree that is well-supported wood with a plausible join (no kink, no radius inversion, gap
     within the classical limit).
   - Remove a subtree that is weakly supported (halo), or one behind an implausible join.
   - Keep the parallel and stub rules as they are (0.7% together).
4. **Judge every candidate on the scorecard**, and pick the one that loses the fewest real limbs without
   adding faults:
   - cuts: lost share and right share;
   - coverage;
   - hanging, U-turns, invented wood;
   - allometry R².

   Then I check a handful of trees visually.

### Round 1 results (Dec 8)

Scripts and tables: `work/metrics/scorecard/calib/` (`calib.py` replays 02b with the bridge decision swapped, on
the stored raw skeletons of the 327 cuts and of all 286 trees; `distract.py` is the noise test).

**Noise truth (step 2b, built).** Copies of real scan patches (6 cm balls) are pasted into empty air, 12 per
tree 0.15-0.45 m from the crown and 3 near the base, at least 0.15 m from any scan point (a separate fragment).
Stage 2 is rerun on each of the 46 trees. A good cleaning leaves them unmodelled. The raw skeleton models 95% of
them. This is a stress test (many patches, all as dense as real wood), not a measure of how much noise the scans
hold.

**Candidates** (each changes only which flagged links lose their subtree):
- `plaus_up`: keep the piece if its own wood is >= 50% supported, the join is plausible (kink <= 90°, radius
  ratio <= 1.2, the scorecard's own limits) and the piece does not head down.
- `gap_plaus`: keep it if the unsupported run is no longer than LINK_M + 2 cm (the scan's own link distance)
  and the join is plausible.

Results (cuts: 327 cases, 46 trees; trees: all 286; noise: 46 trees):

| bridge decision | cut-off scan unmodelled | coverage, any join | coverage, joined well | implausible bridges / tree | U-turns / tree | noise patches kept |
|---|---|---|---|---|---|---|
| current (subtree <= 0.6 m) | 5.6% | 94.1% | 89.5% | 1.21 | 0.33 | 21% |
| `gap_plaus` | 4.7% | 94.8% | 90.5% | 1.29 | 0.34 | 26% |
| `plaus_up` | 3.6% | 95.5% | 90.6% | 1.29 | 0.34 | 37% |
| off (never remove) | 1.4% | 97.8% | 92.3% | 2.70 | 0.47 | 70% |

Volume ~ TCSA R² stays 0.64-0.65 for all. "Right" in the cuts rises only as much as "wrong": a restored piece
inside a cut-off limb follows that limb's entry, right or wrong (the routing problem, not the cleaning).

**What was learned:**
- Every rule tried sits on one trade-off line. Each point of real limb recovered costs several points of pasted
  noise kept. No rule from skeleton geometry is a free gain.
- The noise patches get *plausible-looking* joins (median kink 36°, against 61° for the real removed pieces):
  route links pick joins that look like continuations, so join plausibility cannot filter them.
- Most removed real pieces are thin twig ends (radius ~9% of the parent, one edge, almost no own points). They
  carry little scan; keeping them adds ~0.1 pp coverage.
- A learned classifier on the same features separates real from pasted links well (AUC 0.90 with 5 features),
  but partly through how the patches were made (copies of any wood, so thick and dense). It is not trusted as a
  rule.
- Not the cause: the support check sampling inside a thick parent with the twig's radius. Skipping that part
  restores +0.2 pp coverage for +0.5 implausible bridges per tree.
- Joined-well coverage is knife-edge per tree. On MIR3_T51 one join kinked 90.9° (limit 90°) marks 35% of the
  scan as badly joined. Compare variants on coverage with any join.
- Visual check (`restore_<tree>_plaus_up.png`): on MIR2_T025 the pieces `plaus_up` restores look like real limb
  ends. On MIR2_T157 it also restores straight links across the open crown.

**Decision (Dec 8): `gap_plaus`, as a general rule.** The thresholds are not tuned on these results; each
comes from a rule the pipeline already uses. A short piece behind a weakly supported link is kept when:
- the link's scan-free run is within the scan's own link distance (3 x 40 mm voxel + one 2 cm sample:
  02_skeleton joins such points anyway);
- the join does not turn back on the wood before it by more than 90° (quality_metric.KINK_MAX);
- the piece is not thicker than its parent (radius ratio <= 1.2, quality_metric.RADIUS_INV);
- it does not hang: less than half of its wood lies more than 2 cm below the join (validate_trees.HANG_BELOW_SHARE).

In `02b_clean_skeleton.plausible_short_link`. Re-checked in the pipeline (cuts / all trees / noise):
- real limb missed in the cuts 5.6% -> 4.8%;
- coverage with any join 94.1% -> 94.6%;
- implausible bridges 1.21 -> 1.37 per tree; U-turns 0.33 -> 0.33;
- pasted noise kept 21% -> 25%.

1,998 pieces are kept over the 286 trees. Five validator verdicts changed (MIR2_T032 and MIR2_T096
borderline -> usable; MIR2_T066, MIR2_T110 and MIR2_T152 young -> borderline).

Visual check (`work/metrics/scorecard/calib/restore_<tree>_pipeline.png`):
- MIR2_T157: the straight cross-crown links stay removed; the 42 kept edges are short pieces next to wood.
- MIR2_T025: only 3 edges come back. Its lost limb ends are behind gaps longer than the scan's link
  distance, so a general rule does not recover them. That is left to the classical limit (learned
  completion).

Untried: scan colour (01_clean.ply has RGB; bark against halo or leaf), together with the photos work.

## Pipe ratio fix (Dec 8)

Ours was 0.63 against PyTLidar's 0.83. Two causes, both fixed in `02b_clean_skeleton.py`:

1. **Side branches started as a cone from the parent's radius.** A side branch's first edge runs from the fork
   node, which carries the parent's radius. Volume (06, frustum per edge), the mesh (03, tapered cylinder
   per segment) and the metric (edge radius = mean of its ends) all saw a branch starting at the parent's
   full thickness. Fixes:
   - 02b adds a start node on each side branch's first edge, at the parent's surface (one fork radius out),
     with the branch's own radius;
   - 06 volume and `quality_metric.graph_model` give a side branch's first edge the branch's own radius
     (side = every child at a fork except the one carrying the longest subtree, 02b's own rule);
   - a side branch's axis inside the parent is judged with the parent's radius in the support checks, the
     way cylinder models start branches at the parent's surface.
2. **Thin wood sits at the scan's radius floor.** Measured radius follows growth length (the wood a node
   carries) with exponent ~0.37 down to ~1.5 cm, then flattens at ~7 mm whatever the twig. Below
   `GL_THICK_M` = 2 cm the radius now takes the pipe model, a x growth length ^ 0.5 (cross-section
   proportional to the wood carried), with a fitted on the tree's own wood >= 2 cm. It is blended in from
   1 to 2 cm and never thicker than measured. This is the growth-length idea of SimpleForest (Hackenberg et
   al.), applied only where the scan cannot measure.

**Rejected: a blunt cross-section cap at every fork** (children's areas summing to at most the parent's).
It raised volume ~ TCSA R² to 0.77, but only by shrinking 2-4 cm limbs to a quarter of their measured
radius, compounding over every small fork. The scan contradicts it: at the crotch, scaffold limbs are already
thinner than the trunk outline implies (median trunk area / limb area 1.6). The R² gain is circular: trunk
volume comes from the same outline as TCSA, so any rule that shrinks branch wood raises it.

**Effect** (all 286 trees rerun through 02b, validation and 06):
- pipe ratio 0.63 -> 0.87 on the 46 trees (PyTLidar 0.83), 0.84 on all trees;
- volume -9% median per tree (06: 0.86-0.96 x, 10th-90th percentile); volume ~ TCSA R² unchanged (0.64);
- no validator verdict changed, and the skeleton geometry is unchanged: every old node is still in place;
- PCC 52.0 -> 50.4% (thinner twigs fit fewer points; secondary);
- implausible bridges 1.6 -> 2.0 per tree, invented wood 0.28 -> 0.31. Geometry is the same, so these come
  from the checks' radius + 2 cm tolerance: the side branches' first edges used to be judged with the
  parent's radius, and thin twigs on axes off their sparse points now miss. A floor at the scan's
  resolution (7 mm) on that tolerance would take back about half of it, for every method; not adopted.
- the meshes (03) are not rebuilt yet. On MIR3_T51 the side twigs no longer leave their limbs as spiky
  cones (`work/metrics/scorecard/calib/t51_zoom.png`).

## Is volume ~ TCSA R² too low? (Dec 8): no, it is the orchard's ceiling

R² 0.64 looked off (natural trees are tighter). The checks, on the 113 usable trees:
- **Every method lands in the same place**: 0.63-0.68 total, 0.40-0.45 branch wood only (46 trees).
- **Measures that use no model are looser still** against TCSA:
  - occupied 4 cm voxels above 0.5 m: R² 0.37;
  - occupied 1 cm voxels: R² 0.27;
  - crown hull volume: R² 0.35;
  - height: R² 0.39.
- **Total volume is partly the trunk measured twice.** The trunk (~23% of the volume) shares its thickness
  with TCSA. Branch wood alone gives R² 0.34 (all trees) to 0.40 (46 trees), in line with the scan itself.
- **Per plot, R² follows the TCSA range, not the fit.** MIR2: R² 0.41 but the tightest spread (0.32 log).
  MIR3: R² 0.65, spread 0.48. Plot intercepts do not help (0.66).
- Tree-level outliers worth a look: MIR2_T098 (TCSA 6.5 cm², i.e. a 2.9 cm trunk with 34 l of wood: the trunk
  measure, probably) and MIR3_T02 (only 28% of its scan covered and joined well).

**Reading:** in these pruned orchards, crown wood is only loosely tied to trunk size (pruning removes wood
whatever the trunk). Volume ~ TCSA is a sanity check that every method passes, not a ranking criterion; the
spread and the same-tree comparison between methods are what it can tell. The scorecard now reports branch
volume beside total volume.
