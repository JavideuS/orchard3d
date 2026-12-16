# reviews/

Visual verdicts, one `<PLOT>.json` per plot. `pipeline/validate_trees.py` applies them on top of its own rule, so a reviewed tree keeps its verdict on every rerun.

```json
{
  "MIR3_T33": {"verdict": "usable", "note": "3 main branches, good proportions; thin trunk but a small tree"},
  "MIR3_T04": {"verdict": "reject", "note": "doesn't look like a tree"}
}
```

Verdicts: `usable`, `borderline`, `young`, `reject`. `run_plot.sh` packages only `usable` trees for the simulator, so a borderline tree needs a review to pass. The trees to review are easiest to judge in the check scenes (`work/<PLOT>/check_by_verdict.blend`, or `unity/unity_check_scene.py`).

## Crotch and scaffold labels (`crotch_labels.json`)

Hand labels from `evaluation/label_crotch.py` (a local web page: four side views plus a 3D view). They
calibrate and score the pipeline's crotch and scaffold rules (`evaluation/eval_labels.py`); they are
not verdicts and do not change validation.

**Definitions** (version 2.1, 2026-11-24: measured, shown on screen while labelling. Version 1
of 2026-11-19 said "about one trunk diameter", judged by eye; version 2 (same morning) used a flat
line at crotch + D, too tight on slim trunks and blind to near-horizontal limbs, MIR1_T01):

- **Crotch C** (`crotch_m`): where the trunk ends, i.e. where the first limb starts to leave it.
  Drawn as a line (two clicks, or one click + `f` for a flat line); the standard height is the
  line's **low end**. Everything below it is trunk.
- **Trunk diameter D** (`trunk_d_m`, measured by `pipeline/trunk_measures.py`, the same code the
  pipeline uses): the cloud points from 30 cm to 10 cm below C, near the trunk axis, seen from
  above, only the trunk piece (blobs of noise beside it are ignored); the width (5-95th percentile)
  along the widest direction and along the one at right angles; D = their mean. Shown as an
  orange bracket on the trunk. Above ~35 cm it is flagged: check it.
- **Limit radius R** (`limit_r_m`) = **max(D, 15 cm)**. The 15 cm floor: at junctions the scan
  smears points over ~10-15 cm whatever the tree size, so on slim trunks one diameter would fall
  inside the blur. Shown as an orange half-circle of radius R around the trunk-head centre at
  crotch height in the side views, a dome in 3D.
- **Minimum width** (`min_width_m`) = **max(D/3, 5 cm)**: the orange bar on top of the limit.
- **Separation of a limb**: where its points become their own piece with a visible gap to the rest.
- **Scaffold** (`n_scaffolds`): a limb that
  1. **separates from the rest inside the limit** (within R of the trunk head, in any direction:
     a near-horizontal limb counts as much as an upright one); one that separates farther out is a
     branch of what it grows from;
  2. is **at least the minimum width** where it separates (thinner = a shoot);
  3. two limbs leaving the trunk head together **and still joined at the limit** are **one**
     scaffold that forks; joined only inside the limit = **two** scaffolds.
  Direction does not decide it. No exceptions: a case the rule gets wrong means the rule changes.
- **Frozen** (2026-12-07): version 2.1 is final for scoring. Further changes were judged on the
  trees where labels and pipeline disagree, which would fit the labels to the method. A limit
  centred on the drawn line was tried and dropped: it made the count depend on where you click.
  The centre stays the trunk measured below C, on purpose: the wood just above C leans toward
  the larger limb (on 15 of the 31 relabelled trees it is off by more than 0.25 R; MIR2_T025),
  so a centre measured there would follow the limbs being counted. Where that makes a count
  borderline, give the other count as "or N".
- **`n_scaffolds_alt`** ("or N", key `o` then a digit): a second acceptable count when the tree
  honestly allows both (the view or the scan does not decide). Either scores as right.
- **`near_split`** ("splits close to the limit"): a division is close to the limit line, so the
  count could go either way (prefer giving the other count as "or N").
- **`low_quality`** (key `q`): too few points to separate the limbs. Left out of tuning and
  scoring: an error there says nothing about the method.
- **`unsure`**: unsure for any other reason.

Why one trunk diameter: it is the natural scale of the trunk head, and stage 6 (`06_qsm.py`)
already uses it for its crotch zone, so labels and rule measure the same thing.
