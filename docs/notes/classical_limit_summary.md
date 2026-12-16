# Classical limit: summary for the report (Dec 7, 2026)

Self-contained summary of where the rule-based (classical) pipeline stops working. Details, every number
and the caveats are in `docs/notes/quality_metric.md`, sections "Classical limit: definition and tests" to "What
it says". Code: `evaluation/classical_limit.py`. Outputs: `work/metrics/classical/`.

## Question

Joao, Nov 25: show where the deterministic pipeline stops working. Is the limit a matter of writing more
rules (special cases), or is it in the data?

## Definition

- **Join decision.** Wherever the scan has a gap (no points within 0.12 m), a model must choose a route
  across it: which limb the wood beyond the gap belongs to. Every QSM makes these decisions:
  - ours, with explicit links between scan pieces;
  - TreeQSM / PyTLidar, implicitly through cover sets and segment parents.
- **Reliability.** The share of decisions a *general* rule (the same for every tree, no tree-specific
  cases) gets right, measured where the answer is known.
- **Classical limit.** The gap length past which the best general rule is wrong more often than right.
- **Rule limit vs information limit.**
  - Rule limit: errors a better general rule fixes; worth more engineering.
  - Information limit: errors no rule using the scan geometry fixes; special cases there are
    overfitting.

## Method

1. **Controlled gaps (truth known).**
   - On the 46 trees whose scan is nearly continuous (main piece >= 90% of the points), a stretch of
     limb is cut out of the scan: 2,683 cuts, 0.1-1.5 m long.
   - The pipeline's linking rules run on what is left.
   - Each cut is scored right if the cut-off part is put back on its own limb (its routes re-enter within
     0.5 m of the cut along the wood).
2. **Real failures.** The 69 "hanging" parts of our skeletons (limbs joined from above through a gap,
   in 49 trees): what evidence the scan holds there.
3. **Rule variants** rerun through stage 2 on those 49 trees.
4. **Separability (the ceiling for rules).**
   - For every cut, every possible link within 1.5 m is described by what the scan shows: gap, heights,
     local directions, thickness, and route along the wood from the base.
   - Classifiers are trained on some trees and scored on other trees.
   - The best one's accuracy is the most any rule on scan geometry can do.
5. **Whole-pipeline trial** of the best general rule (route links) on 72 trees, next to the current rule.

## Results

**Reliability of the current rules falls fast with gap length** (controlled cuts, share put back on the
right limb):

| Gap | Current pipeline (stage 2) | Route links (best general rule) |
|---|---|---|
| <= 0.25 m | 62% | 75% |
| 0.25-0.35 m | 60% | 82% |
| 0.35-0.5 m | 49% | 74% |
| 0.5-0.75 m | 25% | 45% |
| 0.75-1.0 m | 21% | 21% |
| > 1 m | 15% | 16% |
| All cuts | 45% | 61% |

**What decides is competition, not gap length.**
- Where another limb is nearer to the cut-off part than its own stump (44% of the cuts), nearest-wood
  rules are right 7-15% of the time.
- A candidate that is clearly nearest (>= 2x closer than any alternative) is still the wrong limb about
  60% of the time. In an interwoven crown, proximity is not evidence of identity.

**The ceiling for rules is ~77%, and distance is not what gets there:**

| Picks the right limb (held-out trees) | All cuts |
|---|---|
| Nearest wood | 47% |
| Current pipeline's link cost | 52% |
| Flexible model, distance features only | 47% |
| Flexible model, all scan features (ceiling) | 77% |
| One-parameter rule: shortest 2 x gap + route from the base along the wood | 75% |

- The decisive evidence is the route. The own stump is reached straight up the tree; a wrong limb only
  comes near the part after a detour through the crown.
- That gives one general rule with one parameter (2, already the pipeline's gravity penalty). It is
  stable across plots.

**Real hanging parts are mostly beyond the limit.**
- Of the 69, 55 have a gap below them longer than 0.5 m (median 0.65 m).
- The two nearest candidates are nearly tied (median ratio 1.23).
- The gap does not continue the limb's direction (median 82°).

**How much of the scan is affected** (all 286 trees, share of scan points by the hardest gap on their best
route from the base):

| Plot | No gap | Gap <= 0.5 m | Gap > 0.5 m | Est. points on a wrong route, current / route links |
|---|---|---|---|---|
| MIR1 | 93% | 7% | 0% | 3% / 2% |
| MIR2 | 62% | 34% | 4% | 19% / 11% |
| MIR3 | 92% | 8% | 0% | 4% / 2% |

(The estimates apply the controlled-cut reliabilities; they are an extrapolation from the dense trees.)

## Conclusions

1. **The classical limit is real:** about 0.5 m with the best general rule.
   - Up to 0.5 m a good general rule picks the right limb about three times in four.
   - Past ~0.75 m nothing in the scan geometry decides: all rules and the ceiling model fall to 20-45%.
   - That part is an information limit. It needs a prior on limb shape (a learned model) or more data
     (e.g. the photo orbits).
2. **It is not a matter of special cases.** Below the limit, one better general rule closes most of the
   gap to the ceiling (45% -> 61% end to end, 75% on candidates). Past it, there is no signal for a
   special case to trigger on.
3. **The scan-based quality metric cannot see route errors.** Coverage and PCC barely move between rules,
   while the controlled test shows large differences. The controlled test is the way to measure them.
4. **It matters mostly for sparse plots.** On MIR2 a third of the scan sits behind gaps. On MIR1 and MIR3,
   > 90% of each scan is continuous, and the classical pipeline covers it.

## Status of the route-links rule (adopted Dec 8)

- **In the pipeline** as `02_skeleton.py --bridge route`; the default is unchanged.
- **Whole-pipeline trial, 72 trees (Dec 7):**
  - hanging wood -36% (0.127 -> 0.081 of the wood);
  - verdicts, scaffold counts, kinks and mesh continuity unchanged;
  - PCC -0.4 pp, invented wood +0.9 pp, +1.8 long bridges per tree;
  - the changes are concentrated on MIR2.
- **Visual check of 12 trees (user, Dec 7):**
  - 4 better with route links: hanging wood gone; no "pretzel" loops; more like the neighbouring limbs.
  - 3 better with the default: route links lost a branch, made a 3-way split at one point, made a
    U-turn.
  - 3 undecidable, 2 not judged.
- **A U-turn guard was tried and dropped (Dec 8).** It looked worse than plain route links and cost
  1.7 pp on the cuts. The rule on trial is plain route links (`--bridge route`). Known failure cases:
  - a U-turn (MIR2_T193);
  - a 3-way split (T155);
  - a lost top branch (T118). That one is the cleaning stage's stated rule: unsupported joins carrying
    <= 0.6 m are dropped.
- **Adopted Dec 8** as the stage 2 default; all plots rerun.
  - Trees with > 5% hanging wood 48 -> 35.
  - Verdicts unchanged except two small trees young -> borderline and one review (MIR2_T062 rejected).
  - Scaffold count vs labels 46/59 -> 44/59: two threshold cases on MIR3.
  - Quality metric v1: ours PCC 0.481 -> 0.485 (286 trees), 0.516 -> 0.520 on the 46 PyTLidar trees
    (PyTLidar 0.604, hybrid 0.637).
- **Evaluating the visual check.**
  - The photo-orbit trees are dense, and route links barely change them, so the photos cannot judge the
    rule.
  - A blind visual test on controlled cuts (truth known, 20 pairs, balanced): the realism judgement
    picked the right limb 14/20 times (70%, 95% CI 48-85%), leaning towards the current pipeline's look.
  - Where the two rules disagree, route links are right 87% of the time. A visual check is weaker
    evidence on which limb is right than the controlled cuts. It remains the judge of shape faults
    (U-turns, splits, hanging).
- **Quality metric v1.**
  - U-turns now count as joined badly; joins longer than 0.5 m no longer do.
  - Ours +2 pp PCC, PyTLidar -2 pp (its cylinders zigzag at crotches). PyTLidar still leads.
  - Report both versions.
- Adopt or not after the check. Either way the classical-limit results above stand: they come from the
  controlled cuts, not from the trial.

## Figures

- `work/metrics/classical/figs/classical_limit.png`. Left: reliability vs gap per rule. Right: scan
  share per plot by hardest gap.
- `work/metrics/classical/trial/figs/<tree>.png`: before / after per tree (route links trial).
- `work/metrics/classical/figs/check_wrong_nearer.png`: three controlled cuts where another limb was
  nearer (illustration).

## Caveats

- **The truth is the scan's own route.** In the controlled test, "right" means the route the intact scan
  shows. Limbs touching in the crown can make that route itself wrong; ambiguous points are left out.
- **Only well-scanned trees are cut.** Cuts are made on well-scanned limbs of the dense trees, so sparse
  trees (MIR2) are extrapolated.
- **"Right" is strict.** It allows 0.5 m along the wood. The shape of the curves holds at 1.0 and 1.5 m;
  the levels rise.
