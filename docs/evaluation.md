# Evaluation

How we judge a tree model when there is no ground-truth skeleton for real trees. The code is in
`evaluation/`, and the full reasoning is in `docs/notes/scorecard.md` and `docs/notes/quality_metric.md`.
There are three kinds of check: the scorecard (scan only), the hand labels (crotch, scaffolds) and the
drone photos (independent of the scan).

## Why not point-to-model distance alone

The usual QSM measure is how close the scan points lie to the model surface (TreeQSM's `mean_dis`; here
PCC, the share of points within 2 cm). It is kept, but not as the headline, for three reasons:

1. **It rewards fitting the noise.** Every step that makes a tree plausible loses it: smoothing, a taper
   that never thickens, removing false links.
2. **The best-fitting radii are not the right ones.** On these blurred scans they triple the wood volume.
3. **It cannot see a limb joined to the wrong parent.** A wrong route lies on scan points just as well as
   the right one.

## The scorecard (`evaluation/scorecard.py`)

Five questions, answered with the same code and inputs for ours, PyTLidar and the hybrid:

| # | Question | Measure |
|---|---|---|
| 1 | Is each limb joined to the right parent? | **Controlled cuts:** a stretch of a well-scanned limb is cut out (0.2, 0.5 or 1.0 m), the whole method is rerun, and the cut-off part is followed back: right limb, wrong limb, or lost |
| 2 | Does the wood follow tree biology? | Wood volume against trunk cross-section (TCSA, R² on log-log); pipe-model ratio at forks |
| 3 | Is it plausible? | Hanging wood, U-turns, loose pieces, implausible bridges, invented wood |
| 4 | Is there wood where the scan has wood? | Share of the scan within 0.12 m of the model, joined to the base |
| 5 | How close is the surface to the points? | PCC at 2 cm |

**Where it favours us, said openly:**
- It values connection. PyTLidar does not join across gaps by design, so its loose pieces count as lost.
  In VR a loose limb is flying wood, which is why connection counts.
- The allometry is fitted on our own TCSA. It checks each method's consistency, not an outside truth.

**Where it does not:**
- No criterion uses our pipeline's parameters.
- The cut rules were defined before route links were adopted.

## Hand labels (`evaluation/label_crotch.py`, `eval_labels.py`)

64 trees labelled by one person with a local web page: crotch line and scaffold count, under a written
definition (2.1, `reviews/README.md`). The definition was frozen on Dec 7 so that the rules are not fitted
to the labels afterwards. A tree that honestly allows two counts carries both ("or N").

## Drone photos (`evaluation/photo_*.py`)

Four MIR3 trees (T51, T16, T56, T11, the showcase trees) were flown in low RTK orbits: 287 photos, about
1.6 mm per pixel at 6 m.
- **Poses:** each photo's gimbal angles are refined until the tree's scan points fall on the tree.
- **Masks:** a tree mask comes from ground-plane parallax and is completed by SAM 2. Against 8 photos of
  hand clicks it scores F1 0.77.
- **Comparison:** every model is drawn with each photo's camera and scored by silhouette recall /
  precision / F1. Branch widths are measured in the photos too.

The photos are the only check independent of the scan. They found the 3-4 cm axis offset that the scan
measures could not see (`docs/history.md`).

## Results (Dec 16 defaults, all 286 trees rerun; baseline on clean clouds Dec 20)

46 trees with PyTLidar models, all methods on the same clean clouds; photos on the four showcase trees.

| | ours | PyTLidar | hybrid |
|---|---|---|---|
| cuts put back on the right limb, 0.2 / 0.5 / 1.0 m gap | **75 / 54 / 20%** | 20 / 3 / 5% | - |
| volume ~ TCSA, R² | **0.73** | 0.65 | 0.66 |
| U-turns / loose pieces per tree | **0.5 / 0** | 10.0 / 33.7 | 6.2 / 0 |
| invented wood share | 0.24 | **0.21** | 0.24 |
| scan within 0.12 m, joined well | **93%** | 66% | 90% |
| PCC (2 cm) | **70%** | 54% | 63% |
| photo F1, median over the 280 scored photos | 0.83 | **0.84** | 0.82 |

Source: `work/metrics/scorecard/scorecard.md` (`scorecard.py report`) and
`docs/notes/photo_analysis.md`. Since Dec 20 PyTLidar runs on the clean clouds (before: clouds with the raw scan's duplicate points; those runs were
deleted Dec 20; their scores are in `work/pytlidar_clean_2026-12-16/scores_46_trees.csv`), the hybrid is rebuilt on it, and the photo cameras come from the Metashape project.

## Not checked yet

- **Field measurements.** Diameters and limb lengths measured on the trees themselves.
- **A second rater** for the labels.
- **Other species.**
