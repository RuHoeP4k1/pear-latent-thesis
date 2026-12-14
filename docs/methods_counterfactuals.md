# Methods record: counterfactual pears with one changed side

Written 14 December 2026, **before any pear of this design was decoded**. Design by Ruben (wedges)
and Claude. Code: `src/pearlatent/wedge_edit.py` (the edits), `src/pearlatent/wedge_edit_run.py`
(prepare, decode, score), tests in `tests/test_wedge_edit*.py`, notebook 27. Steps on the workstation:
`docs/counterfactual_run_steps.md`. The earlier counterfactuals (latent grid, whole pear) are in
`docs/methods_plsda.md` section 18.

**Status (14 December 2026): no results.** The fruit list is being cleaned; the models are
refitted on the final list before the pilot.

## 1. Question

If one side of a healthy pear is browned in the latent, or a browned pear is healed, do models that
had no part in the edit agree after decoding?

## 2. Why the ring model makes the edit, and not the grid model

We always edit the real 32³ latent. The ring model (mean and SD of 20 heights × 8 radii, stretch
EPO, 2 LVs) only says how much each ring should move. The grid model cannot say more about sides:
pears are turned at random, so cell (x, y, z) is another side in every pear. It is also weaker (AUC
0.889 against 0.958), and its old counterfactuals changed mostly the outline.

## 3. How much each ring moves

Per outer fold, from the training boxes only: the covariance of every feature with the score, after
EPO, divided by the variance of the score (Haufe et al. 2014, doi 10.1016/j.neuroimage.2013.10.067).
This says how pears with a higher score differ. The weights of the model are not used for this: a
ring can have a large weight only because it corrects for another ring.

A pear is edited and scored by the fold in which its box is held out (repeat 1 of
`outer_folds.csv`, the partition the ResNet-18 also has).

## 4. Healthy to bad

1. Every cell of a ring gets the same shift, over the whole pear (360°). The size is set so that the
   score becomes the mean score of the grade 3 training fruit.
2. Wedge of 90° or 180° around the stem axis: the cells outside the wedge get their original value
   back. Cells inside keep exactly the same shift, so only the number of changed cells differs.

The SD of a ring needs no formula of its own. Example, a ring of four cells at 1.0 (mean 1.0, SD 0):

| Edit | Cells | Mean | SD |
|---|---|---|---|
| 360°, shift −0.4 | 0.6, 0.6, 0.6, 0.6 | 0.6 | 0 |
| 90°, shift −0.4 | 0.6, 1.0, 1.0, 1.0 | 0.9 | 0.17 |

The wedge lies at a random angle, fixed per pear, and the 90° wedge lies in the middle of the 180° one.

## 5. Bad to healthy

A browned ring has to become more even, which a shift cannot do. So, for every ring:

    new cell = new mean + factor × (cell − ring mean),  factor = new SD / ring SD, at most 1

Example: cells 0.2, 0.6, 1.0, 1.0 (mean 0.7, SD 0.33), healthy mean 1.0 and SD 0.1: the factor is 0.30
and the cells become 0.85, 0.97, 1.09, 1.09.

**Healing is the opposite of browning** (Ruben, 14 December 2026; `--heal pattern`, the default). The new mean
and SD of each ring are the pear's own, moved back along the pattern of section 3 until the score
is about the mean score of the healthy training pears (grade 0). So the pear gets a healthy score, but is
not turned into the average healthy pear: what the model does not link to browning stays its own.

One difference with browning: there only the ring means are shifted; here the SD goes down too, because
spots do not disappear by making a whole ring lighter.

Rejected: giving every ring the mean and SD of the average healthy pear (`--heal average`). Scratch check on 46
open bad pears without cavity (latent only, not a saved run):

| | Score at start | Worst 90° | Worst 180° | 360° | Best 90° | Size of the 360° change |
|---|---|---|---|---|---|---|
| pattern (used) | 0.65 | 0.50 | 0.38 | 0.13 | 0.58 | 0.28 SD |
| average (rejected) | 0.65 | 0.50 | 0.39 | 0.08 | 0.64 | 0.57 SD |

Both give about the same score, but "average" changes the cells twice as much.

The 90° and 180° wedges are centred on the worst quarter: the quarter whose healing lowers our own score most,
tried every 10°. That healing the worst quarter helps our own model most is true by construction; the test is
whether the other models agree.

## 6. Five volumes per pear

| Step | Healthy pear | Bad pear |
|---|---|---|
| `decoded` | unchanged latent | unchanged latent |
| `wedge_90` | 90° browned | worst 90° healed |
| `wedge_180` | 180° browned | 180° around the worst quarter healed |
| `wedge_360` | everything browned | everything healed |
| `control` | 360°, the same shifts given to the wrong rings, same total change | best 90° healed |

270° is not decoded: in the latent it adds little after 180° (0.83 against 0.60 of the score
change; scratch check on 57 healthy pears, 90° gives 0.32).

Versions that push a small wedge to the same score as the 360° edit are dropped (Ruben): a 90° wedge would need 2.6 times the shift.

## 7. Pears

Open 2526 boxes, no faulty volumes. Healthy: defective grade 0. Bad: browning 2 or 3 without cavity (a
smooth shift cannot fill a hole). At most 2 of each per box, drawn with seed 369, never chosen on a
score. Pilot: C23, N17 (bad), K07, A03 (healthy); Ruben looks at the images before the rest runs.

## 8. Judges and measures

- **Judges:** Med3D (PLS-DA, 7 LVs) and the ResNet-18 (second recipe), which do not use the latent; and our
  own ring model on the re-encoded volume. All fitted without the pear's box. Cut-off per judge: Youden on
  its out-of-fold scores of the real CT.
- **Every edit is compared with `decoded` of the same pear.** Decoding itself moves the scores.
- **Reported per group, judge and step:** mean score change; share that crosses the cut-off, among the
  pears whose `decoded` volume is on the right side of it, with that number; 95 % intervals by a bootstrap over
  boxes; edit against control per pear.
- **Image:** mean CT change inside the wedge and in the quarter opposite to it. A change on
  the opposite side means that the edit spread in decoding.

## 9. If the decoded pears do not flip

Fixed beforehand, in this order, and reported as a second step: (a) a stronger shift; (b) the direction of
the grid model. "Readable but not writable" is also a result.

## 10. Limits

- Inside a wedge the change is smooth per ring; it draws no separate spots.
- Every volume is scaled to 0 to 1 before it is judged, as every real CT. If a 360° edit darkens the whole pear
  evenly, that scaling takes part of it away again. The brightest voxel before and after is saved
  (`ct_change.parquet`) to see whether this happens.
- Our own model designs the edit, so its own verdict is the weakest evidence.
- The edit follows what differs between good and bad training pears. Anything that goes together with
  browning in those pears (real size, for example) is in it too.

## Decision log

| Date | Decision | By |
|---|---|---|
| 14 Dec 2026 | Change one side (90°, 180°, 360°) instead of only whole rings | Ruben |
| 14 Dec 2026 | Same shift per cell at every wedge size; no versions pushed to the same score; five volumes per pear | Ruben |
| 14 Dec 2026 | N-PLS core zone not used for the PLS-DA edit | Ruben |
| 14 Dec 2026 | Decoding on the workstation GPU; grid model as backup | Ruben |
| 14 Dec 2026 | Healing is the opposite of browning, not a replacement by the average healthy pear | Ruben |
