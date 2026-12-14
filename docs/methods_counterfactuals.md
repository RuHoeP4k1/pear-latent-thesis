# Methods record: counterfactual pears with one changed side

Written 14 December 2026, **before any pear of this design was decoded**. Design by Ruben (wedges)
and Claude. Code: `src/pearlatent/wedge_edit.py` (the edits), `src/pearlatent/wedge_edit_run.py`
(prepare, decode, score), tests in `tests/test_wedge_edit*.py`, notebook 27. Steps on the workstation:
`docs/counterfactual_run_steps.md`. The earlier counterfactuals (latent grid, whole pear) are in
`docs/methods_plsda.md` section 18.

**Status (14 December 2026): no results.** Nothing is decoded yet. Fruit list: 305 open 2526 fruit
(`docs/outlier_rule.md` section 11).

## 1. Question

If one side of a healthy pear is browned in the latent, do models that had no part in the edit agree
after decoding? This is the main direction (Ruben, 14 December 2026): it makes bad pears with a known
place and size of the browning, which is what synthetic data would need. Healing a bad pear is done for
completeness. Whether such pears help to train a model is not tested here.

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

## 4. The edit: browning, and healing as its opposite

A bad pear differs from a healthy one in two ways: the mean of its rings, and how uneven they are (SD). Both
move along the pattern of section 3, for every ring over the whole pear (360°):

    new cell = new mean + stretch × (cell − ring mean),  stretch = new SD / ring SD, at most 3

Example: a ring of 0.8, 1.0, 1.2 that gets a mean 0.4 lower and twice the spread becomes 0.2, 0.6, 1.0.

- **Browning:** until the score is about the mean score of the grade 3 training fruit.
- **Healing:** the same step backwards, until the score is about the mean score of the grade 0 training fruit.
- The pear gets the score of an average bad or healthy pear, it does not become that pear: rings the
  model does not link to browning keep their values, and cells keep their order within a ring.
- Limit of 3: a ring of a few, almost equal cells would otherwise be stretched up to 368 times. The
  median ring is stretched 1.2 times.

Wedge of 90° or 180° around the stem axis: the cells outside the wedge get their original value back. Cells inside
keep exactly the same change, so only the number of changed cells differs. Changing one side makes the ring
more uneven by itself: a ring of four cells at 1.0 has SD 0; one cell to 0.6 gives mean 0.9, SD 0.17.

Earlier versions of 14 December, not used, nothing was decoded with them. Scratch checks in the latent only:

- *Browning by a shift of the ring means alone.* Then healing was not the opposite of browning. On 133 open healthy pears
  it needed a larger change for the same score (0.53 against 0.42 of the SD of the pear's cells). A 90° wedge crossed the cut-off in
  64 % of them, against 48 % now, because the same score is reached with a smaller change of the means.
- *Healing by giving every ring the mean and SD of the average healthy pear.* Same score, twice the change: it also
  replaced what makes the pear different from the average.

## 5. Where the wedge lies

- **Healthy pear:** at a random angle, fixed per pear. The 90° wedge lies in the middle of the 180° one.
- **Bad pear:** both wedges are centred on the worst quarter, the quarter whose healing lowers our own score
  most, tried every 10°. That this helps our own model most is true by construction; the test is whether the
  other models agree.

## 6. Five volumes per pear

| Step | Healthy pear | Bad pear |
|---|---|---|
| `decoded` | unchanged latent | unchanged latent |
| `wedge_90` | 90° browned | worst 90° healed |
| `wedge_180` | 180° browned | 180° around the worst quarter healed |
| `wedge_360` | everything browned | everything healed |
| `control` | 360°, the same ring changes given to the wrong rings, same total change | best 90° healed |

270° is not decoded: in the latent all healthy pears already cross the cut-off at 180° (scratch check).

Backup (Ruben): a wedge pushed until it reaches the score of the 360° edit. A 90° wedge then needs a much larger change
per cell (2.6 times in a scratch check on the shift of the means), so it is not the main version. One such volume per healthy pilot pear (`strong_90`).

## 7. Pears

Open 2526 boxes, no faulty volumes. Healthy: defective grade 0. Bad: browning 2 or 3 without cavity (the
edit cannot fill a hole). At most 2 of each per box, drawn with seed 369, never chosen on a
score. Pilot: C23, N17 (bad), K07, A03 (healthy); Ruben looks at the images before the rest runs.

## 8. Judges and measures

- **Judges:** Med3D (PLS-DA, 4 LVs) and the ResNet-18 (second recipe), which do not use the latent; and our
  own ring model on the re-encoded volume. All fitted without the pear's box. Cut-off per judge: Youden on
  its out-of-fold scores of the real CT.
- **Every edit is compared with `decoded` of the same pear.** Decoding itself moves the scores.
- **Reported per group, judge and step:** mean score change; share that crosses the cut-off, among the
  pears whose `decoded` volume is on the right side of it, with that number; 95 % intervals by a bootstrap over
  boxes; edit against control per pear.
- **Image:** mean CT change inside the wedge and in the quarter opposite to it. A change on
  the opposite side means that the edit spread in decoding.

## 9. If the decoded pears do not flip

Fixed beforehand, in this order, and reported as a second step: (a) a stronger change (`strong_wedge`); (b) the direction of
the grid model. "Readable but not writable" is also a result.

## 10. Limits

- The edit enlarges the unevenness that the pear already has; it draws no new spots.
- The control makes most rings more uneven too, so part of the browning signal is in it: in the latent it
  takes 24 healthy pears from 0.09 to 0.22, the real edit to 0.88.
- Every volume is scaled to 0 to 1 before it is judged, as every real CT. If a 360° edit darkens the whole pear
  evenly, that scaling takes part of it away again. The brightest voxel before and after is saved
  (`ct_change.parquet`) to see whether this happens.
- Our own model designs the edit, so its own verdict is the weakest evidence.
- The edit follows what differs between good and bad training pears. Anything that goes together with
  browning in those pears (real size, for example) is in it too.

## 11. What the edit may claim, and what the pilot has to settle

**Claim:** we move the ring statistics of a pear towards those of bad pears, until the model calls it bad. That
is a counterfactual for the model: "with these changes the model would have said bad". It does not
say that a real pear would brown like this. Whether it looks like browning is for the images and the judges that did
not take part.

A latent value is not a brightness. Only 32 % of the ring means go down when the score goes up, and
within a ring the latent follows the CT only partly (correlation about 0.5). So "darker" may be said only of the
decoded CT.

The model knows the mean and SD of a ring, not how the cells get there. Stretching the existing differences is our
assumption. Scratch check (latent only, not a saved run): 140 open healthy pears edited, against 29 open grade 3 pears without
cavity, distance between their cell values per ring (7 percentiles, inner 6 radii):

| | Distance to real grade 3 |
|---|---|
| Unchanged | 2.98 |
| Only the means shifted | 2.17 |
| Means shifted and rings stretched | 1.65 |

Closer is partly by design, because mean and SD are moved towards those of bad pears. The stretch goes a little too far
and equally to both sides; real grade 3 pears stretch slightly more to the low side.

**Pilot** (C23, N17, K07, A03; 26 volumes): the healthy pears also get `shift_90` and `shift_360` (only the means) and
`strong_90`. `pearlatent.wedge_pilot_check` compares them. The choice between stretching and shifting is made on
the pilot, before the full run, and reported.

## Decision log

| Date | Decision | By |
|---|---|---|
| 14 Dec 2026 | Change one side (90°, 180°, 360°) instead of only whole rings | Ruben |
| 14 Dec 2026 | Same shift per cell at every wedge size; versions pushed to the same score only as backup; five volumes per pear | Ruben |
| 14 Dec 2026 | N-PLS core zone not used for the PLS-DA edit | Ruben |
| 14 Dec 2026 | Decoding on the workstation GPU; grid model as backup | Ruben |
| 14 Dec 2026 | Healing is the opposite of browning, not a replacement by the average healthy pear | Ruben |
| 14 Dec 2026 | Browning also makes rings more uneven, so both directions are the same step | Ruben asked to remove the difference; formula Claude |
| 14 Dec 2026 | Browning healthy pears is the main direction; healing for completeness | Ruben |
| 14 Dec 2026 | Med3D at 4 LVs on the 305 fruit | Ruben |
| 14 Dec 2026 | Pilot first, with the variants side by side; the decoded images decide between stretching and shifting | Ruben |
