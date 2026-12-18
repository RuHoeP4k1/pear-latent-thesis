# Methods record: counterfactual pears with one changed side

Written 14 December 2026, **before any pear of this design was decoded**. Design by Ruben (wedges)
and Claude. Code: `src/pearlatent/wedge_edit.py` (the edits), `src/pearlatent/wedge_edit_run.py`
(prepare, decode, score), tests in `tests/test_wedge_edit*.py`, notebook 27. Steps on the workstation:
`docs/counterfactual_run_steps.md`. The earlier counterfactuals (latent grid, whole pear) are in
`docs/methods_plsda.md` section 18.

**Status (16 December 2026): pilot decoded and judged (section 12); full set designed, not yet
decoded.** Fruit list: 305 open 2526 fruit (`docs/outlier_rule.md` section 11). Sections 6 and 7 give
the design of the full set as changed after the pilot on 16 December 2026; the pilot itself used the
design of 14 December (section 12).

## 1. Question

If one side of a healthy pear is browned in the latent, do models on the CT that do not use the VAE latent
(the CT judges, section 8) agree after decoding? This is the main direction (Ruben, 14 December 2026): it makes bad pears with a known
place and size of the browning, which is what synthetic data would need. Healing a bad pear is done for
completeness. Whether such pears help to train a model is not tested here.

## 2. Why the ring model makes the edit, and not the grid model

We always edit the real 32³ latent. The ring model (mean and SD of 20 heights × 8 radii, stretch
EPO, 2 LVs) only says how much each ring should move. The grid model cannot say more about sides:
pears are turned at random, so cell (x, y, z) is another side in every pear. It is also weaker (AUC
0.889 against 0.958), and its old counterfactuals changed mostly the outline.

## 3. How much each ring moves

The covariance of every feature with the score, after EPO, divided by the variance of the score
(Haufe et al. 2014, doi 10.1016/j.neuroimage.2013.10.067). This says how pears with a higher score
differ. Since 16 December 2026 the weights w are used as a second direction beside it (section 13).

**Which model makes the edit (changed 16 December 2026, Ruben).** The final ring model: 2 LVs (chosen by
design A), one fit on all 12 open boxes, as every final model of this thesis. One model, one direction.
Before (14 December, pilot and the first full set `20261216T083509Z_wedge_edits`, not used): the fold model in
which the pear's box is held out. Editing needs no held-out box (one pear is about 1/300 of the fit);
judging does, so the judges stay per fold (section 8).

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

## 6. Fourteen volumes per pear

Changed after the pilot (16 December 2026, Ruben; was five volumes, see section 12):

| Step | Healthy pear | Bad pear |
|---|---|---|
| `decoded` | unchanged latent | unchanged latent |
| `wedge_90`, `wedge_180`, `wedge_270`, `wedge_360` | browned: ring means shifted and rings stretched | healed the same way, around the worst quarter |
| `shift_90`, `shift_180`, `shift_270`, `shift_360` | browned: ring means shifted only | healed the same way, around the worst quarter |
| `normal_90`, `normal_180`, `normal_270`, `normal_360` | browned along the weights w instead of the pattern (section 13) | healed the same way, around the worst quarter |
| `control` | 360°, the same ring changes given to the wrong rings, same total change | best 90° healed (stretch version) |

- **Both versions on every pear:** the pilot did not separate them, and the stretch is our own
  assumption (section 11), so what it adds over the plain shift is measured on all pears. Both reach the
  same target score at 360°, and use the same wedge centre, so they differ only in how the rings move.
- **270° added:** it was left out because in the latent every healthy pear already crosses the cut-off
  at 180°. In the pilot the CT judges crossed mostly only at 360°, so the range between 180° and
  360° is where it is decided.
- **`strong_90` dropped:** on the pilot images it looks like a cavity, not like browning (Ruben). It is
  reported from the pilot only (section 12). Step (a) of section 9 is thereby tried and rejected.
- One control per pear, in the stretch version.
- 16 December 2026: the `normal_` versions added (section 13); 14 volumes per pear, 2,632 in all.

## 7. Pears

Open 2526 boxes, no faulty volumes. Healthy: defective grade 0. Bad: browning 2 or 3 without any cavity
(the edit cannot fill a hole, so a healed pear with a cavity would still be called bad, and one could not
tell whether the healing failed). Never chosen on a score.

- **Full set (16 December 2026, Ruben): all of them, no draw.** 141 healthy and 47 bad pears, 188 pears,
  2,632 volumes (section 6). Before: at most 2 of each per box, drawn with seed 369 (44 pears); that cap was set while
  the decoding time was unknown, and it is 3 s per volume. The intervals come from a bootstrap over the
  12 boxes, so more pears per box mainly make each box's estimate steadier.
- Left out on purpose: 18 pears with browning ≥ 2 and a cavity of grade 1, 44 with both ≥ 2, 13 with
  cavity only, and the 42 pears of grade 1.
- **Pilot:** C23, N17 (bad), K07, A03 (healthy).

## 8. Judges and measures

- **Judges:** the CT judges, Med3D (PLS-DA, 4 LVs) and the ResNet-18 (second recipe, seed 369): models on the
  CT that do not use the VAE latent, fitted on the real scans and grades of the other boxes of the fold; and the ring model on the re-encoded volume. All three per fold: each pear is judged by the model of the
  fold in which its box is held out (repeat 1 of `outer_folds.csv`, the partition the ResNet-18 has), so no
  judge saw the pear's box. The fold ring model is not the final model that made the edit, but it is fitted
  the same way: still the weakest evidence. Cut-off per judge: Youden on its out-of-fold scores of the real CT.
- **Every edit is compared with `decoded` of the same pear.** Decoding itself moves the scores.
- **Reported per group, judge and step:** mean score change; share that crosses the cut-off, among the
  pears whose `decoded` volume is on the right side of it, with that number; 95 % intervals by a bootstrap over
  boxes; edit against control per pear.
- **Image:** mean CT change inside the wedge and in the quarter opposite to it. A change on
  the opposite side means that the edit spread in decoding.

## 9. If the decoded pears do not flip

Fixed beforehand, in this order, and reported as a second step: (a) a stronger change (`strong_wedge`); (b) the direction of
the grid model. "Readable but not writable" is also a result.

16 December 2026: (a) tried in the pilot as `strong_90` and rejected on the images (looks like a cavity;
section 12; `strong_wedge` removed from the code, it stays in commit dfb5812). (b) is still open: it is
decided after the full set.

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
- **The CT judges are not independent of the data** (Ruben, 16 December 2026). Med3D and the ResNet-18 do not
  use the VAE latent and never saw the pear's box, but they were fitted on the real scans and grades of the
  same open pears (the other boxes). When they flip, the decoded change holds something that a model on the CT
  links to the grade; not independent proof that it looks like browning. They were also fitted on real scans
  and judge decoded, smoother volumes; hence every edit is compared with the same pear decoded without an edit.

## 11. What the edit may claim, and what the pilot has to settle

**Claim:** we move the ring statistics of a pear towards those of bad pears, until the model calls it bad. That
is a counterfactual for the model: "with these changes the model would have said bad". It does not
say that a real pear would brown like this. Whether it looks like browning is for the images and the CT judges (section 8; what
their agreement means: section 10).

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

## 12. The pilot (decoded 16 December 2026)

Run `derived/wedge_edits/20261214T162307Z_wedge_edits`, 26 volumes, design of 14 December (five steps per
pear, plus `shift_90`, `shift_360` and `strong_90` for the healthy pears). Decoded on the lab workstation (3 s and 3.1 GB of
GPU memory per volume); judged on the Mac with Med3D (4 LVs), the ResNet-18 of
`results/20261214T164832Z_resnet18_binary23_bn_aug` (second recipe, seed 369: the first seed in the order
fixed before the runs) and the ring model. Output: `pilot_check.txt` in the run folder, notebook 27.
Four pears: observations, not results.

1. **GPU against Mac:** the unedited volumes are the same (largest difference 0.000).
2. **CT change:** the normal edits barely change the CT inside the wedge (−0.012 to +0.006 on the 0 to 1
   scale); only `strong_90` darkens clearly (−0.06 and −0.05). The side opposite to the wedge moves at most
   0.008; the brightest voxel does not change, so the 0 to 1 scaling does not remove the edit.
3. **Judges, healthy pears browned** (cut-offs Med3D 0.33, ResNet 0.53):
   - Med3D crosses at 180° and 360° for A03, only at 360° for K07; the ResNet only at 360° for A03.
     The 90° wedge does not convince either judge in either version (`shift_90`: Med3D 0.34 for A03, just over).
   - `strong_90` crosses for Med3D in both pears, for the ResNet in K07 (0.66), not in A03 (0.19).
     On the images it looks like a cavity (Ruben): dropped.
   - Control: for A03, Med3D scores it as high as `wedge_360` (1.35 against 1.35) and the ResNet crosses
     (0.55); for K07 the control does nothing. For A03 the judges react to the amount of change, not to
     where it is.
   - Stretch against shift: no clear difference in the judges; the shift darkens the CT slightly more.
4. **Decoding moves the scores:** C23 (bad) ResNet 1.00 on the real CT, 0.32 decoded; Med3D 0.89 and 0.73.
   N17 is called healthy by both CT judges already on the real CT (Med3D 0.33, ResNet 0.14).
   So neither bad pilot pear tests healing for the ResNet, and N17 not for Med3D. This is why every edit
   is compared with its own `decoded` volume.

Reading: readable but not writable at normal strength; the stronger change goes through but makes a
cavity. Next, per section 9 and the design changes of section 6: the full set with both versions and 270°.

## 13. Two directions: the pattern and the weights w (fixed 16 December 2026, before decoding)

**Why.** Atad et al. (2024, MELBA 2:2103-2125, doi 10.59275/j.melba.2024-4862; the journal version of
Keicher et al. 2023) move the latent along the normal of the boundary, that is along w (section 3.3; Figure 4:
"perpendicularly to a hyperplane"). Our November counterfactuals did the same (`methods_plsda.md` section 14).
The wedge design uses the pattern (section 3). Both are decoded, so the choice is shown, not assumed.

**What each is.** Both move every pear in parallel, each by its own distance to the same target score.
- Along w: the smallest change if every feature counts equally (Euclidean). Only what the model uses changes,
  but the pear can land where no real pear lies, and features with a large weight only because they correct
  for another feature are pushed too.
- Along the pattern: proportional to the covariance matrix times w, so the smallest change measured against
  how pears vary (Mahalanobis). It lands among real bad pears, but it carries what goes with browning
  (real size, for example; section 10). Section 14 of `methods_plsda.md` left the centroid line for this reason.
- Measured on the fold models (16 December 2026): w against pattern 36 to 39°; pattern against the line from
  the grade 0 to the grade 3 mean after EPO 9 to 13°; w against that line 36 to 38°.

**Volumes.** Every pear also gets `normal_90`, `normal_180`, `normal_270` and `normal_360`: the full w (ring
means and SDs), to the same target score and around the same wedge centre as the pattern versions.

**The comparison, fixed before the w version is decoded:**
1. Fair: same pears, target score, wedge centres and widths; only the direction differs.
2. Both sizes of the change are reported (Euclidean and in SDs of the pear's cells); neither decides, as each
   direction is the smallest on its own ruler.
3. **Primary measure:** share of healthy pears that Med3D and the ResNet-18 push across their cut-off at
   360°, pattern (`wedge_360`) against w (`normal_360`), paired per pear, 95 % interval by a bootstrap over
   boxes. The other widths and healing are secondary.
4. Plausibility: distance of the edited latent to real grade 3 pears without cavity (cell values per ring,
   7 percentiles, inner 6 radii, as the scratch check of section 11). Prediction written beforehand: the
   pattern lands closer.
5. Side effect: body volume and length of each decoded CT against its `decoded` volume. If the pattern changes
   size or shape and w does not, that counts against the pattern.
6. Place: change outside the wedge, as for the other versions.

What may be said: pattern better on 3 and 4 without a side effect on 5: it goes beyond Atad et al. No difference:
the direction does not matter here. w better, or the pattern changes size: said so. Not provable: how a real pear
browns; "better" means only that the CT judges agree more, it lies closer to real bad pears, and nothing
else changes.

**Their code differs from their text** (github repository of Atad, commit 64ce6e5, read 16 December 2026; no
licence file, only referenced). `manipulate_spider.ipynb` cell 25 (`manipulate_brats.ipynb` and
`manipulate_retina.ipynb` the same): the linear support vector machine is fitted on unscaled latents
(`svm_model.fit(train_latents_np, y_train)`), but the edit standardises the latent, adds a multiple of w, and
scales back, so in the latent itself it moves along SD × w, not along the normal. Step sizes are fixed
(`np.arange(100, 801, 200)`); the grade calibration of section 3.3 is not in these notebooks. Whether this code
made the paper's figures is not known. On our fold models SD × w lies 25 to 27° from w and 43 to 44° from the
pattern. Not decoded as a third direction (Ruben, 16 December 2026): we follow the paper's text.

## 14. After the decode: order of work (written 16 December 2026, before the results)

Run `derived/wedge_edits/20261216T101741Z_wedge_edits` (188 pears, 2,632 volumes, final-model edits), decoded
on the lab workstation from 16 December 2026; commands in `docs/counterfactual_run_steps.md`.

1. **Copy back** through H: from campus; check the count (2,632 files in `volumes/`).
2. **Score** on the Mac: `wedge_edit_run score --resnet-run results/20261214T164832Z_resnet18_binary23_bn_aug`
   (Med3D, ResNet-18 and ring model, each per fold; about 35 minutes). Writes `scores.parquet` and
   `ct_change.parquet`.
3. **Notebook 27** for the measures of section 8, per version (pattern with stretch, shift only, w) and width.
4. **Code still to write** for section 13: (a) the paired primary measure, `wedge_360` against `normal_360`,
   with the box bootstrap; (b) the plausibility distance to real grade 3 pears without cavity, on cell values
   per ring; (c) body volume and length of every decoded CT against its `decoded` volume. Each with a test and
   a check on the pilot before it is run on the full set.
5. **Look** at the decoded pears with `scripts/counterfactual_ct_viewer.py <run> wedge_90 wedge_360` and with
   `normal_90 normal_360` (section 15), for pears chosen before the scores are read: the four pilot pears and
   the four drawn in section 15.
6. **Decide** with Ruben: section 9 (b), the grid model direction, only if the CT judges do not flip
   at 360° in either direction.

Read the order of section 13: fairness, both sizes of the change, primary measure, then plausibility, side
effects and place. What may be said is fixed there.

**Seen 17 December 2026: the ResNet-18 cannot judge decoded pears** (scores of the run above, read with
Ruben). Pears above each judge's cut-off, real CT against decoded without an edit:

| Judge (cut-off) | Bad pears (47), real CT | Bad pears, decoded | Healthy pears (141) above, real CT | Healthy, decoded |
|---|---|---|---|---|
| ResNet-18 (0.53) | 36 (median 0.81) | 1 (median 0.02) | 5 | 0 |
| Med3D (0.33) | 41 (median 0.61) | 32 (median 0.45) | 13 | 5 |
| Ring model (0.33) | 43 | 37 | 6 | 4 |

The ResNet-18 gives softmax probabilities with a Youden cut-off on its out-of-fold real CT, and on real CT
they are spread (41 % of 305 pears between 0.05 and 0.95). Decoding alone takes 90 % of the 188 pears below
0.05. So the decoder removes the detail the ResNet-18 uses. Consequence for section 13, item 3: Med3D is
the CT judge whose flips count; the ResNet-18 rows are reported, with this table beside them, and its
healing results are not read. The ResNet-18 result itself is a finding: it relies on detail the VAE does not keep.

## 15. Looking at the edit before the results (16 December 2026)

Two local figure scripts, output in `derived/figures/` (ignored by git: real pears stay off public places,
rule 7). Observations on a few pears, not results.

**In the plane of the 2 LVs** (`scripts/counterfactual_real_lv.py`, figure `counterfactual_real.gif`, numbers
`positions.csv`). Both directions of the final model lie almost wholly in the plane spanned by its 2 PLS
components (w 100 %, pattern 99.5 % of their length), so a drawing in that plane shows the real geometry;
in that plane they are 32° apart (37° in the full feature space). Final model against the fold models: pattern
5 to 9°, w 12 to 13°. Eight pears, never chosen on a score: healthy A03, K07 (pilot), O24, I02 browned to the
mean score of grade 3; bad without cavity C23, N17 (pilot), O11, E29 healed to the mean score of grade 0
(extra pears drawn with seed 369). Both directions reach the target latent score (0.87 to 0.89 browned, 0.11
to 0.13 healed). Distance to the mean of the target grade, in SDs of that grade's cloud in the LV plane:

| Pear | Edit | Start | Along w | Along the pattern |
|---|---|---|---|---|
| A03 | browned | 2.7 | 0.8 | 0.6 |
| K07 | browned | 2.8 | 0.7 | 0.8 |
| O24 | browned | 2.2 | 1.3 | 0.2 |
| I02 | browned | 2.6 | 0.8 | 0.5 |
| C23 | healed | 8.0 | 2.8 | 0.2 |
| N17 | healed | 4.0 | 0.9 | 0.4 |
| O11 | healed | 5.2 | 0.7 | 1.0 |
| E29 | healed | 1.6 | 1.3 | 1.6 |

Both land inside the target cloud; the pattern closer for 5 of 8. The gap is far smaller than on the mock data
of the slides (`scripts/counterfactual_animation.py`, clouds shaped for contrast). E29 scores 0.19 on the
latent, below the cut-off 0.325, so it hardly moves. This is the LV plane only; section 13 item 4 measures
plausibility on the cell values and decides.

**On the CT** (`scripts/counterfactual_ct_viewer.py`, `viewer.html`: buttons for unedited, 90° and 360°;
cross-section at the height of the largest change, and a longitudinal cut through the wedge centre). Pilot,
pattern direction only. The mean change inside the wedge is small (section 12), but it is not spread evenly:
in the healthy pears it sits at the core, which becomes darker and larger (largest change per voxel A03 −0.75,
K07 −0.67). In C23 the scattered dark spots fade (largest 0.30); N17 changes little (0.17).

**What this implies, to check on the full set:** the browning edit of a healthy pear is mostly a darker,
larger core. That fits browning starting around the core, but it is also what a cavity at the core would
look like, the reason `strong_90` was dropped. Item 5 of section 14 looks at it on more pears, and item 4 (c)
at whether the body changes too.

## 16. Grade counterfactuals of Atad et al.: parked (16 December 2026)

Atad et al. (section 3.3) calibrate the distance to the boundary to grades on the grade 0 and grade 3 means
and invert it to make a pear of a chosen grade. We already use one end of that: the target is the mean score
of grade 3 (or 0). Other grades would only be another target score (for example the mean score of grade 1
or 2), so cheap in code. Parked (Claude's advice, Ruben not yet decided): our models barely separate grade 0
from grade 1 (AUC 0.6 to 0.7), so a grade 1 counterfactual would hardly differ from the unedited pear; it
belongs to the separate question of what is lost at grade 1. If taken up: one small run after section 14,
360° only, one direction, targets the mean scores of grade 1 and 2.

## 17. Hugo's generated pears (parked until section 14 is done; written 16 December 2026)

**What they are** (Hugo, mail of 16 December 2026, answer to questions 4 and 5 of 14 December):
- A diffusion model on the latent of his VAE, trained with seed 369. The 2425 label file was read during its
  training, but the labels were not used.
- Generation was unconditional (no grade given) and without a fixed seed, so the samples cannot be made again
  and carry no grade. Hugo has no healthy or defective call for them.
- **Disclaimer:** his generation script loaded `checkpoint.pth` (the state at the end of training) instead of
  `best.pth` (the state we encode with); Hugo confirms this is an error in his script. So the generated pears come
  from a different state of the VAE than our latents. We do not have `checkpoint.pth`. We judge the generated
  pears as CT volumes, so this does not block the comparison, but it is stated with every result on them.
- Use with credit to Hugo's preprint (SSRN 6433761) and repository (Ruben, 16 December 2026).

**Comparison, without labels** (proposal, not yet decided):
1. In a space that does not come from the VAE: Med3D features (ring features as a second view). Both our
   counterfactuals and his pears pass the same decoder, so its own latent would partly measure the decoder.
2. Picture: PCA fitted on real pears only; project his pears and ours into it.
3. Number: distance of every generated pear to its nearest real pear, against the real-to-real distances; the
   share that falls among real pears (precision and recall of Kynkäänniemi et al. 2019). Same code as the
   plausibility measure of section 13 item 4.
4. Our models score them; their score distribution is compared with that of real 2024 pears. No grades needed.
5. UMAP or t-SNE only as pictures; no Fréchet distance at about 140 pears per group (unstable).

Watch: our pears are paired with a real pear and his are not; season (his model learned on 2425, our pears are
2526); grade mix. Grading them by eye or by our own models is not used as truth (circular).

## 18. Pattern against w: result (read with Ruben, 18 December 2026)

Run `20261216T101741Z_wedge_edits`, notebook 27 section 7; the comparison as fixed in section 13.

**Primary measure (item 3), healthy pears browned, 360°.** Med3D flips 99 of 136 pears along the pattern (73 %)
and 59 along w (43 %); every pear that flips along w also flips along the pattern. Difference +29 % (95 %
interval over boxes +21 % to +36 %). By width, pattern / w: 90° 12 / 5 %, 180° 24 / 13 %, 270° 53 / 26 %,
360° 73 / 43 %. Healing bad pears: 78 % against 69 %, +9 % (+2 % to +20 %). ResNet-18: not read (section 14).

**Plausibility (item 4).** Distance of the ring profile to the mean profile of the 29 real grade 3 pears without
cavity. What it is: per ring, the root mean square difference of 7 percentiles of the cell values is an
approximation of the 2-Wasserstein distance between the two distributions of cell values (in one dimension
the 2-Wasserstein distance is the L2 distance between quantile functions), and the mean of the quantile
functions is their Wasserstein barycenter; rings pooled with equal weight. Limits: 7 unevenly spaced
percentiles (2 to 98) weigh the tails more than the exact distance; latent units, so read only against the
yardstick below. A Fréchet distance (FID, as Hugo's preprint section 2.5.2 with Med3D) is not used: a
512 × 512 covariance cannot be estimated from 29 reference pears (section 17, item 5).

| Mean distance to the grade 3 mean | Healthy, unedited | Pattern | w | Real grade 3 pears (yardstick) |
|---|---|---|---|---|
| Latent | 3.99 | 3.10 | 3.09 | 3.02 (each against the mean of the other 28) |
| Decoded CT, encoded again | 5.88 | 4.83 | 4.90 | 4.06 (the 29 decoded the same way) |

In the latent both edits land as close to the grade 3 mean as real grade 3 pears; after decoding about
60 % of that approach remains ((5.88 − 4.83) / (5.88 − 4.06)), for both directions. Pattern minus w,
paired: latent +0.02 (−0.01 to +0.04); decoded −0.07 (−0.13 to −0.01), pattern closer for 64 % of the
pears: negligible against pear-to-pear differences of 1 or more. A tie. The prediction written beforehand
(pattern closer) is not confirmed. The yardstick was computed on 18 December, after the results.

**Side effect (item 5).** Body volume +0.95 % (pattern) and +0.93 % (w) at 360°; healing −0.66 % and −0.64 %;
length changed in 2 to 6 % of the pears. No difference; shift only changes size most (+1.5 %).

**Brightness (not fixed beforehand; from Ruben's look at the decoded pears, 18 December 2026).** Ruben saw
w making cores lighter and the pattern darker in pears he checked. Mean CT change inside the edited region,
healthy pears, 360° (`ct_change.parquet`, 0 to 1 scale): w +0.0018 (lighter in 89 % of the pears), pattern
+0.0004 (lighter in 65 %); the pattern is darker than w in 91 % of the pears. Healing: the pattern lighter
than w in 94 %. So w raises the model's score while making the CT lighter, against browning; the pattern
moves brightness towards browning, but on average hardly darkens in absolute terms. Small changes, a mean
over the whole region.

**What may be said (section 13).** Pattern better on item 3, tie on item 4, no side effect on item 5:

> Along the pattern, Med3D calls 29 % more of the edited healthy pears bad than along w (the direction of
> Atad et al. 2024), for the same change in the model's score. Both edits bring the pears as close to real
> grade 3 pears as those are to each other in the latent; after decoding about 60 % of that remains, for
> both. Size changes by about 1 %, the same for both. Along w the CT becomes slightly lighter, against
> browning.

Not: that the pattern edit looks realistic to a person; that needs a blind look, not done.

**Widths.** For this comparison 360° alone would have sufficed (it was the primary width); the other widths
serve sections 5 and 8 of notebook 27 (score against the size of the changed side; whether the CT changes
where the latent was changed).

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
| 16 Dec 2026 | `strong_90` dropped: looks like a cavity on the pilot images | Ruben |
| 16 Dec 2026 | Full set: shift-only and shift + stretch on every pear, at 90°, 180°, 270° and 360°; one control | Ruben |
| 16 Dec 2026 | 270° added: the CT judges crossed mostly only at 360° in the pilot | Ruben |
| 16 Dec 2026 | All usable pears (141 healthy, 47 bad without cavity) instead of 2 per box | Ruben |
| 16 Dec 2026 | ResNet judge: second recipe, seed 369 | Ruben, on Claude's advice |
| 16 Dec 2026 | The edit is made by the final ring model (all 12 boxes, 2 LVs); judges stay per fold | Ruben |
| 16 Dec 2026 | Second direction w (the normal of the boundary, as Atad et al. 2024) on every pear; comparison fixed in section 13 before decoding | Ruben |
| 16 Dec 2026 | No third direction along SD × w (the code of Atad et al.); the difference is documented | Ruben |
| 16 Dec 2026 | Order of work after the decode fixed in section 14, before any result | Claude, from section 13 |
| 16 Dec 2026 | Decoded pears looked at in a click-through page (cross-section + longitudinal cut), not a GIF | Ruben |
| 16 Dec 2026 | Grade counterfactuals (Atad et al. section 3.3) parked, section 16 | Claude's advice; Ruben open |
| 16 Dec 2026 | Med3D and the ResNet-18 called the CT judges, not independent: fitted on the same scans and grades (section 10) | Ruben |
| 17 Dec 2026 | ResNet-18 cannot judge decoded pears (47 bad: 36 above cut-off on real CT, 1 decoded); Med3D is the CT judge that counts for section 13, item 3; ResNet rows reported beside the decoding table | Ruben, on Claude's advice |
| 16 Dec 2026 | Grid model direction (section 9 b) probably not needed | Ruben |
| 16 Dec 2026 | Hugo's generated pears used with full credit; `checkpoint.pth` disclaimed; comparison without labels (section 17) | Ruben |
