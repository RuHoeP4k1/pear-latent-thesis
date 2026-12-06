# Methods record: N-way partial least squares (N-PLS)

Written 6 December 2026. Code: `src/pearlatent/npls.py`, `npls_run.py`, `npls_check.py`; tests in
`tests/test_npls.py`; results in notebook 25. Background: `docs/NOTE_n-way-PLS_2026-10-10.md`.

## 1. The rule

N-PLS1 (Bro 1996) on `binary_23`. Ordinary PLS gives every cell a free weight; N-PLS gives one
weight profile per way, and a cell's weight is the product of its profile values.

Example with 2 × 3 cells: the covariance of the cells with y is Z = [[2, 4, 6], [1, 2, 3]].
It is exactly a product of (2, 1) and (1, 2, 3), so the two profiles (scaled to length 1) are
(0.89, 0.45) and (0.27, 0.53, 0.80). 5 numbers instead of 6; for the grid 96 instead of 32,768.

Centring over the training fruit, no scaling, as the PLS-DA rows on the latent. X is not
deflated (as in Bro's `npls.m`); this gives the same weights and predictions (tested).

## 2. Inputs (Ruben, 6 December 2026)

Latent grid (32 × 32 × 32, the charter row), and added: height × ring means (20 × 8) and
(mean, SD) × height × ring (2 × 20 × 8), because rotation about the stalk axis is free in x and
y but not in height and ring. Each with and without EPO on the stretch factor. Same 315 fruit,
folds and EPO as the PLS-DA rows (`docs/methods_plsda.md` section 23).

## 3. Check against other programs

One fit on all samples, centred beforehand (`pearlatent.npls_check`; MATLAB R2026b; N-way
Toolbox ucph-chemometrics at f773448; TensorLy 0.10.0). Largest difference with our fitted
values, in SD of y:

| Data | LVs | Bro `npls.m` | Solo | TensorLy |
|---|---|---|---|---|
| Fluorescence, 116 × 201 × 61 (chemometrics assignment) | 4 | 3e-14 | 2e-14 | 2e-14 |
| Latent height × ring, 315 × 20 × 8 | 6 | 1e-14 | not run | 6e-15 |
| Latent grid, 315 × 32 × 32 × 32, LV 1 to 4 | 4 | 4e-4 | not run | 0.72 |
| Latent grid, LV 5 and 6 | 6 | 0.56 | not run | 0.83 |

The four-way difference is the weight step: with three ways beside the fruit it has no exact
solution and is found by iteration. At LV 5 our template captures 0.300 of the size of Z, Bro's
0.283. From 200 random starts, 148 end at 0.300 and 52 at 0.283: a local optimum, and `npls.m`
uses one random start. Ours keeps the best of 6 starts; 20 or 100 random starts gave the same
fit for 15 LVs. TensorLy stops after two sweeps when there is one response.

## 4. Cross-validation error

Lowest RMSECV over 1 to 15 LVs (at that number of LVs), runs `20261206T1643*` and `T1644*`:

| Input | EPO | N-PLS | Ordinary PLS |
|---|---|---|---|
| Latent grid | no | 0.374 (4) | 0.380 (4) |
| Latent grid | yes | 0.375 (3) | 0.379 (3) |
| Height × ring, means | no | 0.338 (4) | 0.339 (3) |
| Height × ring, means | yes | 0.344 (4) | 0.340 (2) |
| (mean, SD) × height × ring | no | 0.315 (5) | 0.311 (3) |
| (mean, SD) × height × ring | yes | 0.321 (5) | 0.313 (2) |

The number of LVs for the rows: Ruben, at the elbow (notebook 25 section 2). Chosen on
6 December 2026, before any test box was opened:

| Input | EPO | LVs | AUC N-PLS | AUC PLS | Paired difference | Recall / precision (Youden) |
|---|---|---|---|---|---|---|
| Latent grid | no | 4 | 0.901 (0.853 to 0.936) | 0.887 | +0.014 (+0.002 to +0.033) | 0.87 / 0.77 |
| Latent grid | yes | 2 | 0.898 (0.850 to 0.935) | 0.889 | +0.010 (−0.003 to +0.025) | 0.82 / 0.79 |
| Height × ring, means | no | 4 | 0.930 (0.885 to 0.957) | 0.927 | +0.003 (−0.004 to +0.011) | 0.84 / 0.87 |
| Height × ring, means | yes | 3 | 0.920 (0.868 to 0.956) | 0.924 | −0.005 (−0.014 to +0.005) | 0.79 / 0.91 |
| (mean, SD) × height × ring | no | 4 | 0.955 (0.925 to 0.973) | 0.957 | −0.002 (−0.017 to +0.009) | 0.92 / 0.86 |
| (mean, SD) × height × ring | yes | 4 | 0.951 (0.922 to 0.973) | 0.958 | −0.007 (−0.027 to +0.008) | 0.87 / 0.90 |

Reading: a small gain on the grid (interval above 0 only without EPO, one of six comparisons),
none on the height-radius inputs. Best row stays ordinary PLS on height-radius mean + SD.
Grid: share of the squared weight on cells that lie in no fruit's body, LV 1 to 4: 0.01, 0.09,
0.91, 0.07 without EPO; 0.01, 0.08, 0.89, 0.10 with. LV 3 reads the background.
Grid with EPO: first set to 4 LVs, changed to 2 by Ruben the same day, after the AUC at 4 was
seen (0.898, the same). Reason: RMSECV 0.376 at 2, 0.375 at 3, 0.385 at 4, and LV 3 is background.

## 5. Where in the fruit the score comes from

**Whole model** (6 December 2026, notebook 24 section 5, the figure for Hugo). (mean, SD) × height
× ring, EPO, 4 LVs, one fit on the 315 fruit. Part of a feature = its regression coefficient ×
(mean in the bad fruit − mean in the healthy fruit). The 320 parts add up to the difference in
mean score. Example: coefficient −0.02, mean 1.5 lower in bad fruit: part +0.03.

| Bad fruit | Score difference | From heights 0.20 to 0.60, inner 5 of 8 rings |
|---|---|---|
| All (129) | 0.64 | 93 % |
| Without cavity (50) | 0.51 | 90 % |

Of 0.64, the means give 0.53 and the SDs 0.11. Lowest cosine of the map with one box left out:
0.96. The zone was set after seeing the map. It describes the fitted model; it is not a test.

**First LV only** (replaced as the meeting figure: Ruben, one component is not the chosen model,
and no number of LVs was chosen for the CT).

(mean, SD) × height × ring, one fit on the 315 fruit, latent with EPO and CT 32³ without (as the
PLS-DA rows); scratch, not in a notebook. Positive = more of it goes with non-consumable.

| | Mean | SD | Height peak | Ring peak | Lowest cosine, any one box left out | Cavity-free fruit (233, 50 non-consumable): mean, SD; cosine height, ring |
|---|---|---|---|---|---|---|
| Latent | −0.92 | +0.39 | 0.42 | 2 | 0.993 | −0.91, +0.41; 0.986, 0.991 |
| CT 32³ | −0.85 | +0.53 | 0.42 | 1 | 0.992 | −0.83, +0.56; 0.954, 0.953 |

Reading: darker and more uneven tissue around the core, about 0.20 to 0.55 of the body height.
"Darker" comes from the CT row; a latent value is not a density. Cavities alone do not make the
pattern. Limits: LV 1 only, features not scaled (so mean and SD weights also reflect their
spread), later LVs are corrections on the first and are not read this way.

## 6. Still to do

- Charter checks for the grid: core crop, random rotation of the test fruit.
- The runs were made from uncommitted code (`dirty: true`); repeat after the commit (1 minute).
