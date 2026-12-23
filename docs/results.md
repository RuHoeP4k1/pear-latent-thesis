# Results

One row per result that the thesis can use. Written 23 December 2026. New results are added here; the reasoning
stays in the methods records. Used by `docs/claims.md` (claim IDs C..).

**How to read it**
- **Fruit:** unless stated, the 305 open 2526 fruit, 12 boxes (grades 0 / 1 / 2 / 3: 141 / 42 / 48 / 74; 122 non-consumable).
- **Score:** AUC on `binary_23` (defective 2 or 3), 20 repeats of 4-fold box cross-validation, mean of the 20
  out-of-fold predictions. Brackets: 95 % interval, 2,000 bootstrap draws over boxes, seed 369. The number of LVs was
  chosen on the same curves, so these scores are slightly optimistic (`docs/cv_explained.md` section 4).
- **Config:** `params` in the `run.json` of the run folder. Runs are in `results/`, unless a path is given.
- **Commit:** from `run.json`. **dirty** = saved while git had uncommitted or untracked files; which ones is UNKNOWN.
- **Checked:** *yes* = recomputed or read from the saved output on 23 December 2026. *Docs only* = copied from
  the record named, output not opened.
- Numbers on 315 fruit from before 14 December are superseded (`docs/methods_plsda.md` sections 7 to 24), except the
  rows marked "315 fruit", which were never repeated.

## 1. Is browning kept in the reconstruction? (Step 0)

Script `pearlatent.encode_run`, notebook 06. Run `derived/latents/hugo_vae/20261013T171306Z_hugo_vae`, commit 0c9052f, dirty.

| ID | Result | Fruit | Output | Checked |
|---|---|---|---|---|
| R01 | Reconstruction error, mean: MAE 0.0028, SSIM 0.9895, PSNR 35.51 | Hugo's 66 validation fruit of 2425 | `reconstruction.parquet` | yes |
| R02 | Core darkening kept in the reconstruction, browning only: grade 1 0.87 (0.53 to 0.97), grade 2 1.01 (0.83 to 1.15), grade 3 0.96 (0.90 to 1.07). 1 = fully kept | 40 / 18 / 29 against 141 of grade 0 | table in notebook 06, not saved to a file | yes, notebook run again |

## 2. Main comparison

Scripts `pearlatent.final_rows_run` (rows without EPO), `pearlatent.epo_stretch_run` (latent rows with EPO),
`pearlatent.audit_run` (R13, R14). Commit d094a73. Output: `predictions.parquet` and `scores.json`; for the audit
`rows/*.npy`. Record: `docs/methods_plsda.md` section 25.

| ID | Representation | LVs | AUC | Primary row minus this | Run | Checked |
|---|---|---|---|---|---|---|
| R03 | **Latent height-radius mean + SD, EPO (primary)** | 2 | 0.971 (0.962 to 0.980) | | `20261214T161247Z_plsda_binary23_hugo_vae_hr_sd_epo_stretch`, dirty | yes |
| R04 | Med3D | 4 | 0.968 (0.943 to 0.984) | +0.002 (−0.015 to +0.031) | `20261214T161144Z_plsda_binary23_med3d` | yes |
| R05 | Tissue features (10) | 7 | 0.959 (0.933 to 0.976) | +0.012 (−0.002 to +0.032) | `20261214T161143Z_plsda_binary23_tissue_features` | yes |
| R06 | CT 32³ height-radius mean + SD | 3 | 0.951 (0.936 to 0.965) | +0.020 (+0.004 to +0.037) | `20261214T161147Z_plsda_binary23_ct_32_hr_sd` | yes |
| R07 | Latent height-radius mean, EPO | 2 | 0.946 (0.910 to 0.974) | +0.024 (+0.005 to +0.056) | `20261214T161232Z_plsda_binary23_hugo_vae_hr_epo_stretch`, dirty | yes |
| R08 | CT 32³ height-radius mean | 3 | 0.919 (0.888 to 0.944) | +0.052 (+0.026 to +0.082) | `20261214T161145Z_plsda_binary23_ct_32_hr` | yes |
| R09 | Latent grid, EPO | 3 | 0.906 (0.850 to 0.945) | +0.065 (+0.026 to +0.118) | `20261214T161217Z_plsda_binary23_hugo_vae_epo_stretch`, dirty | yes |
| R10 | CT 32³ grid | 5 | 0.851 (0.795 to 0.899) | +0.120 (+0.073 to +0.173) | `20261214T161142Z_plsda_binary23_ct_32` | yes |
| R11 | Latent height-radius mean + SD, no EPO | 3 | 0.968 (0.955 to 0.981) | +0.002 (−0.005 to +0.012) | `20261214T161146Z_plsda_binary23_hugo_vae_hr_sd` | yes |
| R12 | Latent height-radius mean 0.945 (0.911 to 0.971) and grid 0.906 (0.851 to 0.946), both no EPO | see run | | +0.025, +0.065 | `20261214T161144Z_plsda_binary23_hugo_vae_hr`, `20261214T161141Z_plsda_binary23_hugo_vae` | yes |
| R13 | CT 128³ height-radius mean + SD, EPO | 2 | 0.952 (0.930 to 0.969) | +0.019 (−0.002 to +0.044) | `20261214T161248Z_audit`, dirty | yes |
| R14 | Random encoder, height-radius mean + SD, EPO (control) | 2 | 0.870 (0.809 to 0.910) | +0.100 (+0.061 to +0.159) | `20261214T161248Z_audit`, dirty | yes |

**The dirty rows can be trusted for their numbers:** on 23 December the predictions of R03, R07, R09, R13 and R14 were
computed again with the committed code (86a96be). The largest difference per fruit is below 1e-14.

## 3. Cut-off, grades and cause (primary row R03)

| ID | Result | Fruit | Script, output | Checked |
|---|---|---|---|---|
| R15 | Youden cut-off 0.340: 111 of 122 bad fruit found, 16 of 183 good fruit called bad. At 0.5: 95 of 122 and 3 of 183 | 305 | R03 `scores.json` | yes |
| R16 | Called bad at the Youden cut-off, grade 0 / 1 / 2 / 3: 7 of 141, 9 of 42, 41 of 48, 70 of 74 | 305 | R03 `predictions.parquet`, notebook 29 | yes |
| R17 | AUC against grade 0, no cavity: browning 1 0.68 (0.60 to 0.77), browning 2 0.94 (0.88 to 0.98), browning 3 0.99 (0.97 to 1.00) | 40 / 18 / 29 against 141 | R03 `predictions.parquet` | yes |
| R18 | AUC between neighbouring grades: 0 and 1 0.68 (0.60 to 0.78), 1 and 2 0.91 (0.85 to 0.95), 2 and 3 0.68 (0.57 to 0.77) | 305 | R03 `predictions.parquet`, notebook 29 | yes |
| R19 | Browning ≥ 2 without cavity against cavity ≥ 2: latent 0.80 (0.68 to 0.90), share of air alone 0.93 (0.87 to 0.97) | 47 against 57 | `pearlatent.audit_run`, `20261214T161248Z_audit/defect_type/` | yes |
| R20 | Three ordered models: grade ≥ 1 0.888 (0.841 to 0.931), ≥ 2 0.971, ≥ 3 0.907 (0.862 to 0.946). Grade 0 against 1 with the ≥ 1 model: 0.66 (0.58 to 0.78). Weighted kappa 0.834, right grade 68 % | 305 | `pearlatent.ordered_binary_run`, `20261218T103945Z_ordered_binary_hugo_vae_hr_sd_epo_stretch`, c6c47d3, dirty | yes |
| R21 | Browning 1 against grade 0, no cavity, on the CT: 128³ with EPO 0.72, 128³ without EPO (2 LVs) 0.74, 32³ 0.67. CT minus latent: +0.042 (−0.027 to +0.124), +0.059 (−0.002 to +0.133), −0.005 (−0.058 to +0.062) | 40 against 141 | `20261214T161248Z_audit/rows/`; differences new on 23 December, no script in the repository | yes |

## 4. Do the results depend on the choices?

Run `20261214T161248Z_audit` (`pearlatent.audit_run`, d094a73, dirty), notebook 26, unless stated.

| ID | Result | Output | Checked |
|---|---|---|---|
| R22 | Labels shuffled inside boxes: mean within-box AUC 0.505 | `checks.json` | yes |
| R23 | All 346 open fruit, faulty volumes included: 0.959 | `checks.json` | yes |
| R24 | Without fruit with browning 3 and cavity 3: 0.963 (291 fruit) | `checks.json` | yes |
| R25 | With E04 and H01 back in (307 fruit): 0.961 | output file UNKNOWN | docs only (`docs/methods_plsda.md` section 25) |
| R26 | E21 with the grade of the label file: 0.968 | `20261214T154739Z_plsda_binary23_hugo_vae_hr_sd_epo_stretch`, 9f4f35e, dirty | yes |
| R27 | EPO fitted on healthy fruit 0.971, on all fruit 0.971, on all at equal grade 0.970, real size not held equal 0.968 | `epo_variants.parquet` | yes |
| R28 | LVs chosen inside the training boxes instead of by eye: 0.971 | `classifiers.parquet` | yes |
| R29 | Other classifiers minus PLS-DA, six rows: ridge, logistic regression and SVM between −0.018 and +0.009. On Med3D logistic regression and SVM are lower, both −0.010 (−0.021 to −0.001 and −0.018 to −0.001) | `classifiers.parquet` | yes |
| R30 | One repeat instead of the mean of 20: 0.969 on average | `classifiers.parquet` | yes |
| R31 | Within-box AUC of the primary row 0.976 | R03 `predictions.parquet` | yes |
| R32 | Partial link of the score with the stretch in healthy fruit, before and after EPO: 0.20 to 0.05 (−0.14 to +0.23); with real volume 0.41 to 0.36 (+0.23 to +0.51) | R03 `scores.json` | yes |
| R33 | Real volume alone: AUC 0.795 (0.720 to 0.864) | `20261223T103248Z_stretch_check/size_auc.parquet`, d3106be, dirty (315 fruit: 0.787, `20261127T144545Z_stretch_check`) | yes |
| R56 | Partial link of the **Med3D** score with the stretch in healthy fruit: −0.42 (−0.62 to −0.18) at 4 LVs. On 315 fruit at 7 LVs: −0.12 (−0.30 to +0.12). On the same 305 fruit at 7 LVs: −0.15 (−0.32 to +0.07), so the change comes from the LVs | `20261223T103248Z_stretch_check/stretch_check.parquet`, notebook 33; the 7 LV value on 305 fruit is a scratch check, not saved | yes |

## 5. Another season (2425)

Models of 2526 on Hugo's 61 usable validation fruit: 32 good, 29 bad (grades 30 / 2 / 1 / 28). `20261214T161248Z_audit/transfer_2425.parquet`.

| ID | Row | AUC | Good called bad, Youden / 0.5 | Bad found, Youden / 0.5 | Checked |
|---|---|---|---|---|---|
| R34 | Primary | 0.997 | 10 / 4 of 32 | 29 / 29 of 29 | yes |
| R35 | Med3D | 0.990 | 3 / 3 | 29 / 29 | yes |
| R36 | CT 32³ height-radius mean + SD | 0.994 | 5 / 2 | 29 / 29 | yes |
| R37 | Tissue features | 0.871 | 17 / 8 | 27 / 26 | yes |

## 6. ResNet-18 trained from scratch

`pearlatent.resnet_baseline`, commit 1bda219. **One** partition, so not directly comparable with the mean of 20 above; the
paired comparison (R57) uses the same partition for both. Record: `docs/methods_resnet.md` section 11e. Output `oof_predictions.parquet`.

| ID | Settings | AUC | Run | Checked |
|---|---|---|---|---|
| R38 | Second recipe, seed 369 | 0.959 (0.940 to 0.974) | `20261214T164832Z_resnet18_binary23_bn_aug` | yes |
| R39 | Second recipe, seed 370 | 0.958 (0.935 to 0.975) | `20261214T182543Z_resnet18_binary23_bn_aug_seed370` | yes |
| R40 | Second recipe, seed 371 | 0.944 (0.909 to 0.966) | `20261214T192048Z_resnet18_binary23_bn_aug_seed371` | yes |
| R41 | Recomputed averages only | 0.929 (0.886 to 0.957) | `20261214T205555Z_resnet18_binary23_bn` | yes |
| R42 | Hugo's defaults | 0.923 (0.879 to 0.953) | `20261214T212957Z_resnet18_binary23` | yes |
| R43 | Trained on the grades: AUC from P(≥ 2); weighted kappa 0.773; no fruit called grade 1 | 0.960 (0.944 to 0.976) | `20261214T173224Z_resnet18_grades_bn_aug_thresholds` | yes |

| ID | Primary latent row minus ResNet-18, same fruit, same partition (latent AUC on it 0.971) | Output | Checked |
|---|---|---|---|
| R57 | Seed 369 +0.012 (−0.006 to +0.034); seed 370 +0.013 (−0.005 to +0.036); seed 371 +0.027 (+0.003 to +0.064); recomputed averages only +0.043 (+0.013 to +0.087); Hugo's defaults +0.048 (+0.021 to +0.092); trained on the grades +0.011 (−0.005 to +0.027). With the latent mean of 20: the same within 0.001 | notebook 29 section 4, not saved | yes |
| R58 | Partial link of the ResNet-18 score with the stretch in healthy fruit: −0.05 to −0.16 over the six runs, every interval contains 0 | scratch check of 23 December, not saved | yes |

## 7. Extra model rows

| ID | Result | Run | Checked |
|---|---|---|---|
| R59 | Med3D **with EPO** on the stretch, 4 LVs, a check beside the Med3D row, also in the sealed test: AUC 0.960 (0.928 to 0.979); minus without EPO −0.008 (−0.021 to +0.004). Link with the stretch −0.42 to −0.10 (−0.26 to +0.11), with the stalk +0.28 to −0.09 (−0.32 to +0.08). Primary latent row minus this +0.011 (−0.010 to +0.046) | `pearlatent.epo_stretch_run --rows med3d`, `20261223T105101Z_plsda_binary23_med3d_epo_stretch`, 94d3f0e, dirty; the last difference is not saved | yes |
| R44 | N-PLS with the LVs chosen on 315 fruit. Grid 0.911, with EPO 0.914; means 0.950, with EPO 0.938; mean + SD 0.969, with EPO 0.967. N-PLS minus PLS-DA between −0.008 and +0.008, every interval contains 0. **Ruben has not looked at the curves on 305 fruit** | `pearlatent.npls_run`, six runs `20261214T161450Z` to `161516Z_npls_binary23_*`, d094a73, dirty, `predictions.npy` | yes |
| R45 | Interval PLS, **315 fruit**: heights 1, 2, 4, 5, 7, 10, 11, 3 LVs, AUC 0.966; the selection was made on the same boxes | `20261122T162303Z_ipls_selection_hugo_vae_hr_sd`, 40e97f7, `scores.json` | yes |
| R46 | SD of the CT inside the fruit, **315 fruit**: grade 0 against browning 1, no cavity 0.82 (0.74 to 0.90); the same SD in the latent 0.50 (0.40 to 0.60). Measure found by trying. The 0.82 is mostly air around the seeds: without air 0.61 (`docs/methods_plsda.md` section 13, scratch check) | notebook 15, `20261109T171633Z_interior_spread/summary.parquet`, d451c6b | yes |

## 8. Counterfactual pears

`pearlatent.wedge_edit_run` and `pearlatent.wedge_compare`, run `derived/wedge_edits/20261216T101741Z_wedge_edits`, commit
956f834, dirty, notebook 27. 141 healthy and 47 bad pears without cavity. Record: `docs/methods_counterfactuals.md` section 18.

| ID | Result | Output | Checked |
|---|---|---|---|
| R47 | Healthy pears browned over 360°, Med3D flips: 99 of 136 along the pattern (73 %), 59 along w (43 %); difference 29 percentage points (21 to 36) | `scores.parquet` | yes |
| R60 | R47 and R48 with **Med3D with EPO** as the judge (check, 23 December): healthy pears 74 of 140 along the pattern (53 %), 41 along w (29 %), difference 24 points (16 to 31); bad pears 19 of 24 against 17, 8 points (0 to 22). Same direction, fewer flips. Not done for the control (R53) and the narrower edits | scratch check on the saved Med3D features, not saved; without EPO it gives the saved scores exactly | yes |
| R48 | Bad pears healed, Med3D flips: 25 of 32 (78 %) against 22 (69 %); 9 percentage points (2 to 20) | `scores.parquet` | yes |
| R49 | Distance to real grade 3 pears after decoding: unedited 5.88, pattern 4.83, w 4.90; pattern minus w −0.07 (−0.13 to −0.01). In the latent: 3.99, 3.10, 3.09; +0.02 (−0.01 to +0.04) | `compare_plausibility.parquet` | yes |
| R50 | The same distance for real grade 3 pears: latent 3.02, decoded 4.06 | output file UNKNOWN | docs only |
| R51 | Body volume at 360°, healthy pears: +0.95 % (pattern), +0.93 % (w) | `compare_body.parquet` | yes |
| R52 | CT inside the edited region gets lighter along w in 89 % of the healthy pears, along the pattern in 65 %; mean +0.0018 and +0.0004 | `ct_change.parquet` | yes |
| R53 | Control (same size of change in the wrong rings): Med3D calls 25 of 141 healthy pears bad, against 5 of 141 decoded without an edit | `scores.parquet` | yes |
| R54 | The ResNet-18 cannot judge decoded pears: 37 of 47 bad pears at or above its cut-off on the real CT, 1 of 47 after decoding | `scores.parquet` | yes; section 14 says 36, because one pear lies exactly on the cut-off and was counted as below |

## 9. Hugo's generated pears (paused)

| ID | Result | Run | Checked |
|---|---|---|---|
| R55 | 1,856 of 6,000 (31 %) have more than 300 bright voxels outside the fruit; real pears 2 of 940 | `pearlatent.synthetic_run`, `derived/synthetic/20261218T163708Z_check_med3d/stray.parquet`, 22caa62, dirty | yes |

## 10. Not there yet

| Result | Waits for |
|---|---|
| Sealed test (boxes F, J, M; Hugo's 66 test fruit) | ResNet row, then Ruben's go. No sealed prediction exists |
| Generated pears: scores, precision and recall, FID | the talk with Hugo |
