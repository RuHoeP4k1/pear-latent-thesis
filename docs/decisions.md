# Decisions

One row per decision that shapes the thesis. New decisions are added **only here**, newest at the top of their part.
Collected on 23 December 2026 from existing records; a reason that was never written down is `UNKNOWN`. The full wording up
to 23 December stays in `docs/log.md` ("Decided"). Dates are 2026.

Sources: LOG = `docs/log.md`; CH = `CHARTER.md`; PLS = `docs/methods_plsda.md`; RES = `docs/methods_resnet.md`;
CF = `docs/methods_counterfactuals.md`; NPLS = `docs/methods_npls.md`; OUT = `docs/outlier_rule.md`;
CV = `docs/cv_explained.md`; SEAL = `docs/sealed_test_protocol.md`; BOX = `docs/test_box_rule.md`. "s." = section.

## Conflicts still open

| Subject | What conflicts | Settled by |
|---|---|---|
| ResNet-18 in the sealed test | Decided 28 November and approved 18 December: one network on the 12 open boxes, 2 of them for early stopping. `HANDOFF.md` carries Claude's proposal to average the 4 fold networks (question 74). **The decision stands until Ruben changes it.** On 23 December Ruben remembered it as the 4 networks, which need no new training. The code for the one network is written (`pearlatent.resnet_final`: second recipe, seed 369) | Ruben, before the sealed test |
| Random encoder | `CHARTER.md` says dropped (Hugo, 29 October), but it is a control row in the final results and carries a claim (C03). When it came back: UNKNOWN. Ruben, 23 December, not sure: without it nothing shows that training the encoder helps, though that is fairly obvious | Ruben: a charter amendment, or drop the claim |
| Med3D and the stretch | *Checked 23 December (R59): with EPO the AUC is 0.960 against 0.968 and the tie with the latent stays. Claude proposes to leave the sealed test protocol as it is and to state this as a limit.* The reason for EPO on the latent rows only was that the other rows do not follow the stretch (27 November). At the 4 LVs chosen on 14 December Med3D does follow it (R56) | Ruben, before the sealed test |

## Question and scope

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 23 Dec | Grade 1 "separates only weakly (AUC 0.66), too weakly to detect reliably" | the interval 0.58 to 0.78 lies above 0.5 | "not separable" | Ruben | LOG, PLS s. 26 |
| 23 Dec | Only what blocks the work goes to Hugo; questions 21 and 63 become limits in the thesis; representation alignment dropped | UNKNOWN for the drop | open questions 21, 63, 72 | Ruben | LOG |
| 18 Dec | Grades are reported once, with three ordered binary models on the primary row; reference only | the old model started from a score that never had to separate grade 0 from 1 | cumulative-link model (notebook 12) | Ruben | PLS s. 26, CH |
| 14 Dec | Title stays "Latent space is all you need?"; the thesis answers no | UNKNOWN | | Ruben | `docs/claims.md` |
| 14 Dec | Deviation map and N-PLS core-crop and rotation checks dropped | the map was never started and concerns the grid; the height-radius rows do not depend on rotation | charter, Methods | Ruben | CH |
| 9 Nov | `binary_123` left out | training on it separates grade 0 from 1 no better | charter rule 6 | Ruben | CH, PLS s. 14 |
| 13 Oct | Consumable against non-consumable first, then browning and cavity | UNKNOWN | browning first | agreed with Hugo | CH, LOG |
| 13 Oct | No own self-supervised 3D training | GPU too small | planned extension | Hugo | LOG, CH |
| 6 Oct | Med3D is the one external model; no attention pooling, no 512-channel layer | UNKNOWN | | plan review | LOG |

## Fruit, labels and exclusions

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 23 Dec | `open_fruit` leaves out Hugo's 528 training fruit; notebook 32 follows, notebook 05 keeps them as a record, notebook 06 for the Step 0 comparison | the encoder has seen them | notebook 32 fitted its PCA on them | Ruben | commit 86a96be |
| 18 Dec | Generated pears: none excluded, `noisy` above 300 stray voxels, shape is no criterion, never used for fitting | noise outside the fruit is the problem; nothing is fitted on them | | Ruben | OUT s. 13 |
| 18 Dec | Cut check of the sealed fruit: 76 of 87 (2526) and 62 of 66 (2425) kept | same limit as the open fruit, before any score exists | | Ruben | OUT s. 12 |
| 14 Dec | E21 is healthy (was browning 3, cavity 3); H06 and G14 keep their grades | Hugo looked at the original radiograph again | grade in the label file | Hugo | PLS s. 25 |
| 14 Dec | E04 and H01 stay out, although Hugo says they seem rotten | straight sides and missing pieces | | Ruben | OUT s. 11 |
| 14 Dec | All kept fruit checked again; out only when the section at height 14 or 108 has a straight side: 315 becomes 305 fruit | misclassified fruit showed cuts missed in October | every neck cut out | Ruben | OUT s. 11 |
| 2 Nov | Five dark volumes and one with a stray object out (2425) | failed preprocessing; stray object | A36 was kept | Hugo and Ruben | OUT s. 10 |
| 26 Oct | Exclusion decided by eye, no flat-face cut-off | the PCA screen alone misses most cuts | | Ruben | LOG, OUT s. 9 |
| 23 Oct | A volume is excluded when the volume is faulty, never because the fruit is defective | a model must keep every real fruit, however damaged inside | | Ruben | OUT s. 1 |
| 13 Oct | Hugo's 528 training fruit out of all analysis, except one Step 0 comparison; his 66 test fruit sealed; his 66 validation fruit usable | the encoder has seen the 528 | | Ruben | LOG, CH rule 2 |
| 13 Oct | Rot fruit stay in | rot is hardly a problem in 2526 | | Hugo | CH rule 10 |

## Notebooks and writing

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 23 Dec | Notebooks 10, 11, 12, 14, 16, 17, 19, 20, 22, 24 go to `notebooks/archive/`; "notebook NN" keeps its number. Stretch and size: notebook 33, on 305 fruit | superseded or finished | | Ruben | this table |
| 23 Dec | The thesis spends little text on what was not done or not chosen | keep the weight on what was done | | Ruben | this table |

## Validation and statistics

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 18 Dec | Sealed test protocol approved: Youden as main cut-off, 0.92 is a threshold and not a pass mark, part B without criterion | fixed before the test; see the source per point | | Ruben | SEAL s. 6 |
| 27 Nov | AUC within thirds of real size reported beside the AUC | real size goes with defects | | Ruben | LOG, PLS s. 22 |
| 7 Nov | Box-mean and within-box split of the score dropped | repeats the within-box AUC; cannot separate a box effect from defect rate | check B | Ruben | CH rule 8 |
| 2 Nov | LVs by eye at the elbow of the mean RMSECV curve | the elbow is where more LVs leave the error the same; chosen by eye because it is convenient (Ruben, 23 December) | van der Voet test (23 Oct) | Ruben | CV s. 4 |
| 2 Nov | Youden cut-off beside 0.5 | 0.5 found only 73 % of the bad fruit | 0.5 only | Ruben | CV s. 4 |
| 21 Oct | Design A: 20 repeats of 4-fold box cross-validation, no inner split, one fit, test once. The slight optimism is stated | no inner split: one cross-validation to choose the hyperparameters is simpler, and is how Ruben's courses teach it (Ruben, 23 December) | nested design (13 Oct) | Ruben | LOG, CV s. 4 |
| 21 Oct | 20 repeats instead of 5 | 5 balanced partitions overlap strongly | 5 repeats | Ruben | BOX s. 6 |
| 13 Oct | Test boxes drawn at random (seed 369) among sets within ±30 %: F, J, M | principle agreed with Hugo; why not the ranking variant: UNKNOWN | "best 20, draw among them" | Ruben | LOG, CH rule 3 |
| 13 Oct | Intervals by bootstrap over whole boxes, paired for comparisons | fruit of one box are not independent | | Ruben | CV s. 6 and 7 |
| UNKNOWN | Split by box, never by fruit | fruit of one box share an orchard | | UNKNOWN | CH rule 1 |

## Features and models

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 14 Dec | LVs on 305 fruit: Med3D 7 to 4, CT 128³ without EPO 3 to 2, the rest unchanged | curves of the 305 fruit | | Ruben | PLS s. 25 |
| 14 Dec | EPO is fitted on healthy training fruit only | no defect signal can enter the removed direction | charter rule 9, now an exception | Ruben | CH rule 9, PLS s. 24 |
| 7 Dec | Height-radius rows centred, not scaled | small gain on the latent, and the LVs were chosen without scaling | question 54 | Ruben | PLS s. 12 |
| 6 Dec | N-PLS also on the height-radius inputs, with and without EPO | UNKNOWN | grid only | Ruben | NPLS s. 2, CH |
| 27 Nov | Stretch removed with EPO on the measured stretch factor, latent rows only; real size stays | stretch is an artefact of the rescaling, size is biology; the other rows do not follow the stretch | EPO on healthy PC 1 | Ruben | LOG, PLS s. 23 |
| 20 Nov | One SVM as a check, not a main row | a weighted sum of cells cannot form a spread | "SVM not added" (2 Nov) | Ruben | PLS s. 15 |
| 20 Nov | Core-only rows dropped | no gain, link with size worse | | Ruben | PLS s. 16 |
| 9 Nov | SD per height-radius bin added; later the primary row | found by looking, in a scratch run after the earlier rows had been seen. Primary because it performed best and the first look at the data showed clear bands (Ruben, 23 December); the height-radius idea itself is older and comes from rotation invariance (7 November). When: UNKNOWN | means only | Ruben | PLS s. 13 |
| 7 Nov | Height-radius bins as model rows | the maps showed the grades in a clear order; a ring mean does not depend on how the pear is turned | dropped on 10 Oct | Ruben | PLS s. 10 |
| 2 Nov | Tissue features and Med3D as comparison rows | UNKNOWN | | Ruben | PLS s. 4 and 5 |
| 26 Oct | Step 0 decodes `mu`, not `vae(x)` | `mu` is what the models use; `vae(x)` adds noise | | Ruben | LOG |
| 21 Oct | Penalised logistic regression dropped | does about what PLS-DA does here | | Ruben | LOG |

## ResNet-18

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 14 Dec | Second recipe beside Hugo's defaults: recomputed averages and augmentation; seeds 369, 370, 371 | the first run overfitted and its loss jumped | | Ruben | RES s. 11b, 11e |
| 14 Dec | Own learning rate for the grade thresholds | the old head could not call grade 1 or 2 | first grade head | Ruben | RES s. 11d |
| 9 Dec | Mixed precision with a gradient scaler | float32 does not fit in 8 GB | float32 | Ruben | RES s. 6a |
| 28 Nov | Sealed test: one network on the 12 open boxes, 2 for early stopping | same rule as PLS-DA, one fit on all 12 boxes | question 70 | Ruben | RES s. 12 |
| 27 Nov | Width 16, 2526 fruit only, `binary_23` first and grades second, early stopping on 2 validation boxes per fold | few fruit per fold; stays paired with PLS-DA; the stopping choice never sees the held-out boxes | | Ruben | LOG, RES |
| 13 Oct | ResNet-18 from scratch as the one trained network | shows what supervised training reaches on the same fruit | | Hugo | CH |

## Counterfactuals and generated pears

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 19 Dec | Work on the generated pears paused | until Ruben has spoken with Hugo | | Ruben | LOG |
| 17 Dec | Med3D is the CT judge that counts | the ResNet-18 calls almost every decoded pear healthy | Med3D and ResNet-18 | Ruben | CF s. 14 |
| 16 Dec | Pattern and weights w compared; measures fixed before decoding | the choice is shown, not assumed | pattern only | Ruben | CF s. 13 |
| 16 Dec | All 141 healthy and 47 bad pears without cavity | decoding takes 3 s per volume | 2 per box | Ruben | CF s. 7 |
| 16 Dec | The final ring model makes the edit, the judges stay per fold | editing needs no held-out box, judging does | fold models | Ruben | CF s. 3 |
| 16 Dec | `strong_90` dropped | looks like a cavity | | Ruben | CF s. 12 |
| 14 Dec | Browning one side of a healthy pear is the main direction; healing for completeness | gives bad pears with a known place and size of browning | whole-pear edits from the grid model | Ruben | CF s. 1 |

Smaller decisions on the counterfactuals: decision log in CF. On the ResNet-18: decision log in RES.

## Way of working

| Date | Decision | Reason | Replaced | Who | Source |
|---|---|---|---|---|---|
| 23 Dec | Thesis text in LaTeX in `thesis/`, not in git | UNKNOWN | | Ruben | this file |
| 23 Dec | Reviewers check settings against design A, not against a nested design | design A is the approved design | | Ruben | this file |
| 23 Dec | `CLAUDE.md` holds only what every session needs; facts in `docs/facts.md` | UNKNOWN | 186 lines | Ruben | LOG |
