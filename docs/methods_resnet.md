# Methods record: ResNet-18 baseline trained from scratch (runs 1 and 2)

Written 28 November 2026 for the rules fixed on 27 November, so the methods are not lost before
the thesis is written. The code is the reference: `src/pearlatent/resnet_baseline.py`, tests in
`tests/test_resnet_baseline.py`. Charter, Methods, holds the decisions in short.

**Status (28 November 2026): no results.** The code has run only as smoke runs on the Mac CPU
(1 epoch, a few fruit per box; section 11). Their numbers mean nothing and are not recorded
here. The full runs wait for the lab workstation.

## 1. Why this row

The one network trained from scratch in the thesis (Hugo, 13 October 2026; CLAUDE.md section 1).
The PLS-DA rows use fixed features (Hugo's latent, CT at 32³, tissue features, Med3D). The
ResNet-18 shows what a network reaches when it learns its own features from the 128³ CT of the
same fruit, with the same box folds. Charter prediction *(proposal)*: trained on about 185
fruit per fold, it does not beat the latent on grade 3; no prediction for grade 2.

Two runs (Ruben, 27 November 2026):

- **Run 1** (`--target binary`): trained on `binary_23` (defective ≥ 2), the same task as the
  PLS-DA rows, for the paired comparison. Grades afterwards from the ordinal step of
  notebook 12 on its output (section 8).
- **Run 2** (`--target grades`): trained on the `defective` grade 0 to 3 with a cumulative
  head (section 9). Question: can the network grade at all?

The two runs differ only in the label and the last layer; fruit, folds, validation boxes,
network, settings and seed are the same.

## 2. Fruit (fixed 27 November 2026)

- 315 open 2526 fruit: the 346 of the 12 open boxes minus the faulty volumes
  (`derived/volume_decisions.csv`, `docs/outlier_rule.md`), as for the PLS-DA rows. Grades:
  145 grade 0, 41 grade 1, 52 grade 2, 77 grade 3; 129 non-consumable (`binary_23` = 1).
- 2526 only, no 2425 fruit in the training (Ruben, 27 November 2026): the row stays paired with
  the PLS-DA rows, which were fitted on the same 315 fruit. Adding 2425 would make the ResNet
  the only row trained on two seasons, so a difference could come from the extra data.
- Test boxes F, J, M (87 fruit) are not loaded: they are not in the encoding manifest the fruit
  table starts from.

## 3. Folds (fixed 27 November 2026)

**Outer folds.** One partition only: repeat 1 of `derived/outer_folds_20/outer_folds.csv`,
4 folds of 3 boxes. PLS-DA gets 20 repeats (80 fits per number of LVs, under a second each);
one ResNet fit is a full network training, so 80 are too many (`docs/cv_explained.md`
section 5). Each fold trains a new network from random weights; nothing carries over between
folds. After the 4 folds every fruit has one out-of-fold prediction, from the network that
never saw its box.

**Validation boxes** (Ruben, 27 November 2026; question 66). Inside each fold, 2 of the 9
training boxes are set aside for early stopping, drawn once with seed 369 over the sorted box
names (`fold_plan`). The same 2 boxes serve every epoch of that fold. Rule checked in code
(`check_fold_plan`): every box is tested exactly once, and within a fold a box has one role.

| Fold | Test boxes | Validation boxes | Train / validation / test fruit |
|---|---|---|---|
| 1 | A B I | L N | 186 / 52 / 77 |
| 2 | C G N | D E | 188 / 50 / 77 |
| 3 | D E O | C H | 178 / 57 / 80 |
| 4 | H K L | D E | 184 / 50 / 81 |

D and E are the validation pair in folds 2 and 4 (the draw is random per fold); in fold 3,
where they are test boxes, they take no part in training or stopping.

**Why validation boxes and not the cross-validation curve** (Ruben chose the nested version).
The number of epochs plays the role the number of LVs plays for PLS-DA. Two ways were weighed:

- Validation boxes (chosen): the stopping choice never sees the held-out boxes, so the
  out-of-fold score is clean (nested). Cost: about 185 training fruit per fold instead of
  about 236.
- The design A way: train each fold on all 9 boxes for a fixed number of epochs and choose the
  epoch from the mean held-out loss over the 4 folds. Same scheme as the PLS-DA rows and more
  training fruit, but the choice sees the held-out boxes (slightly optimistic, as the LV
  choice is).

Both keep every box whole; the box rule does not decide between them.

**Training fruit per grade per fold** (training role only):

| Fold | Grade 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 1 | 83 | 20 | 27 | 56 |
| 2 | 80 | 27 | 33 | 48 |
| 3 | 94 | 25 | 28 | 31 |
| 4 | 75 | 22 | 34 | 53 |

20 to 27 grade 1 fruit per fold: the grade ≥ 1 threshold of run 2 rests on few fruit.

**Difference with Hugo's split** (`train_clf_3d.py`, `split_train_val_test_by_batch`). Hugo
splits within each box: per box about 10 % test, and the rest 2 to 1 into training and
validation (for 30 fruit: 3 test, 9 validation, 18 training). Every box, so every orchard,
is then in training, validation and test. His network therefore trains on more fruit (about
260 of the 433 scanned fruit), but his test fruit come from orchards seen in training, and his test set is
about 45 fruit from one split. Ours: no test fruit from a training orchard, and all 315 fruit
predicted once. Expect our score to be lower than a score on his split; it is the one
comparable with the PLS-DA rows.

## 4. Input

Each 128³ volume min-max scaled to [0, 1] per volume (`pooling.scale_minmax`, the same as
Hugo's `utils/volumes.py` `normalize_minmax`), one channel. Read from disk at every use
(8 MB per volume as float32). No augmentation: Hugo's `--augment` (random flips, affine,
gamma; needs torchio) is off by default in his script. No pseudo-labels: his
`--unlabeled_dir` is optional and this design has no unlabeled fruit. No correction for the
stretch to 128 voxels (section 12).

## 5. Network

Hugo's `ResNet3D` from `train_clf_3d.py` at commit 183112f, imported from his clone
(`import_hugo_resnet`, which refuses another commit), not copied (no licence file). Basic
residual blocks 2-2-2-2: the layout of ResNet-18. For a 128³ input (shapes checked on
28 November 2026):

| Part | Output (channels × grid) |
|---|---|
| Stem: 3³ convolution stride 1, batch norm, ReLU, 3³ max pooling stride 2 | 16 × 64³ |
| layer1 (2 blocks, stride 1) | 16 × 64³ |
| layer2 (2 blocks, stride 2) | 32 × 32³ |
| layer3 (2 blocks, stride 2) | 64 × 16³ |
| layer4 (2 blocks, stride 2) | 128 × 8³ |
| Global average pooling, dropout 0.2 | 128 numbers per fruit |
| Last layer `fc` | run 1: 2 outputs; run 2: cumulative head (section 9) |

**Width** (Ruben, 27 November 2026): 16 base channels, Hugo's default; the channels double at
each stage (16, 32, 64, 128). 2,073,618 parameters (run 1); 2,073,491 (run 2, whose head has
128 + 3 parameters instead of 128 × 2 + 2). A standard ResNet-18 width (64, 128, 256, 512)
has 33,140,802: 16 times as many, for about 185 training fruit per fold, and about 4 times
the activation memory per volume.

Batch normalisation (not Hugo's VAE's instance normalisation): in evaluation mode it uses the
statistics stored during training, so a fruit's prediction does not depend on the other fruit
in its batch.

## 6. Training (Hugo's defaults unless stated)

| Setting | Value | Source |
|---|---|---|
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4 | Hugo's defaults |
| Learning rate schedule | cosine from 1e-4 towards 0 over the maximum number of epochs | Hugo |
| Batch size | 16 | Hugo |
| Maximum epochs | 100 | Hugo |
| Early stopping | stop after 20 epochs without a lower validation loss | Hugo |
| First epoch that can be "best" | 11 | Hugo (see below) |
| Loss | run 1: cross-entropy on 2 classes (Hugo); run 2: section 9 | |
| Seed | 369, reset at the start of every fold | this project |
| Mixed precision | `--amp` with a gradient scaler, used for the full runs (section 6a) | Hugo's option; chosen by Ruben, 9 December 2026 |

**One epoch** = every training fruit through the network once. The training fruit are
shuffled and cut into batches of 16; after each batch the weights are updated once. Example,
fold 1: 186 training fruit = 11 batches of 16 and one of 10, so 12 weight updates per epoch.
After the epoch the 52 validation fruit go forward through the network only (no update) and
their mean loss is written to `log_fold1.csv`, with the training loss, the validation AUC on
`binary_23` and the learning rate.

**Best model.** The weights of the epoch with the lowest validation loss are kept. Hugo starts
watching the validation loss only after epoch 10 (his `pseudo_start_epoch`, which applies also
without pseudo-labels); kept, so the best model is never from the first 10 epochs. Example: if
the validation loss is lowest at epoch 34 and no epoch from 35 to 54 is lower, training stops
after epoch 54 and the weights of epoch 34 predict the 3 test boxes. The model is not refitted
on all 9 boxes afterwards: the number of epochs found with 7 training boxes would not transfer
to 9.

**Seed.** `seed_everything(369)` at the start of every fold, so a fold's result does not depend
on which folds ran before it. On the GPU some operations are not bitwise repeatable; a rerun
can differ slightly.

## 6a. Mixed precision on the workstation (Ruben, 9 December 2026)

The workstation GPU (Quadro RTX 4000) has 8.0 GB. The preflight on 9 December 2026 (Hugo's
defaults, batch 16, 128³ volumes) measured:

| Precision | Peak GPU memory | Seconds per training step | Full run (4 folds, at most 100 epochs) |
|---|---|---|---|
| float32 | 8.2 GB (does not fit; Windows spills into system memory) | 5.4 (run 1), 6.7 (run 2) | at most 8.0 and 9.9 hours |
| mixed precision | 4.3 GB | 0.35 (run 1), 0.39 (run 2) | at most 0.5 and 0.6 hours |

Decision: the full runs use `--amp` at batch 16. Batch 8 in float32 was rejected because it
changes Hugo's training settings; float32 at 16 was rejected because it runs at the edge of the
memory, 15 times slower. Network, batch size, optimiser and all other settings stay Hugo's.

Mixed precision computes most of the forward and backward pass in float16 (about 3 significant
digits, smallest normal number about 6e-5). A gradient smaller than that rounds to zero
(underflow) and the weight it belongs to stops learning. The gradient scaler
(`torch.amp.GradScaler`) prevents this: it multiplies the loss by a factor (start 65,536)
before the backward pass, so every gradient is 65,536 times larger, and divides the gradients
by the same factor before the update, so the update is unchanged. Example: a gradient of 1e-8
is 0 in float16, but 1e-8 × 65,536 = 6.6e-4 is kept, and dividing by 65,536 gives 1e-8 back in
float32. If a scaled gradient overflows (inf), the step is skipped and the factor halved.

Hugo's `train_clf_3d.py` at 183112f uses the same scaler with his `--amp`; he creates it anew
every epoch, here it is created once per fold, so the factor carries over between epochs (the
PyTorch recipe). Our `--amp` had no scaler before this date (found 2 December 2026, handoff).

## 7. Output of a run

In `results/<stamp>_resnet18_binary23/` (run 1) or `results/<stamp>_resnet18_grades/` (run 2),
outside git: `run.json` (all settings, git state, versions), `fold_plan.csv`,
`log_fold<k>.csv` per fold, `best_fold<k>.pth` (weights, never in git), and
`oof_predictions.parquet`: one row per fruit with box, grades, cause, outer fold, best epoch
and `probability` = the out-of-fold probability of `binary_23` = 1 (run 2: P(grade ≥ 2)).
Run 1 adds the files of section 8, run 2 those of section 9.

## 8. Run 1: ordinal step on the output (Ruben, 27 November 2026)

The network itself learns `binary_23` only. Grades come afterwards, exactly as for the PLS-DA
rows (notebook 12, `docs/methods_plsda.md` section 9): a cumulative logit model
(`pearlatent.ordinal`, `OrderedModel`, 4 parameters) on the one out-of-fold number per fruit.
For each outer fold it is fitted on the out-of-fold scores of the other 3 folds and predicts
this fold (`ordinal_step`). One partition, so no averaging over repeats.

Two scales of the score, to compare before one is chosen (question 67): the probability as
saved, and its log-odds log(p / (1 − p)). Reason: the cumulative logit model is linear in its
score; the PLS-DA prediction is roughly linear in the grade, but a network probability is
squeezed towards 0 and 1. Example: p = 0.5, 0.9, 0.99, 0.999 give log-odds 0, 2.20, 4.60,
6.91. On the probability scale the last three lie within 0.1 of each other; on the log-odds
scale they are about 2.3 apart each. Probabilities are clipped to [1e-6, 1 − 1e-6] before
the log-odds.

Files: `ordinal_predictions.parquet` (per fruit and scale: grade probabilities, assigned grade,
expected grade) and `ordinal_summary.csv` (section 10). Rerun on a copied run folder:
`--ordinal-for results/<run>`. Same limit as notebook 12: the score of a training fruit comes
from a network fitted partly on the held-out boxes; with 4 parameters the effect is small.

## 9. Run 2: the network trained on the grades (Ruben, 27 November 2026)

**Last layer.** Hugo's `fc` is replaced by a cumulative head (`cumulative_head`); the rest of
his network is unchanged (its forward pass ends in `self.fc(x)`). The head computes one score
per fruit from the 128 pooled numbers (a linear map without bias) and has 3 thresholds
t1 < t2 < t3. Its 3 outputs are log-odds:

    log-odds of (grade ≥ k) = score − t_k,   k = 1, 2, 3

so P(grade ≥ k) = 1 / (1 + exp(−(score − t_k))). It is the network form of the cumulative
logit model of notebook 12, where the score came from PLS-DA; here the network learns its own
score. Chosen over a 4-class output (Hugo's `output_size=4`), which treats the grades as
unordered: calling a grade 3 fruit grade 0 would count the same as calling it grade 2.

**Order of the thresholds.** Stored as t1 and two gaps: t2 = t1 + softplus(g1),
t3 = t2 + softplus(g2), softplus(g) = log(1 + exp(g)) > 0. So t1 < t2 < t3 always, and
P(≥ 1) ≥ P(≥ 2) ≥ P(≥ 3) for every fruit: no grade probability can be negative. Start:
t1 = 0 and g1 = g2 = 0, so thresholds 0, 0.693, 1.386; training moves them.

**Grade probabilities** are differences: P(0) = 1 − P(≥ 1), P(1) = P(≥ 1) − P(≥ 2),
P(2) = P(≥ 2) − P(≥ 3), P(3) = P(≥ 3).

Example (start thresholds, score 1.0): log-odds 1.0 − (0, 0.693, 1.386) = 1.000, 0.307,
−0.386; P(≥ 1, 2, 3) = 0.731, 0.576, 0.405; grade probabilities 0.269, 0.155, 0.172, 0.405
(sum 1). Assigned grade: the most probable, here 3. Expected grade: 0 × 0.269 + 1 × 0.155 +
2 × 0.172 + 3 × 0.405 = 1.71.

**Loss.** Each fruit gives 3 yes/no targets, one per threshold: grade ≥ 1, ≥ 2, ≥ 3. A grade 2
fruit has targets (1, 1, 0). The loss is the binary cross-entropy of each output against its
target, averaged over the 3 thresholds and the fruit (`cumulative_loss`). Example, the grade 2
fruit above: −log 0.731 = 0.313, −log 0.576 = 0.551, −log(1 − 0.405) = 0.519; mean 0.461. The
loss is lowest when P(≥ 1) and P(≥ 2) are near 1 and P(≥ 3) near 0. Early stopping uses this
loss on the validation boxes.

**Files.** `oof_predictions.parquet` holds per fruit `p_at_least_1` to `p_at_least_3`,
`p_grade_0` to `p_grade_3`, `assigned`, `expected_grade`, and `probability` = P(≥ 2), so its
`binary_23` AUC is read the same way as run 1's. `grade_summary.csv`: section 10.

## 10. What is reported

Written by the code now: the AUC per fold and pooled, and the grade metrics below. Still to
compute from the saved predictions, in a results notebook after the full runs: recall and
precision, the paired comparison and the bootstrap intervals.

- `binary_23`: ROC AUC of `probability` (run 1: P(binary_23 = 1); run 2: P(≥ 2)), with recall
  and precision beside it (CLAUDE.md section 7). Per fold and pooled over the 315 fruit.
- Grades, the metrics of notebook 12 (`pearlatent.ordinal.grade_summary`, the same function for
  run 1's ordinal step and run 2): error rate, error of always choosing the largest class,
  quadratic weighted kappa, Spearman correlation of the expected grade with the true grade,
  share within one grade, recall per grade. All fruit, and per cause with the grade 0 fruit
  beside each cause (charter rule 5).
- Paired comparison with the PLS-DA rows on the same fruit; interval by the bootstrap over
  boxes (`docs/cv_explained.md` section 6). Difference to state: a PLS-DA score is the mean of
  20 out-of-fold predictions; a ResNet score is one.

## 11. Runs

Smoke runs on the Mac CPU (1 epoch; numbers meaningless, only that the code runs end to end):

| Run folder (`results/`) | What |
|---|---|
| `20261127T150858Z_resnet18_binary23_smoke` | run 1, fold 1, 3 fruit per box, 18 s |
| `20261127T152800Z_resnet18_binary23_smoke` | run 1, 4 folds, 6 per box, ordinal step, 2 min |
| `20261127T163132Z_resnet18_grades_smoke` | run 2, 4 folds, 6 per box, 2 min |
| `20261127T163338Z_resnet18_binary23_smoke` | run 1 after the run 2 changes, fold 1 |

Full runs: none yet. Lab workstation preflight (9 December 2026): at most 0.5 hours (run 1)
and 0.6 hours (run 2) with `--amp` (section 6a).

## 11a. Cause of the loss spikes in run 1 (14 December 2026)

**Seen in run 1** (`20261209T174939Z_resnet18_binary23`, pooled AUC 0.891; per fold 0.897,
0.839, 0.935, 0.929): the validation loss jumps between epochs (fold 4: 0.30 at epoch 17, 7.93
at epoch 18, 0.32 at epoch 19), so the epoch that is kept depends partly on luck.

**Check** (`pearlatent.resnet_bn_check`, run `20261214T100624Z_resnet18_bn_check` on the lab workstation):
fold 2 trained again, 46 epochs, settings and seed of run 1. After every epoch the validation
loss was measured twice with the same weights: with the batch normalisation averages stored
during training, and with averages recomputed over the training fruit. Validation boxes D and E
(50 fruit); test boxes not loaded. Rule fixed before the run: spike = stored loss above 1.5
from epoch 11 on; removed = recomputed loss below 1.0 in that epoch.

| Epochs 11 to 46 | Stored averages (run 1) | Recomputed averages |
|---|---|---|
| Spikes | 7 | 0 (all 7 removed) |
| Median validation loss | 0.495 | 0.247 |
| Lowest validation loss | 0.229 | 0.180 |

**Conclusion.** The stored averages cause the spikes. Example, epoch 43: loss 10.90 stored,
0.29 recomputed, same weights. A smaller part is in the weights: at epochs 33 and 42 the
recomputed AUC also drops (0.767 and 0.807, against 0.89 to 0.98 in the other epochs). In most
epochs the AUC is nearly the same both ways, so the fix makes the probabilities and the choice of epoch
steadier; it need not raise the AUC much. One fold, one seed.

With recomputed averages the loss rises slowly after about epoch 30 (about 0.20 before, 0.30
after) while the training loss stays near 0.01 to 0.03: overfitting.

## 11b. Second recipe: recomputed averages and augmentation (Ruben, 14 December 2026)

Fixed after seeing run 1 overfit and spike; run 1 stays as the row "Hugo's defaults" and both
are reported. Changed against run 1:

1. `--recompute-bn`: after every epoch the batch normalisation averages are recomputed over the
   training fruit (batches of 16, plain mean, no weight update). This copy is validated, kept
   if it is the best, and predicts the test boxes. Early stopping so uses the recomputed loss.
2. `--augment`, training fruit only, drawn anew every epoch: flip with probability 1/2 along
   each of the two axes perpendicular to the stem, rotation up to 20 degrees about each axis,
   size 0.9 to 1.1. These are the ranges of Hugo's `--augment`. His random intensity change
   (gamma, 0.5 becomes 0.43 to 0.57) is left out: browning is itself a small density shift.
   Computed with PyTorch on the GPU (`augment_batch`), not with torchio. The averages of
   point 1 are computed on the fruit without augmentation, as the validation and test fruit are.

Checked on 48 random open fruit (14 December 2026): the share of tissue (voxels above 0.2)
that leaves the volume is 0.0 % in the median and 1.4 % at most. Limit: linear interpolation
smooths the augmented fruit slightly; validation and test fruit are not smoothed.

Everything else as run 1: fruit, folds, validation boxes, network, optimiser, at most 100
epochs, patience 20, first epoch kept 11. Run 2 uses the same recipe, so runs 1 and 2 still
differ only in the label and the last layer.

Memory on the lab workstation (14 December 2026): the first start of this recipe stalled (no epoch in 9
minutes). PyTorch held up to 8.0 GB although a step needs 4.4 GB. Two changes, neither of which
changes the calculation: augmentation one fruit at a time, and a limit of 0.69 of the GPU memory
(`pearlatent.device.limit_gpu_memory`; augmented step 1.52 s without, 0.71 s with, same loss).
The folder `20261214T104456Z_resnet18_binary23_bn_aug` is that stopped start, not a result.

Seeds: seed 369 first. `--seed 370` and `--seed 371` change the start weights, batch order and
augmentation, not the validation boxes. Whether they are run depends on GPU time, not on the
score of the first seed; each seed is reported by itself, with the spread.

## 11c. Result of run 1 with the second recipe, seed 369 (14 December 2026)

Run `20261214T112358Z_resnet18_binary23_bn_aug` on the lab workstation, 315 fruit, same folds as run 1.

| Fold | Test AUC run 1 | Test AUC second recipe | Highest validation loss after epoch 10, run 1 | Same, second recipe | Epoch kept |
|---|---|---|---|---|---|
| 1 | 0.897 | 0.931 | 5.95 | 0.50 | 13 |
| 2 | 0.839 | 0.924 | 4.57 | 0.26 | 27 |
| 3 | 0.935 | 0.965 | 4.36 | 0.41 | 25 |
| 4 | 0.929 | 0.971 | 7.93 | 0.25 | 53 |
| Pooled | 0.891 | 0.944 | | | |

No spikes (validation loss above 1.5) in any fold. The training loss stays at about 0.2 to 0.3
(run 1: below 0.1 by epoch 9), so the training fruit are no longer memorised. One seed; the
paired comparison with run 1 and the PLS-DA rows is still to do. Both changes were made at once,
so their separate effects are not known.

Starts that are not results: `20261214T104456Z_...` (stalled, stopped) and
`20261214T112001Z_...` (out of GPU memory in epoch 2). The second was solved with
`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, set in the PowerShell window; it changes memory
management only. The run ended with an error while printing the last table (Windows text
encoding), after all files were written.

## 11d. Run 2 with the second recipe, and a flaw in its grade head (14 December 2026)

Run `20261214T121426Z_resnet18_grades_bn_aug`, seed 369. AUC on `binary_23` from P(≥ 2): folds
0.948, 0.870, 0.963, 0.975; pooled 0.935. Its own grade table (kappa 0.711) has recall 0.000 for
grades 1 and 2.

**Flaw.** The thresholds learn at the rate of the network (1e-4) and hardly moved: the gaps were
0.69 to 0.71 in all folds (start 0.69). With two equal gaps below about 1.1 a middle grade is never
the most probable one. Example, gap 0.69: P(grade 1) is at most 0.17 for any score. So the run
could only call grade 0 or 3. The gaps were also wrong in the loss during training.

**Thresholds refitted** by the ordinal step of section 8 on its out-of-fold P(≥ 2), no new
training (probability scale; log-odds in the run folders):

| | Weighted kappa | Spearman | Error rate | Recall grade 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|---|
| Run 1, second recipe | 0.748 | 0.721 | 0.340 | 0.945 | 0.024 | 0.154 | 0.805 |
| Run 2, second recipe | 0.739 | 0.723 | 0.368 | 0.959 | 0.024 | 0.135 | 0.675 |

The PLS-DA rows of `docs/methods_plsda.md` section 9 went through the same ordinal model, but
their score is a mean over 20 partitions and the ResNet's comes from one; no intervals yet. Read
the two tables side by side, not as a ranking.

**Corrected head** (`--threshold-lr 0.01`, Ruben, 14 December 2026): the three thresholds get
their own learning rate, 0.01, without weight decay; same start, same cosine schedule, all else as
the run above. Test: on perfectly separated grades the old head calls only 0 and 3, the new one
all four. The flawed run stays on record.

## 11e. Final runs on the 305 fruit (14 December 2026, overnight on the lab workstation)

Rerun because the second cut check left 305 open 2526 fruit (`docs/outlier_rule.md` section 11)
and 2526_E21 was corrected to healthy. All runs printed `label corrected, 2526_E21` and
`without faulty volumes: 305` (141 / 42 / 48 / 74 of grades 0 to 3). Same folds and validation
boxes as before; `--amp` throughout. Smoke test first (fold 1, 3 epochs, all four settings):
passed, 12 to 25 s per epoch. The earlier runs on 315 fruit (sections 11a to 11d) are superseded
as results; their reasoning stands.

| Run folder (`results/`) | Settings | Fold 1 | 2 | 3 | 4 | Pooled AUC |
|---|---|---|---|---|---|---|
| `20261214T164832Z_resnet18_binary23_bn_aug` | second recipe, seed 369 | 0.953 | 0.944 | 0.976 | 0.980 | 0.959 |
| `20261214T182543Z_resnet18_binary23_bn_aug_seed370` | second recipe, seed 370 | 0.921 | 0.952 | 0.984 | 0.979 | 0.958 |
| `20261214T192048Z_resnet18_binary23_bn_aug_seed371` | second recipe, seed 371 | 0.947 | 0.924 | 0.973 | 0.962 | 0.944 |
| `20261214T205555Z_resnet18_binary23_bn` | recomputed averages only | 0.934 | 0.901 | 0.939 | 0.947 | 0.929 |
| `20261214T212957Z_resnet18_binary23` | Hugo's defaults (as run 1) | 0.930 | 0.912 | 0.941 | 0.936 | 0.923 |
| `20261214T173224Z_resnet18_grades_bn_aug_thresholds` | run 2, corrected head, seed 369; AUC from P(>= 2) | 0.956 | 0.916 | 0.982 | 0.980 | 0.960 |

Reading. Seed spread of the second recipe 0.944 to 0.959. The second recipe beats Hugo's defaults
in every fold with all three seeds (pooled gain 0.02 to 0.035, larger than the seed spread).
Recomputed averages alone add 0.006 (one seed each, below the seed spread): most of the gain is
the augmentation. Run 2 equals run 1 on `binary_23`. PLS-DA on the same 305 fruit (latent 0.971,
Med3D 0.968, `docs/methods_plsda.md` section 25) is a mean over 20 partitions, the ResNet one
partition: not a ranking until the paired bootstrap over boxes is done.

Grade metrics (ordinal step of section 8, probability scale; run 2 its own head):

| Run | Weighted kappa | Spearman | Recall grade 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|
| Second recipe 369 | 0.808 | 0.763 | 0.943 | 0.048 | 0.104 | 0.811 |
| Second recipe 370 | 0.787 | 0.756 | 0.943 | 0.048 | 0.125 | 0.811 |
| Second recipe 371 | 0.770 | 0.714 | 0.950 | 0.071 | 0.125 | 0.770 |
| Recomputed averages only | 0.714 | 0.710 | 0.972 | 0.024 | 0.083 | 0.716 |
| Hugo's defaults | 0.716 | 0.702 | 0.965 | 0.000 | 0.083 | 0.703 |
| Run 2, own corrected head | 0.773 | 0.778 | 0.965 | 0.000 | 0.104 | 0.824 |

Corrected head: gaps between the thresholds widened from 0.69 to 0.86 to 1.43 (all folds), so it
can now call grade 2 (5 of 48) but still calls no fruit grade 1. Its 4 x 4 table (true grade by
row, assigned grade by column): 0: 136 / 0 / 1 / 4; 1: 34 / 0 / 4 / 4; 2: 13 / 0 / 5 / 30;
3: 7 / 0 / 6 / 61. Training on the grades adds nothing over run 1 plus the ordinal step. Claude advises not to
tune the head further, since that would be done after seeing these numbers (`docs/log.md`, question 73).

4 x 2 tables (Youden cut-off on each run's own pooled out-of-fold score; so slightly optimistic,
same for every model). Called non-consumable, of grade 0 / 1 / 2 / 3:

| Run | Cut-off | Grade 0 | 1 | 2 | 3 | Recall grade 2+3 | Specificity grade 0+1 |
|---|---|---|---|---|---|---|---|
| Second recipe 369 | 0.532 | 5/141 | 9/42 | 40/48 | 69/74 | 0.89 | 0.92 |
| Second recipe 370 | 0.565 | 3/141 | 4/42 | 36/48 | 63/74 | 0.81 | 0.96 |
| Second recipe 371 | 0.502 | 4/141 | 5/42 | 36/48 | 65/74 | 0.83 | 0.95 |
| Recomputed averages only | 0.335 | 7/141 | 10/42 | 36/48 | 67/74 | 0.84 | 0.91 |
| Hugo's defaults | 0.339 | 9/141 | 12/42 | 36/48 | 68/74 | 0.85 | 0.89 |
| Run 2, P(>= 2) | 0.376 | 5/141 | 13/42 | 38/48 | 71/74 | 0.89 | 0.90 |

The Youden cut-off picks a different balance per run, so rank by AUC, not by these tables. The
misses are in grade 2 (8 to 12 of 48 called consumable). Printed on the lab workstation from
`oof_predictions.parquet` with `pearlatent.plsda.youden_cutoff`; the run folders are
on the Mac too (seen 23 December 2026).

## 12. Limits and open points

- One partition: the score depends on which boxes share a fold; the spread across repeats that
  PLS-DA shows is not available.
- Stretch: the network sees the 128³ volumes with the stretch to 128 voxels built in; the
  stretch EPO of the latent rows (`docs/methods_plsda.md` section 23) has no counterpart here.
  Check afterwards with `pearlatent.stretch_check` on its healthy-fruit scores (question 69).
- Grade 1: 20 to 27 training fruit per fold (section 3).
- Sealed test boxes F, J, M (Ruben, 28 November 2026): one network, trained on the 12 open
  boxes, with 2 of them as validation boxes for early stopping (drawn with seed 369, as in the
  folds), predicts the test boxes once. Not the mean of the 4 fold networks. Same rule as the
  PLS-DA rows (one fit on all 12 boxes). In the code since 23 December 2026 (section 13).
- Ordinal step scale (probability or log-odds): question 67.

## 13. The network of the sealed test (code of 23 December 2026, not trained yet)

`pearlatent.resnet_final`. Settings are read from the run of the second recipe with seed 369 (section 11e). Seed 369 gives
validation boxes K and L (51 fruit, 12 not consumable); the other 10 boxes train (254 fruit, 110 not
consumable). **Limit:** 12 bad fruit is few to choose the epoch on. The boxes are not redrawn for that reason.

Trained on the lab workstation, on open fruit only. The sealed fruit are predicted on the Mac by
`pearlatent.sealed_test`, which stops before it reads anything sealed when the network is missing.

Cut-off: Youden on the out-of-fold probabilities of the cross-validation run (0.532). Those networks trained on 7 boxes, this
one on 10, so the cut-off may fit it less well; the AUC does not depend on it.

Rehearsal on open boxes A, B and I (`20261223T105236Z_sealed_test_rehearsal`): the saved network of fold 1 gives the
same probabilities on the Mac as on the lab workstation (largest difference 2.6e-6).

## Decision log

| Date | Decision | By |
|---|---|---|
| 13 Oct 2026 | ResNet-18 from scratch as the one trained network; architecture of Hugo's `train_clf_3d.py` | Hugo |
| 29 Oct 2026 | Width, epochs, batch size for Ruben to decide | Hugo |
| 27 Nov 2026 | Width 16 (Hugo's default) | Ruben |
| 27 Nov 2026 | 2526 fruit only, no 2425 | Ruben |
| 27 Nov 2026 | Run 1 on `binary_23`; ordinal step of notebook 12 on its output | Ruben |
| 27 Nov 2026 | Run 2 on the `defective` grades, cumulative head | Ruben |
| 27 Nov 2026 | Early stopping on 2 whole validation boxes per fold (nested), not on the cross-validation curve | Ruben |
| 28 Nov 2026 | Sealed test: one network trained on the 12 open boxes (2 as validation boxes), not the 4 fold networks | Ruben |
| 9 Dec 2026 | Full runs with mixed precision (`--amp`) and a gradient scaler: float32 at batch 16 does not fit in the 8 GB of the workstation GPU (section 6a) | Ruben |
| 14 Dec 2026 | Second recipe beside run 1: recomputed batch normalisation averages and augmentation without intensity change (section 11b); run 2 uses it too; one seed first | Ruben |
| 14 Dec 2026 | Run 2 repeated once with a separate learning rate for the grade thresholds (section 11d) | Ruben |
| 14 Dec 2026 | Final ResNet runs on the 305 fruit: second recipe with seeds 369, 370, 371; recomputed averages only; Hugo's defaults; run 2 with the corrected head (section 11e) | Ruben |
