# Protocol of the sealed test

Draft of 14 December 2026, **approved by Ruben on 18 December 2026** (section 6). It is committed
before any test fruit is looked at; after that it is not changed.

## 1. What is tested

- **Part A:** 2526 boxes F, J and M (87 scanned fruit), never used so far. The main test.
- **Part B:** Hugo's 66 test fruit of 2425. Reported separately, as a check on another season.

## 2. The models, frozen

Fitted once on the 305 open 2526 fruit, with the LVs of `docs/methods_plsda.md`, section 25.

| Role | Row | LVs | EPO | Scaled |
|---|---|---|---|---|
| **Primary** | latent height-radius mean + SD | 2 | yes | no |
| Comparison | Med3D | 4 | no | yes |
| Comparison | 10 tissue features | 7 | no | yes |
| Comparison | CT 128³ height-radius mean + SD | 2 | yes | no |
| Comparison | CT 32³ height-radius mean + SD | 3 | no | no |
| Comparison | ResNet-18, one network on the 12 open boxes | | | |

Target `binary_23` (defective 2 or 3). The random encoder and the other latent and CT rows are not
tested.

**Cut-off:** Youden from the out-of-fold predictions of each row, frozen; 0.3398 for the primary
row. 0.5 is reported beside it. Nothing is tuned on the test fruit.

## 3. When the test agrees with cross-validation

One threshold, set before the test, for the primary row on part A: **AUC of at least 0.92.** At or
above it the test is consistent with cross-validation; below it, the cross-validation was too
optimistic. It is not read as a pass or a fail.

This is the 2.5 % limit of what 3 boxes give when the model is as good as in cross-validation
(`scripts/sealed_test_limits.py`: boxes redrawn from the 12 open ones):

| | 2.5 % | Median | 97.5 % |
|---|---|---|---|
| **AUC** | **0.919** | 0.975 | 0.999 |
| Bad fruit found, Youden | 0.68 | 0.92 | 1.00 |
| Good fruit called bad, Youden | 0.00 | 0.08 | 0.26 |
| Bad fruit found, 0.5 | 0.50 | 0.78 | 0.95 |
| Good fruit called bad, 0.5 | 0.00 | 0.00 | 0.08 |

Recall and good fruit called bad are reported against these ranges but are no criterion: with 3
boxes they vary too much. Below 0.92 the thesis says that the cross-validation was too optimistic.
The result is reported whatever it is.

The other rows are reported with the paired difference, **not ranked**: 3 boxes cannot separate
rows that tie in cross-validation. No row becomes primary because of the test.

Part B has no criterion. Expected from the validation fruit: high AUC, too many good fruit called bad.

## 4. Order of work

1. ResNet-18 finished on the 305 fruit; this protocol approved and committed.
2. One script, rehearsed on open boxes: it holds out three open boxes as if they were sealed.
3. Cut check of the sealed fruit by Ruben, on the same sheets as the open fruit, with the limits of
   `docs/outlier_rule.md`, section 11. No grades, no scores. The list is saved and committed as a
   count before step 4. The same check for the 66 fruit of 2425.
4. Tissue features and Med3D features computed for the sealed fruit (the latents exist).
5. Ruben says go. The script runs once and saves everything.

## 5. Reported

- AUC, with an interval from redrawing fruit (3 boxes are too few to redraw boxes);
- recall, precision and good fruit called bad, at both cut-offs;
- recall per grade, and by cause (browning only, cavity only, both);
- the same for all fruit, without the cut check;
- part B per storage group.

If the script fails with an error, the error is fixed and it runs again; the reason is written down.
A disappointing result is no reason to run it again.

## 6. Approval (18 December 2026)

Approved by Ruben on 18 December 2026, with these choices:

- **Main cut-off: Youden** from the out-of-fold predictions (0.3398 for the primary row); 0.5 beside it.
  This settles the point left open in `docs/methods_plsda.md`, section 24.
- **ResNet-18 on the test: 2 of the 12 open boxes kept apart for early stopping**, as in
  cross-validation (Ruben: "our epoch methods are sound"). Not waiting for Hugo; question 6 of the mail
  of 14 December is dropped.
- **0.92 is a threshold, not a pass mark** (section 3). Ruben finds the level somewhat arbitrary: the
  value comes from the box redraws, the 2.5 % is convention. It is kept because it is fixed before
  the test.
- **Part B:** looked at, no criterion; the 2425 cut-off is already known not to transfer
  (`docs/methods_plsda.md`, section 24). Per storage group only if Hugo says which fruit were stored.

## 7. Addition before the test (Ruben, 23 December 2026)

No sealed score existed when this was added. Sections 1 to 6 are unchanged.

**One extra row, as a check: Med3D with EPO on the stretch** (4 LVs, scaled, as the Med3D row; cut-off frozen
from `20261223T105101Z_plsda_binary23_med3d_epo_stretch`). The Med3D row without EPO stays the comparison.

- **Why a check:** at 4 LVs the Med3D score of healthy pears follows the stretch (−0.42, −0.62 to −0.18). With EPO: −0.10
  (−0.26 to +0.11). On the open boxes the AUC is 0.968 without and 0.960 with EPO (`docs/results.md`, R56 and R59).
- **Why not the main row:** Med3D is the outside reference and stays as approved. EPO lowers its AUC, so correcting it
  this late could look like weakening the competitor.
- **Reported:** both rows, whatever they give.
