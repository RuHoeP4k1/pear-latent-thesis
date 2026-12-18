# HANDOFF.md

The current state of the code work. A session-start hook prints this whole file; keep it under
6 KB. Update it with `/handoff`. History, decisions, the full text of the open questions and the
unverified assumptions are in `docs/log.md`. Private details: `private/` (not in git).

## Current state

**Session of 18 December 2026 (Mac, at home): done**
- Audit approved (its section 6); sealed test protocol approved (its section 6: Youden main cut-off,
  ResNet early stopping on 2 boxes, 0.92 is a threshold not a pass mark, part B no criterion).
- Grades closed: ordered binary models, notebook 28, `docs/methods_plsda.md` section 26 (grade 1 not
  separable even when asked for, 0.66; kappa 0.834). Notebook 12 superseded. No further grade work.
- Notebook 27 read with Ruben: pattern against w recorded in `docs/methods_counterfactuals.md`,
  section 18 (Med3D +29 % flips for the pattern; distance a tie; size the same; w lightens the CT).
- Sealed test prepared: cut check by Ruben (`docs/outlier_rule.md` section 12: part A 76 of 87, part B
  62 of 66; J01 out as `preprocessing`; B59 meant where Ruben wrote B58); features of all 153 sealed fruit
  (`derived/sealed/features/20261218T140907Z_sealed_features`); `pearlatent.sealed_test` rehearsed on
  boxes A, B, I (all five rows equal the cross-validation) and the real mode dry-run on open boxes.
- Main comparison: notebook 29 (4 × 2 tables, neighbouring-grade AUC, recall by cause, five rows).
- Notebooks written on 315 fruit carry a dated note; notebook 24's fruit check fixed.
- Mail to Hugo drafted (`derived/mail_hugo_2026-12-18/mail.txt`, G/I blocks only); Ruben sends it.

**Next, in order**
1. [ ] **Hugo's generated pears** (new session): Ruben downloads them into `~/data/pear-thesis/` and
   gives the file list. Start from `docs/methods_counterfactuals.md` section 17 (comparison without
   labels). Use Hugo's 3D-FID with Med3D (preprint section 2.5.2) so the numbers compare with his;
   FID is fine there (thousands of generated pears), unlike for our counterfactuals.
2. [ ] **ResNet row** (needs the campus network for H:): copy the six run folders of `docs/methods_resnet.md`
   section 11e from H: to `results/` (H: path in `private/workstation.md`).
   Then: add them to `pearlatent.runs`, the ResNet row in notebook 29, the paired comparison with
   PLS-DA (bootstrap over boxes, split by cause). Decide with Ruben how the sealed-test ResNet is made:
   the protocol says one new network (10 boxes, 2 for early stopping); Claude's proposal: average the 4
   existing fold networks of seed 369 (no retraining, runs on the Mac CPU), a protocol change that is
   still allowed because no sealed prediction exists.
3. [ ] **Sealed test**: after the ResNet row, Ruben says go:
   `uv run python -m pearlatent.sealed_test --sealed --go` (runs once; refuses a second run).
4. [ ] Optional: two checks on the 2425 cut-off shift (audit section 6); evenly spaced percentiles as
   a sensitivity row for the 7b distance; the yardstick line in the 7b plot of notebook 27.
5. [x] Repository clean-up (18 December; tag `before-cleanup-2026-12`; plan part B in
   `~/.claude/plans/ok-a-parallell-session-enumerated-cascade-of-24722b53-3cf5-4988-b9db-a1f46baaa100.md`).

**State:** 305 open 2526 fruit since the second cut check (`docs/outlier_rule.md`, section 11). Final
rows: `docs/methods_plsda.md`, section 25 (latent 0.971, Med3D 0.968 at 4 LVs). The title stays
(Ruben). N-PLS core-crop and rotation checks and the deviation map are dropped.

**Reference:** runs in use in `pearlatent.runs`. Encoding run `20261013T171306Z_hugo_vae` (940 open
fruit; sealed part 153 fruit in `derived/sealed/latents/`). Test boxes **F, J, M** (87 fruit), opened
only by `pearlatent.sealed_test --sealed --go`. Folds: `derived/outer_folds_20/outer_folds.csv`.
Faulty volumes: `derived/volume_decisions.csv` via `drop_faulty_volumes`. Mac: Python 3.12, torch
CPU (`uv sync --extra cpu`); Hugo's repository `../Synthetic_CT_pear` at 183112f; MedicalNet
`../MedicalNet` at 20f76aa. With `marimo edit --watch` open, quick edits in a row can be overwritten.

## Open questions

Full text and history: `docs/log.md`, "Open questions". Still open (number: subject):
- For Hugo: 21 (test or validation set for MAE 0.0022), 63 (voxel size of the 2526 originals),
  72 (raise the representation-alignment note?).
- For Wouter Saeys: 60 (EPO on a measured stretch factor: accepted form?).
- For Ruben: 11 (grades against visible voids), 14 (reference coordinates for the deviation map),
  15 (four-way arrays in Solo), 24 (fit on cells inside the fruit only?), 27 (test-set bootstrap
  over fruit), 36 (grading rubric in the repository), 41 (body-stalk boundary at voxel level),
  42 (two exclusion mechanisms), 43 (remaining notebook refactors), 45 and 46 (rim under the skin),
  47 (density-distribution residual row?), 53 (grade 0/1 and 2/3 label noise, wording), 55 (stalk in
  the counterfactual direction), 56 (I09, N17 neck cuts), 58 (spread of healthy SVM scores),
  61 (part of a counterfactual step lost), 65 (size on healthy fruit), 67 (ordinal step: probability or
  log-odds), 69 (stretch check on the ResNet), 73 (report the corrected grade head as it is),
  74 (sealed-test ResNet recipe; see Next 2).
