# HANDOFF.md

The current state of the code work. A session-start hook prints this whole file; keep it under
6 KB. Update it with `/handoff`. History, decisions, the full text of the open questions and the
unverified assumptions are in `docs/log.md`. Private details: `private/` (not in git).

## Current state

**Session of 23 December 2026 (Mac): set up for the final phase**
- One place each: `docs/claims.md` (was the audit), `docs/results.md`, `docs/decisions.md`; `thesis/` (LaTeX, not in
  git: copy it to OneDrive or Overleaf). Final numbers checked against the saved outputs.
- `open_fruit` leaves out Hugo's 528 training fruit; the PCA of notebook 32 changed, and it has parallel
  coordinates now: look at it again.
- Ten finished notebooks in `notebooks/archive/`. New: 33 (stretch and size, 305 fruit), 29 has the ResNet-18
  and the paired comparison (R57). Med3D follows the stretch at 4 LVs (R56); with EPO the AUC is 0.960
  (R59). The sealed test has it as an extra check row (protocol section 7).
- Tests of the box splits, the 528 and the sealed fruit: `tests/test_thesis_validity.py`. Reviewers in
  `.claude/agents/`, run only when Ruben asks.

**Session of 18–19 December 2026 (Mac): Hugo's generated pears, paused**
- Downloaded Hugo's 6,000 generated pears from ManGO (`scripts/download_mango.py`, key `synthetic_dir`
  in `config/local.toml`): uint16 128³, the same format as the real volumes.
- `pearlatent.synthetic_run`: stray-voxel check and Med3D features of all 6,000
  (`derived/synthetic/20261218T163708Z_check_med3d`), latents with `best.pth`
  (`derived/latents/hugo_vae/20261218T174511Z_synthetic`), Med3D of the 360° wedge edits
  (`derived/synthetic/20261218T213831Z_wedge_med3d`).
- No exclusion, only a flag `noisy` (1,856 of 6,000; `docs/outlier_rule.md` section 13).
- Notebook 31 (viewer) and notebook 32 (PCA fitted on real pears; generated, decoded real and the
  360° edits along the pattern and along w projected in; latent and Med3D). Ruben has not read 32 yet.
- Paused by Ruben until he has sat down with Hugo about the generated pears.

**Next, in order**
1. [ ] **Talk with Hugo about his generated pears** (Ruben mails him, meeting planned for early January). Show notebooks 31 and 32 and the noisy
   share (31 %, question 75). Until then no new analysis on them. Afterwards, the remaining steps of
   the plan (`docs/methods_counterfactuals.md` section 17): scores and histograms, precision and
   recall (Kynkäänniemi 2019, k = 3), FID with Med3D; record them in section 17.
2. [ ] **Sealed-test ResNet**: code written and rehearsed (`docs/methods_resnet.md` section 13). Ruben confirms one
   network, second recipe, seed 369 (question 74). Push, then on the lab workstation `uv run python -m
   pearlatent.resnet_final --smoke`, then without `--smoke`; copy the `*_resnet18_final` folder to `results/` on the Mac.
3. [ ] **Sealed test**: after the ResNet row, Ruben says go:
   `uv run python -m pearlatent.sealed_test --sealed --go` (runs once; refuses a second run).
4. [ ] Optional: two checks on the 2425 cut-off shift (`docs/claims.md`, C10); evenly spaced percentiles as
   a sensitivity row for the 7b distance; the yardstick line in the 7b plot of notebook 27.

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
- For Hugo: 75 (stray voxels in 31 % of the generated pears). 21, 63 and 72 closed on 23 December.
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
