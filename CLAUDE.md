# CLAUDE.md — rulebook for this repository

Master's thesis of Ruben Hoeven (KU Leuven, Bioscience Engineering), supervisor Hugo (Junyan) Li,
MeBioS. Research question, fixed decisions and evaluation rules: `CHARTER.md`. This file covers how
the code works and what not to get wrong. The session-start hook prints `HANDOFF.md` (current state,
next steps, open questions); history and decisions are in `docs/log.md`.

## 1. What this project does

Encodes pear X-ray CT volumes with Hugo's frozen, pretrained 3D variational autoencoder (VAE) and
analyses the latent space statistically: is internal browning detectable, and at which severity does
detection stop?

**No encoder and no self-supervised model is trained.** One network is trained from scratch: the
ResNet-18 baseline (architecture imported from Hugo's pinned clone, our box folds). Everything else
is a small model on frozen features: PLS-DA, ordinal models on the out-of-fold PLS-DA prediction,
N-way PLS. If a task seems to need another network trained from scratch, the plan has drifted: stop
and check `CHARTER.md`.

Design: primary fitting is grouped cross-validation within the 2526 fruit, whole boxes held out;
test boxes F, J, M are sealed. The 660 2425 fruit are secondary (comparison with Hugo, reverse
check, healthy reference).

## 2. Non-negotiable rules

1. **Data never enters git.** No CT volumes, label files, weights, latents or result tables in a
   commit. Paths come from `config/local.toml` via `pearlatent.config.load_config()`; never an
   absolute data path in code. The repository is public: private details go to `private/`.
2. **Raw data is read-only.** Nothing writes into `data/`. Products go to `derived/` or
   `results/<run_id>/`, each with a `run.json` from `pearlatent.runs`.
3. **Split by box, never by fruit.** Every model fitted on labels uses `pearlatent.splits` and calls
   `assert_no_group_leakage` before fitting, including when choosing settings such as the number of
   PLS components.
4. **Every fruit identifier carries its season.** A01 to J30 occur in both label files and are
   different fruit: `fruit_id = "<season>_<stem>"` (for example `2526_A01`), box
   `"<season>_<letter>"`, before any join.
5. **Target order (charter rule 5).** First `defective` (max of browning and cavity): consumable
   versus not (`binary_23`, defective ≥ 2), with recall per grade; then browning and cavity
   separately. Results on `defective` are always split by cause (browning only, cavity only, both):
   cavity is the easier signal and can carry the score on its own.
6. **Claims about our data trace to Tier 1** (Hugo's preprint SSRN 6433761 and supplement,
   github.com/Hugo-Li-Junyan/Synthetic_CT_pear, the two label files, the grading rubric).
   If code depends on an unverified fact, mark it `# UNVERIFIED:` and list it in `docs/log.md`
   ("Unverified assumptions in code"). Numbers in the thesis come from a run, not from memory.
7. **No cloud for data.** molab notebooks are public by link; use them only for toy or public data
   until Hugo confirms in writing that the data may leave university systems.
8. **The sealed test runs once**, on Ruben's go (`python -m pearlatent.sealed_test --sealed --go`).
   The rehearsal (no flags) may be run at any time.

## 3. The numbers that constrain everything

Verified against Hugo's code (commit 183112f) or the preprint. Cite this table; do not re-derive.

| Quantity | Value | Source |
|---|---|---|
| Voxel size | 0.6267 mm before rescaling; after rescaling to 128 voxels in length it differs per fruit | preprint |
| Volume | 128³, NIfTI, min-max scaled to [0, 1] per volume at load | `utils/volumes.py` |
| Latent | 1 × 32 × 32 × 32, one scalar per cell; use the mean `mu` | `component/vae.py` |
| Layer before the latent heads | 512 channels × 32³ (never save in full: 64 MB per fruit) | `component/vae.py` |
| Latent cell spacing | 4 voxels, about 2.5 mm (differs per fruit) | layer strides |
| Receptive field of one cell | 31 voxels, about 19 mm (differs per fruit) | layer list |
| KL weight (beta) | 1e-6: a compression latent, not a semantic one | `train_vae.py` |
| Reconstruction | MAE 0.0022 / 0.0025, SSIM 0.9915, PSNR 36.92; test or validation set unclear (question 21) | preprint 3.1.1, Table D.1 |
| Encoder training set | about 528 of the 660 2024 fruit; random 80/10/10 split by fruit, seed 369; fruit list reproduced and confirmed by Hugo (21 October 2026) | `train_vae.py`, `utils/splits.py` |

Consequences: a 1 cm³ lesion covers about 60 of 32,768 cells, so mean pooling moves by about 0.2 %;
maps are blurred to about the receptive field. InstanceNorm normalises every channel over the whole
fruit, so each cell also depends on global intensity statistics.

## 4. Data

- Volumes: `.nii`, nibabel, one folder per season (`cfg.path("ct_dir_2526")`, `cfg.path("ct_dir_2425")`).
- `labels_conference_pear_2425.csv`: 660 fruit, 2024 harvest. Columns `filename, rot, browning,
  cavity, defective, non-consumable`. A31–J60 scanned at harvest, A01–J30 after suboptimal storage,
  `G_opt` / `I_opt` after optimal storage (they do not match the box pattern; handle explicitly).
- `labels_conference_pear_2526.csv`: 450 fruit, 15 boxes of 30 (A to O), all after storage.
  Columns `filename, browning, cavity, defective, binary_123, binary_23`. Box letter = orchard ID.
  433 scanned; faulty volumes excluded by `docs/outlier_rule.md` (`derived/volume_decisions.csv`).
- Only `browning` and `cavity` are common to both files. Box letters are unrelated across seasons.
- Verified (notebook 01): `defective = max(browning, cavity)`, `binary_123 = defective ≥ 1`,
  `binary_23 = defective ≥ 2` (2526), `non-consumable = defective ≥ 2` (2425); `rot` does not enter.
- Stalks stay in (Hugo); `pearlatent.pooling.body_mask` measures height over the fruit body.

## 5. Pipeline shape

1. **Encode once** (CPU): forward pass through the frozen encoder; `derived/latents/<encoder>/<run_id>/`
   holds `latents.npy`, `manifest.parquet` and `run.json`. Decode with `vae.decode(mu)`, never
   `vae(x)` (it samples z).
2. **Pool**: array arithmetic on the saved latents (full 32³ grid; height-radius rows,
   `pearlatent.height_radius`).
3. **Model**: statistics on that table.

Step 1 is cached on disk and never recomputed by a notebook.

## 6. Coordinates

Preprocessing aligns the stem–calyx axis (third array axis, calyx at the low end) and rescales each
fruit to 128 voxels in length, so height is comparable across fruit and rotation about that axis is
not: the same cell (x, y, z) can lie at a different angle in different fruit. Height-radius rows
average over angle (`docs/methods_plsda.md` section 10).

## 7. Statistics

- p ≫ n. Centre inside the training fold; do not scale cells to unit variance (background cells
  hardly vary). `PLSRegression(scale=False)`. Prefer PLS over principal component regression.
- Number of PLS components: 20 repeats of 4-fold box cross-validation on the open boxes, mean
  RMSECV curve, chosen by eye at the elbow before any test box is opened (`docs/cv_explained.md`).
- Faulty volumes are excluded by `docs/outlier_rule.md`, never because a fruit is defective.
- Severity is ordinal: cumulative-link models (`statsmodels` `OrderedModel`); report quadratic
  weighted kappa or Spearman, not plain accuracy.
- Many cells tested: false-discovery-rate control, preferably cluster-based permutation tests.
- Confidence intervals by a bootstrap over whole boxes; method comparisons paired on the same
  out-of-fold predictions.
- Recall and precision always beside accuracy.
- Nuisance check on every representation: does it predict box or storage group better than the defect?

## 8. Stack

| Purpose | Tool | Not |
|---|---|---|
| Environment | `uv` (`uv sync --extra ...`, `uv run`, `uv add`) | pip, conda, `uv pip install` |
| Notebooks | marimo `.py` files in `notebooks/` | Jupyter `.ipynb` |
| Tables | Polars (lazy `scan_*`) | pandas, except `.to_pandas()` at a library boundary |
| Statistics | scikit-learn, statsmodels | ad-hoc reimplementations |
| Deep learning | PyTorch | TensorFlow, Lightning |
| Volumes | nibabel | |
| Plots | Altair in notebooks; Matplotlib for thesis figures in `reports/figures/` | figures pasted by hand |

Add packages only with `uv add <pkg>`; commit `pyproject.toml` and `uv.lock` together. Hugo's
repository has no licence: do not copy its code; reference it at a pinned commit.

## 9. marimo conventions

Load the `thesis-notebook` skill before writing or editing a notebook. In short:

1. One notebook answers one question. `NN_short_name.py`, started from `notebooks/_template.py`;
   keep its header (question, inputs, outputs, status).
2. Imports only in the `with app.setup:` block.
3. A variable is defined in exactly one cell and never mutated in another. Temporaries start with `_`.
4. Logic reused by two notebooks, or worth testing, goes to `src/pearlatent/` with a test.
5. A UI element is created in one cell and its `.value` read in another.
6. Anything slower than a few seconds sits behind `mo.ui.run_button` + `mo.stop` and is cached.
7. GPU tensors live inside functions; `torch.inference_mode()` for encoding.
8. Every notebook also runs as a script: `uv run python notebooks/NN_name.py`.
9. `marimo check` runs after every edit (hook). Fix every error before moving on.
10. Random seeds fixed and recorded in `run.json`.

## 10. Machines

- **Mac (the current main machine)**: editing, Claude Code, encoding and statistics, CPU PyTorch
  (`uv sync --extra cpu`). Use `device = "cpu"` for runs whose numbers enter the thesis
  (comparable with the earlier laptop runs); ask Ruben before using Apple MPS.
- **Laptop and school PC (Windows)**: editing, statistics on saved latents. CPU PyTorch.
- **Lab workstation (Windows, Quadro RTX 4000 with 8 GB, via Remote Desktop; shared with other
  users; access in `private/workstation.md`)**: ResNet-18 baseline. Load the `workstation-run` skill.
- A plain `uv sync` removes torch: always `--extra cpu` (or `--extra cu128` on the workstation).
- Code moves only through git; data moves separately. Details: `docs/workflow.md`.

## 11. How to work with Ruben

1. Decisions in `CHARTER.md` were made with evidence. Do not revisit them casually; if new evidence
   contradicts one, say so and state what changed. Ask before any change to the analysis plan.
2. Prefer few well-built paths over many options. Say plainly when an idea is weak.
3. Flag contradictions between documents instead of working around them.
4. Plain literal language in comments, markdown cells and commit messages: no metaphors,
   abbreviations written out on first use.
5. Statistical framing first (PLS-DA, ordinal models, PCA), not machine-learning-first framing.
6. Commit small, messages in the imperative. Run `/handoff` at the end of a session.
7. **No black box.** Ruben must be able to follow and backtrack every step. Before writing code for
   a step, say in a few lines what it will do and why; after running it, what it did and what came
   out. Short functions with a docstring (what goes in, what comes out, why); a comment on every
   choice (threshold, seed, region, tolerance), not on syntax; names that say what a thing is; no
   long chained one-liners. Every filter, exclusion, rescaling or join prints how many fruit went in
   and came out. Explain library behaviour in a comment when it matters for the result. Ask Ruben
   before any run longer than a few minutes.

## 12. Commands

```bash
uv sync --extra cpu                             # install what uv.lock says (cu128 on the workstation)
uv run marimo edit notebooks/                   # notebook browser
uv run marimo edit --watch notebooks/NN_x.py    # editor reloads when Claude edits the file
uv run marimo check notebooks/                  # lint all notebooks
uv run pytest                                   # tests for src/pearlatent
uv run ruff check src tests && uv run ruff format src tests
```
