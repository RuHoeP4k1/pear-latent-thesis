---
name: thesis-notebook
description: House conventions for marimo notebooks in this thesis repository. Load before creating, editing or reviewing any file in notebooks/, or when turning notebook code into src/pearlatent functions.
---

# Writing thesis notebooks in marimo

These rules add to the marimo skills (`marimo`, `marimo-pair`). Where they
differ, these rules win for this repository.

## Editing a notebook that Ruben has open

Editing the `.py` file while the notebook is open is allowed (Ruben, 23 December 2026), also where
`marimo-pair` forbids it. With `marimo edit --watch`, quick edits in a row have been overwritten: read the
file again before each edit, and check afterwards that the edit is still there.

Pairing on a running server (`marimo-pair`, installed per machine, not in git):
- The server is usually `http://localhost:2718/`. If it was started with a token, Ruben pastes it; pass it as
  `MARIMO_TOKEN`. Tokens change per server start, never store them.
- `--file` must be the full path as listed by the server, not the bare file name.
- `marimo pair prompt --with-token` waits for input and hangs; do not run it.
- Closing the browser tab leaves the session listed; the file is safe to edit if git shows it unchanged.

## File layout of a notebook

```python
import marimo

__generated_with = "<version>"
app = marimo.App(width="medium", app_title="NN Title")

with app.setup:
    import marimo as mo
    import polars as pl
    from pearlatent.config import load_config

@app.cell(hide_code=True)
def _():
    mo.md(r"""# NN Title ... question, inputs, outputs, status""")
    return

# cells ...

if __name__ == "__main__":
    app.run()
```

One notebook answers one question. Imports only in the `with app.setup:` block. Always start from
`notebooks/_template.py`. Never hand-edit `__generated_with`.

## Reactivity rules (these are what `marimo check` enforces, plus ours)

1. Each global name is defined in exactly one cell. Reusing a name causes a "multiple definitions" error.
2. Never mutate a global from another cell (`df = df.with_columns(...)` in a second cell is wrong;
   name the result `df_scored`). Polars expressions return new frames, which makes this natural.
3. Temporaries start with `_` (`_tmp`, `_fig`); they are local to the cell.
4. A cell's last expression is its output. Put display calls last.
5. A UI element is created in one cell and read (`.value`) in a different cell. A cell that reads
   `.value` reruns when the user changes the element.
6. Only `return` the names other cells need.

## Expensive and GPU work

1. Gate with a run button:
   ```python
   run = mo.ui.run_button(label="Encode volumes")
   run
   ```
   ```python
   mo.stop(not run.value, mo.md("_Press the button to start._"))
   ```
   In script mode the button value is False, so a cell that must also run as a script uses
   `mo.stop(mo.running_in_notebook() and not run.value)` and reads parameters with
   `mo.cli_args()`.
2. Cache:
   - Small results (metrics, fitted scikit-learn models, tables under ~100 MB):
     `@mo.persistent_cache` on a function in its own cell. Cache lives in
     `notebooks/__marimo__/cache/` (ignored by git).
   - Large arrays (latents for all fruit): write `derived/latents/<encoder>/<run_id>/latents.npy`
     plus `manifest.parquet` (one row per fruit, keyed by `fruit_id`) plus `run.json`.
     Notebooks load these files; they do not recompute them.
3. GPU memory: create tensors inside a function, return only CPU NumPy arrays or Polars frames.
   Encode with `torch.inference_mode()` on `device = "cpu"`; numbers for the thesis come from CPU runs
   (CLAUDE.md section 10).
4. Decode with `vae.decode(mu)`, never `vae(x)` (it samples z).
5. Before a feature extraction over all fruit, draw the preprocessed input of 2 or 3 fruit (healthy, browning,
   cavity): planes before and after, and a histogram of the values given to the model. Show Ruben, then run.
   This found two bugs in the Med3D input on 2 November 2026.
6. Show progress with `mo.status.progress_bar(iterable, title=...)`.

## Data handling with Polars

1. Labels: `pearlatent.labels.load_labels(cfg)`. It adds the season to every `fruit_id`, checks the
   grade ranges and applies the label corrections; do not read the label files directly.
2. Other tables: read lazily (`pl.scan_csv`, `pl.scan_parquet`), then `.collect()` once.
3. Join on explicit keys with `validate="1:1"` so duplicated fruit identifiers fail immediately.
4. Convert to NumPy at the model boundary only: `X = latents_df.select(feature_cols).to_numpy()`.
5. `mo.ui.table(df)` or `mo.ui.dataframe(df)` for inspection; `mo.ui.data_explorer(df)` for quick
   visual checks.

## Statistics and models

1. Splits: read the saved folds, `derived/outer_folds_20/outer_folds.csv`, so every row uses the same
   boxes; do not draw new ones. Then call `assert_no_group_leakage`. Fit preprocessing inside the
   training fold only. Cell grids are centred, not scaled; tissue features and Med3D channels are
   centred and scaled (`docs/methods_plsda.md` section 2).
2. Ordinal grades (browning 0–3): `statsmodels.miscmodels.ordinal_model.OrderedModel`, compared
   with a binary model on `binary_23`. Report per-fold metrics and their spread, not one number.
3. Set `random_state` everywhere and record it in `run.json`.

## Plots

- Exploration: Altair (`mo.ui.altair_chart` makes selections reactive).
- Thesis figures: Matplotlib, saved to `reports/figures/NN_name.pdf` by a cell that only runs when a
  "Save figure" run button is pressed.

- With every curve, state how many fruit went in and which exclusions were applied.
- Meeting figures: the whole model with the LVs Ruben chose, one message per figure, plain words (problem,
  fix, result); the full version goes in a detail section. No weight profiles of a single LV.
- A measure: name the standard method it is (or why none fits) and give a yardstick to read it against. Explain a
  plot as "x = ..., y = ..., a dot = ..., look for ...". If Hugo used another method, say why it is not used.
- Before saying a choice is open, check the notebook for Ruben's own edits.

## When to move code to `src/pearlatent/`

Move a function when a second notebook needs it, when it has a branch worth testing, or when it is
longer than about 30 lines. Add a test in `tests/`. The notebook then imports it; module
autoreload (configured in pyproject.toml) picks up edits without a kernel restart.

## Writing style inside notebooks

Plain literal sentences, abbreviations written out on first use, no metaphors. Every markdown
header cell states the question, the inputs, the outputs and the status.

## Finish

Run `uv run marimo check notebooks/<file>.py` (the hook does this after each edit) and
`uv run python notebooks/<file>.py` to prove the notebook also runs as a script.
