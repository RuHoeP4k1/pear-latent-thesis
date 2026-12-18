import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="28 Ordered binary models")

with app.setup(hide_code=True):
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.metrics import roc_auc_score

    from pearlatent.config import load_config
    from pearlatent.plsda import box_bootstrap_auc
    from pearlatent.runs import EPO_STRETCH_RUN_DIRS

    # Run of `pearlatent.ordered_binary_run` (18 December 2026).
    ORDERED_RUN_DIR = "20261218T103945Z_ordered_binary_hugo_vae_hr_sd_epo_stretch"
    THRESHOLDS = (1, 2, 3)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 28 Ordered binary models

    **Question.** If a model is asked to find grade 1, can it? The ordinal model of notebook 12
    starts from the `binary_23` score, which was only trained to separate grades 0 + 1 from
    2 + 3, so it was never asked to tell grade 0 from grade 1 (Ruben, 18 December 2026).

    **Method.** Three ordinary PLS-DA models, one per step of the grade scale: grade ≥ 1,
    grade ≥ 2 (the existing `binary_23` model) and grade ≥ 3. Together they keep the order of
    the grades. Primary row only: latent height-radius mean + SD with EPO on the stretch factor.
    Same 305 fruit, the same 20 × 4-fold box cross-validation, centring only. Start simple:
    the other rows only if this one is worth it.

    **Inputs.** `results/<ORDERED_RUN_DIR>/` (`predictions.npy`: target, repeat, fruit, LV;
    `curves.parquet`; `fruit.parquet`) and the saved primary run for comparison.

    **Outputs.** None yet (figures once the LVs are chosen).

    **Status.** draft, 18 December 2026. LVs to be chosen by Ruben in section 1.
    """)
    return


@app.cell
def _():
    cfg = load_config()
    _run = cfg.path("results_dir") / ORDERED_RUN_DIR
    curves = pl.read_parquet(_run / "curves.parquet")
    fruit = pl.read_parquet(_run / "fruit.parquet")
    predictions = np.load(_run / "predictions.npy")  # target, repeat, fruit, LV
    print(f"{fruit.height} fruit, predictions {predictions.shape}")
    return cfg, curves, fruit, predictions


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Number of LVs: the RMSECV curve of each model

    Mean RMSECV over the 20 repeats, 1 to 15 LVs. The dashed line is no model (every fruit
    predicted at the share of positives): a model that does not go clearly below it has learned
    nothing. The ≥ 2 curve is that of the primary row (2 LVs, chosen on 14 December).
    """)
    return


@app.cell(hide_code=True)
def _(curves):
    _lines = (
        alt.Chart(curves)
        .mark_line(point=True)
        .encode(
            x=alt.X("n_lv:Q", title="number of LVs"),
            y=alt.Y("rmsecv:Q", title="RMSECV", scale=alt.Scale(zero=False)),
        )
    )
    _no_model = (
        alt.Chart(curves)
        .mark_rule(strokeDash=[4, 4], color="gray")
        .encode(y="mean(rmse_no_model):Q")
    )
    _chart = (
        alt.layer(_lines, _no_model, data=curves)
        .properties(width=230, height=220)
        .facet(column=alt.Column("target:N", title="model: defective grade"))
        .resolve_scale(y="independent")
    )
    _table = curves.filter(pl.col("n_lv") <= 8).pivot(
        on="n_lv", index="target", values="rmsecv"
    )
    mo.vstack([_chart, _table.with_columns(pl.exclude("target").round(3))])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Fill in the LVs of each model at the elbow of its curve. Section 2 appears when all three
    are filled.
    """)
    return


@app.cell
def _():
    # Ruben, at the elbow of each curve. None = not chosen yet.
    CHOSEN_LV = {1: None, 2: 2, 3: None}
    return (CHOSEN_LV,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Can grade 1 be found when the model is asked to?

    AUC of each model on its own target, with a 95 % interval from redrawing boxes. Then the key
    comparison: grade 1 against grade 0 only, scored by the ≥ 1 model and by the saved
    `binary_23` model (primary row), on all fruit and on fruit without cavity (the audit's 0.68).
    """)
    return


@app.cell(hide_code=True)
def _(CHOSEN_LV, cfg, fruit, predictions):
    mo.stop(
        None in CHOSEN_LV.values(),
        mo.md("_Choose the LVs in section 1 first._"),
    )
    _grade = fruit["defective"].to_numpy()
    _boxes = fruit["box"].to_numpy()
    # Mean of the 20 out-of-fold predictions at the chosen LVs, one score per model.
    ordered_scores = {
        _k: predictions[THRESHOLDS.index(_k), :, :, CHOSEN_LV[_k] - 1].mean(axis=0)
        for _k in THRESHOLDS
    }
    _rows = []
    for _k, _score in ordered_scores.items():
        _y = (_grade >= _k).astype(int)
        _low, _high, _ = box_bootstrap_auc(_score, _y, _boxes)
        _rows.append(
            {
                "model": f">= {_k}",
                "LVs": CHOSEN_LV[_k],
                "positives": int(_y.sum()),
                "AUC": round(float(roc_auc_score(_y, _score)), 3),
                "95 % low": round(_low, 3),
                "95 % high": round(_high, 3),
            }
        )

    # Grade 1 against grade 0 only.
    _saved = pl.read_parquet(
        cfg.path("results_dir")
        / EPO_STRETCH_RUN_DIRS["hugo_vae_hr_sd"]
        / "predictions.parquet"
    )
    assert _saved["fruit_id"].equals(fruit["fruit_id"]), "fruit order differs"
    _compare = []
    for _subset, _keep in (
        ("all fruit", np.isin(_grade, (0, 1))),
        ("without cavity", np.isin(_grade, (0, 1)) & (fruit["cavity"] == 0).to_numpy()),
    ):
        _y = (_grade[_keep] == 1).astype(int)
        for _name, _score in (
            (">= 1 model", ordered_scores[1][_keep]),
            ("binary_23 model (saved)", _saved["prediction"].to_numpy()[_keep]),
        ):
            _low, _high, _ = box_bootstrap_auc(_score, _y, _boxes[_keep])
            _compare.append(
                {
                    "fruit": _subset,
                    "grade 0 / grade 1": f"{int((_y == 0).sum())} / {int(_y.sum())}",
                    "score": _name,
                    "AUC grade 1 vs 0": round(float(roc_auc_score(_y, _score)), 3),
                    "95 % low": round(_low, 3),
                    "95 % high": round(_high, 3),
                }
            )
    mo.vstack(
        [
            mo.md("**Each model on its own target**"),
            pl.DataFrame(_rows),
            mo.md("**Grade 1 against grade 0**"),
            pl.DataFrame(_compare),
        ]
    )
    return (ordered_scores,)


if __name__ == "__main__":
    app.run()
