import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="29 Main comparison of the models")

with app.setup(hide_code=True):
    import marimo as mo
    import polars as pl

    from pearlatent.config import load_config
    from pearlatent.main_comparison import (
        ROW_NAMES,
        final_row_scores,
        four_by_two,
        neighbour_auc,
        recall_by_cause,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 29 Main comparison of the models

    **Question.** For each model of the sealed test protocol: how are the fruit of each true grade
    called (consumable or not), and how well does the score separate neighbouring grades?
    (Ruben, 14 December 2026: this 4 × 2 table replaces the 4 × 4 grade tables as the main comparison.)

    **Inputs.** The saved out-of-fold scores of the five PLS-DA rows on the 305 open fruit (mean of
    the 20 repeats, at the frozen LVs) and their frozen Youden cut-offs
    (`pearlatent.main_comparison`). Nothing is refitted. The ResNet-18 row is still to be added
    (its runs are in `results/`, `docs/methods_resnet.md` section 11e).

    **Outputs.** None (tables only).

    **Status.** **In use.** 18 December 2026.
    """)
    return


@app.cell
def _():
    cfg = load_config()
    scores, cutoffs = final_row_scores(cfg)
    print(
        f"{scores.height} fruit; cut-offs "
        + ", ".join(f"{k} {v:.3f}" for k, v in cutoffs.items())
    )
    return cutoffs, scores


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Share called "not consumable" per true grade (Youden cut-off)

    Grades 0 and 1 are consumable, 2 and 3 are not. So the first two columns are false alarms
    (lower is better) and the last two are recall (higher is better). Counts in the tables per
    model below.
    """)
    return


@app.cell(hide_code=True)
def _(cutoffs, scores):
    _rows = []
    for _row, _cutoff in cutoffs.items():
        _t = four_by_two(scores, _row, _cutoff)
        _entry = {"model": ROW_NAMES[_row], "cut-off": round(_cutoff, 3)}
        for _r in _t.iter_rows(named=True):
            _entry[f"grade {_r['true grade']} (n {_r['fruit']})"] = _r[
                "share_not_consumable"
            ]
        _rows.append(_entry)
    mo.vstack(
        [
            pl.DataFrame(_rows),
            mo.accordion(
                {
                    f"4 × 2 table, {ROW_NAMES[_row]}": four_by_two(
                        scores, _row, _cutoff
                    )
                    for _row, _cutoff in cutoffs.items()
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. AUC between neighbouring grades

    How well the score orders two neighbouring grades, with a 95 % interval from redrawing boxes.
    0.5 = no separation. 1 vs 2 is the step that matters for sorting (consumable or not).
    """)
    return


@app.cell(hide_code=True)
def _(cutoffs, scores):
    _table = pl.DataFrame(
        [_x for _row in cutoffs for _x in neighbour_auc(scores, _row)]
    )
    _table.with_columns(
        model=pl.col("row").replace_strict(ROW_NAMES),
        value=pl.format("{} ({} to {})", "AUC", "95 % low", "95 % high"),
    ).pivot(on="grades", index="model", values="value")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Recall of the non-consumable fruit by cause (charter rule 5)

    Cavity is the easier signal; browning only is the hard part. Cavity only has 2 fruit.
    """)
    return


@app.cell(hide_code=True)
def _(cutoffs, scores):
    pl.DataFrame(
        [recall_by_cause(scores, _row, _c) for _row, _c in cutoffs.items()]
    ).with_columns(pl.col("row").replace_strict(ROW_NAMES)).rename({"row": "model"})
    return


if __name__ == "__main__":
    app.run()
