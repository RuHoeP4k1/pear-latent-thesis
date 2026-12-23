import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="29 Main comparison of the models")

with app.setup(hide_code=True):
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.metrics import roc_auc_score

    from pearlatent.config import load_config
    from pearlatent.main_comparison import (
        RESNET_ROW,
        ROW_NAMES,
        compare_with_resnet,
        final_row_scores,
        four_by_two,
        neighbour_auc,
        recall_by_cause,
        resnet_scores,
    )
    from pearlatent.plsda import youden_cutoff
    from pearlatent.sealed_test import PRIMARY, saved_out_of_fold


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 29 Main comparison of the models

    **Question.** For each model of the sealed test protocol: how are the fruit of each true grade
    called (consumable or not), and how well does the score separate neighbouring grades?
    (Ruben, 14 December 2026: this 4 × 2 table replaces the 4 × 4 grade tables as the main comparison.)

    **Inputs.** The saved out-of-fold scores of the five PLS-DA rows on the 305 open fruit (mean of
    the 20 repeats, at the frozen LVs) and their frozen Youden cut-offs
    (`pearlatent.main_comparison`), and the saved out-of-fold probabilities of the six ResNet-18
    runs (`docs/methods_resnet.md` section 11e). Nothing is refitted. The ResNet-18 row in sections 1
    to 3 is the second recipe with seed 369, the seed fixed before the runs. It has one partition,
    the PLS-DA rows are the mean of 20; section 4 compares them on equal terms.

    **Outputs.** None (tables only).

    **Status.** **In use.** 18 December 2026; ResNet-18 and section 4 added on 23 December, not yet read by Ruben.
    """)
    return


@app.cell
def _():
    cfg = load_config()
    _plsda, _cutoffs = final_row_scores(cfg)
    resnet = resnet_scores(cfg, _plsda)
    scores = _plsda.with_columns(resnet[RESNET_ROW].alias("resnet18"))
    # Same rule as the PLS-DA rows: Youden on the row's own out-of-fold score.
    cutoffs = {
        **_cutoffs,
        "resnet18": youden_cutoff(
            scores["resnet18"].to_numpy(),
            (scores["defective"] >= 2).cast(pl.Int64).to_numpy(),
        ),
    }
    print(
        f"{scores.height} fruit; cut-offs "
        + ", ".join(f"{k} {v:.3f}" for k, v in cutoffs.items())
    )
    return cfg, cutoffs, resnet, scores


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


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. The primary latent row against the ResNet-18

    Difference = AUC of the latent row minus AUC of the ResNet-18, on the same fruit, with a 95 %
    interval from redrawing boxes (the same boxes for both). Above 0: the latent row is higher.

    - **Mean of 20:** the latent score averaged over 20 partitions. This favours the latent row,
      because averaging removes noise.
    - **Same partition:** the latent score of repeat 1 only, the partition the ResNet-18 was trained
      on. This is the equal comparison.

    **How to read the interval.** One that contains 0 means no difference was shown; it does not mean
    the models are equal. The boxes are redrawn, the models are not refitted, and there are only 12
    boxes, so the interval can be too narrow. The six runs are not corrected for multiple comparisons.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, resnet, scores):
    _predictions, _ids = saved_out_of_fold(cfg, PRIMARY)
    assert _ids == scores["fruit_id"].to_list(), "fruit order differs"
    _y = (scores["defective"] >= 2).cast(pl.Int64).to_numpy()
    _per_repeat = np.array([roc_auc_score(_y, _p) for _p in _predictions])
    print(
        f"latent row: mean of 20 AUC {roc_auc_score(_y, _predictions.mean(axis=0)):.3f}; "
        f"one partition at a time {_per_repeat.min():.3f} to {_per_repeat.max():.3f}, "
        f"repeat 1 {_per_repeat[0]:.3f}"
    )
    resnet_comparison = pl.concat(
        [
            compare_with_resnet(_s, scores, resnet).select(
                pl.lit(_name).alias("latent score"), pl.all()
            )
            for _name, _s in (
                ("same partition", _predictions[0]),
                ("mean of 20", _predictions.mean(axis=0)),
            )
        ]
    )
    print(resnet_comparison.write_csv())
    resnet_comparison
    return


if __name__ == "__main__":
    app.run()
