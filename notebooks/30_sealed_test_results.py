import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="30 Sealed test results")

with app.setup(hide_code=True):
    import marimo as mo
    import polars as pl

    from pearlatent.config import load_config
    from pearlatent.main_comparison import ROW_NAMES
    from pearlatent.sealed_test import AUC_THRESHOLD, PRIMARY

    MAIN_PART = "A: 2526 F, J, M, after cut check"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 30 Sealed test results

    **Question.** What did the sealed test give (`docs/sealed_test_protocol.md`)?

    **Inputs.** `results/<run>_sealed_test/report.parquet` of the one real run of
    `pearlatent.sealed_test --sealed --go`. Until that run exists, the latest rehearsal
    (`results/<run>_sealed_test_rehearsal/`, open boxes A, B and I playing the sealed boxes) is
    shown instead, under a warning. This notebook only reads; it never runs the test.

    **Outputs.** None (tables only).

    **Status.** **In use.** 18 December 2026. The rehearsal includes the ResNet-18 since 23 December
    2026; the real test needs the network of `pearlatent.resnet_final`.
    """)
    return


@app.cell
def _():
    cfg = load_config()
    _results = cfg.path("results_dir")
    _real = sorted(_results.glob("*_sealed_test"))
    _rehearsals = sorted(_results.glob("*_sealed_test_rehearsal"))
    is_real = bool(_real)
    run = _real[-1] if is_real else (_rehearsals[-1] if _rehearsals else None)
    if run is None:
        report = None
    else:
        report = pl.read_parquet(run / "report.parquet")
        if "part" not in report.columns:  # the rehearsal has one part
            report = report.with_columns(part=pl.lit("rehearsal: open boxes A, B, I"))
        report = report.with_columns(model=pl.col("row").replace_strict(ROW_NAMES))
    print(f"run: {run.name if run else 'none'}")
    return is_real, report, run


@app.cell(hide_code=True)
def _(is_real, report, run):
    mo.stop(report is None, mo.md("_No sealed test run and no rehearsal yet._"))
    if is_real:
        _row = report.filter(
            (pl.col("part") == MAIN_PART) & (pl.col("row") == PRIMARY)
        ).row(0, named=True)
        _side = "at or above" if _row["auc"] >= AUC_THRESHOLD else "below"
        _text = (
            f"**Primary row, part A ({_row['n']} fruit, {_row['bad']} not consumable): AUC "
            f"{_row['auc']:.3f} ({_row['auc_low']:.3f} to {_row['auc_high']:.3f}), {_side} "
            f"{AUC_THRESHOLD}.** At or above: consistent with cross-validation; below: the "
            f"cross-validation was too optimistic (protocol section 3). Run `{run.name}`."
        )
        _out = mo.callout(
            mo.md(_text), kind="success" if _side == "at or above" else "warn"
        )
    else:
        _out = mo.callout(
            mo.md(
                f"**Rehearsal, not the test.** Run `{run.name}`: open boxes A, B and I played the "
                "sealed boxes, to check the code. These numbers mean nothing about the test."
            ),
            kind="danger",
        )
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. All models, per part

    AUC with a 95 % interval from redrawing fruit; the difference is the primary row minus this
    model on the same fruit (reported, not ranked: protocol section 3). Recall and good fruit
    called bad at the frozen Youden cut-off and at 0.5. Part B (2425) is read on the AUC only: its
    cut-off is known not to transfer (`docs/methods_plsda.md`, section 24).
    """)
    return


@app.cell(hide_code=True)
def _(report):
    mo.stop(report is None)
    _table = report.select(
        "part",
        "model",
        "n",
        "bad",
        pl.format(
            "{} ({} to {})",
            pl.col("auc").round(3),
            pl.col("auc_low").round(3),
            pl.col("auc_high").round(3),
        ).alias("AUC (95 %)"),
        pl.when(pl.col("primary_minus_this").is_not_null())
        .then(
            pl.format(
                "{} ({} to {})",
                pl.col("primary_minus_this").round(3),
                pl.col("difference_low").round(3),
                pl.col("difference_high").round(3),
            )
        )
        .otherwise(pl.lit(""))
        .alias("primary minus this"),
        pl.col("recall_youden").round(2).alias("recall, Youden"),
        pl.col("good_called_bad_youden").round(2).alias("good called bad, Youden"),
        pl.col("recall_0.5").round(2).alias("recall, 0.5"),
        pl.col("good_called_bad_0.5").round(2).alias("good called bad, 0.5"),
    )
    mo.ui.tabs(
        {
            _part: mo.ui.table(
                _table.filter(pl.col("part") == _part).drop("part"),
                selection=None,
                page_size=10,
            )
            for _part in _table["part"].unique(maintain_order=True)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Per grade and per cause (Youden cut-off)

    Share called "not consumable" per true grade (grades 0 and 1: false alarms; 2 and 3: recall),
    and recall of the non-consumable fruit by cause. Compare with notebook 29 (cross-validation).
    """)
    return


@app.cell(hide_code=True)
def _(report):
    mo.stop(report is None)
    _grade_columns = [
        c
        for c in report.columns
        if c.startswith("called_bad_grade_") and c.endswith("_youden")
    ]
    _cause_columns = [
        c
        for c in report.columns
        if c.startswith("recall_") and c.endswith("_youden") and c != "recall_youden"
    ]
    _table = report.select(
        "part",
        "model",
        *[
            pl.col(c)
            .round(2)
            .alias(c.replace("called_bad_", "").replace("_youden", ""))
            for c in _grade_columns
        ],
        *[
            pl.col(c)
            .round(2)
            .alias(
                c.replace("recall_", "recall ").replace("_youden", "").replace("_", " ")
            )
            for c in _cause_columns
        ],
    )
    mo.ui.tabs(
        {
            _part: mo.ui.table(
                _table.filter(pl.col("part") == _part).drop("part"),
                selection=None,
                page_size=10,
            )
            for _part in _table["part"].unique(maintain_order=True)
        }
    )
    return


if __name__ == "__main__":
    app.run()
