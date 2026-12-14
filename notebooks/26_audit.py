import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="26 Audit")

with app.setup(hide_code=True):
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from sklearn.metrics import roc_auc_score

    from pearlatent.config import load_config
    from pearlatent.plsda import (
        box_bootstrap_auc,
        paired_box_bootstrap_auc_difference,
        youden_cutoff,
    )
    from pearlatent.runs import AUDIT_RUN_DIR

    LABELS = {
        "hugo_vae_hr_sd": "Hugo's latent",
        "ct_128_hr_sd": "CT at 128³",
        "ct_32_hr_sd": "CT at 32³",
        "random_init_hr_sd": "random encoder",
        "hugo_vae": "Hugo's latent, full grid",
        "ct_32": "CT at 32³, full grid",
        "tissue_features": "10 tissue features",
        "med3d": "Med3D",
    }


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 26 Audit of the modelling choices

    **Question.** Do the results hold when the choices behind them are changed, and is the latent
    compared fairly with the CT?

    **Inputs.** The run `AUDIT_RUN_DIR` of `pearlatent.audit_run`: 315 open 2526 fruit, 20 × 4-fold
    box cross-validation, and Hugo's 61 usable 2425 validation fruit. **Outputs.**
    `derived/figures/26_*.png`.

    **Status.** in use, 14 December 2026. Test boxes F, J, M not used.

    **Ruben is asked for something in sections 1, 2 and 3.**
    """)
    return


@app.cell(hide_code=True)
def _():
    _cfg = load_config()
    figure_dir = _cfg.path("derived_dir") / "figures"
    run_dir = _cfg.path("results_dir") / AUDIT_RUN_DIR
    fruit = pl.read_parquet(run_dir / "fruit.parquet")
    y = fruit["binary_23"].to_numpy()
    boxes = fruit["box"].to_numpy()
    grade = fruit["defective"].to_numpy()
    checks = json.loads((run_dir / "checks.json").read_text())

    def row_predictions(row: str, epo: bool) -> np.ndarray:
        """Out-of-fold predictions (repeat, fruit, LVs) of one row."""
        return np.load(run_dir / "rows" / f"{row}__{'epo' if epo else 'plain'}.npy")

    return boxes, checks, figure_dir, fruit, grade, row_predictions, run_dir, y


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Error curves of the new rows

    All four panels use the same summary: mean and SD per height × ring bin, 320 numbers per
    fruit. Grey lines: the 20 repeats. Black: their mean (RMSECV). Dashed: the error of always
    predicting the share of bad fruit.

    - **CT at 128³**: the bins are filled with the voxels themselves, not with averages of 4³
      voxels. It is the CT at the resolution the encoder received.
    - **CT at 32³ with EPO**: so far only the latent rows had EPO.
    - **Random encoder**: Hugo's network with untrained, random weights.

    **Ruben: choose the number of LVs at the elbow of each black line and fill it in below.**
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, row_predictions, y):
    _panels = [
        ("ct_128_hr_sd", False),
        ("ct_128_hr_sd", True),
        ("ct_32_hr_sd", True),
        ("random_init_hr_sd", True),
    ]
    curve_figure, _axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    _table = []
    for _ax, (_row, _epo) in zip(_axes, _panels, strict=True):
        _errors = (row_predictions(_row, _epo) - y[None, :, None]) ** 2
        _per_repeat = np.sqrt(_errors.mean(axis=1))  # (repeat, LVs)
        _mean = np.sqrt(_errors.mean(axis=(0, 1)))  # from the mean PRESS
        _lvs = np.arange(1, len(_mean) + 1)
        _ax.plot(_lvs, _per_repeat.T, color="0.8", lw=0.7)
        _ax.plot(_lvs, _mean, "ko-", ms=4)
        _ax.axhline(y.std(), color="0.4", ls="--", lw=1)
        _title = f"{LABELS[_row]}, {'with' if _epo else 'without'} EPO"
        _ax.set_title(_title, fontsize=10)
        _ax.set_xlabel("latent variables")
        _ax.set_xticks(range(1, 16, 2))
        _table.append(
            {"row": _title} | {f"LV {h}": round(_mean[h - 1], 3) for h in range(1, 9)}
        )
    _axes[0].set_ylabel("RMSECV")
    curve_figure.tight_layout()
    curve_figure.savefig(figure_dir / "26_rmsecv_new_rows.png", dpi=120)
    mo.vstack([curve_figure, mo.ui.table(pl.DataFrame(_table), selection=None)])
    return


@app.cell
def _():
    # (row, with EPO): LVs. The last four chosen by Ruben on the curves above, 14 December 2026.
    CHOSEN_LV = {
        ("hugo_vae_hr_sd", False): 3,  # saved row, 9 November 2026
        ("hugo_vae_hr_sd", True): 2,  # final row, 27 November 2026
        ("ct_32_hr_sd", False): 3,  # final row, 9 November 2026
        ("ct_128_hr_sd", False): 3,
        ("ct_128_hr_sd", True): 2,
        ("ct_32_hr_sd", True): 2,
        ("random_init_hr_sd", True): 2,
    }
    return (CHOSEN_LV,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Latent against CT and against the random encoder

    Same bins, fruit, folds and model. *Difference*: the final latent row (with EPO) minus this
    row, paired over the 12 boxes; an interval that includes 0 means no clear difference. The last
    columns: AUC of each browning grade without cavity against grade 0.

    **Ruben, once the table appears:** how would you put the difference between the latent and the
    CT at 128³ into one sentence? And what does the random encoder tell you?
    """)
    return


@app.cell(hide_code=True)
def _(CHOSEN_LV, boxes, fruit, grade, row_predictions, y):
    if None in CHOSEN_LV.values():
        _out = mo.md("_Choose the LVs in section 1 first._")
    else:
        _score = {
            _key: row_predictions(*_key)[:, :, _h - 1].mean(axis=0)
            for _key, _h in CHOSEN_LV.items()
        }
        _final = _score["hugo_vae_hr_sd", True]
        _browning = fruit["browning"].to_numpy()
        _no_cavity = fruit["cavity"].to_numpy() == 0
        _rows = []
        for (_row, _epo), _p in _score.items():
            _low, _high, _ = box_bootstrap_auc(_p, y, boxes)
            _d = paired_box_bootstrap_auc_difference(_final, _p, y, boxes)
            _line = {
                "row": LABELS[_row],
                "EPO": "yes" if _epo else "no",
                "LVs": CHOSEN_LV[_row, _epo],
                "AUC": f"{_d['auc_b']:.3f} ({_low:.3f} to {_high:.3f})",
                "final latent minus this": f"{_d['difference']:+.3f} "
                f"({_d['lower_95']:+.3f} to {_d['upper_95']:+.3f})",
            }
            for _g in (1, 2, 3):
                _bad = (_browning == _g) & _no_cavity
                _use = _bad | (grade == 0)
                _line[f"browning {_g}"] = round(roc_auc_score(_bad[_use], _p[_use]), 2)
            _rows.append(_line)
        _out = mo.ui.table(pl.DataFrame(_rows), selection=None)
        print(pl.DataFrame(_rows))
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. The 2526 models on the 2425 season

    Each dot is one 2425 fruit, scored by a model fitted on 2526 only. Open dots: good fruit
    (grade 0 or 1). Filled dots: bad fruit. Dashed: the cut-off chosen on 2526 (Youden). Dotted:
    the median score of good fruit in 2526. Good fruit above the dashed line are called bad.

    What differs between the good fruit of the two seasons: most of the 2425 ones were scanned at
    harvest, not after storage, and they have almost no stalk, so they fill more of the grid.

    **Ruben: which of these do you think moves the latent scores up, and is there anything about
    the harvest or the scanning of 2425 that I do not know?**
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, run_dir):
    _all = pl.read_parquet(run_dir / "transfer_2425.parquet")
    _rows = ("hugo_vae_hr_sd", "ct_32_hr_sd", "tissue_features", "med3d")
    _groups = ("harvest", "optimal_storage", "suboptimal_storage")
    transfer_figure, _axes = plt.subplots(1, 4, figsize=(14, 4.2))
    _rng = np.random.default_rng(0)  # sideways spread of the dots only
    _table = []
    for _ax, _row in zip(_axes, _rows, strict=True):
        _t = _all.filter(pl.col("row") == _row)
        _cut, _median = _t["cutoff_youden_2526"][0], _t["median_good_2526"][0]
        _bad = (_t["defective"] >= 2).to_numpy()
        _score = _t["score"].to_numpy()
        _x = np.array([_groups.index(s) for s in _t["storage"]], dtype=float)
        _x += _rng.uniform(-0.2, 0.2, len(_x))
        _ax.scatter(_x[~_bad], _score[~_bad], fc="none", ec="tab:blue", label="good")
        _ax.scatter(_x[_bad], _score[_bad], color="tab:red", s=20, label="bad")
        _ax.axhline(_cut, color="k", ls="--", lw=1)
        _ax.axhline(_median, color="0.5", ls=":", lw=1.5)
        _ax.set_xticks(range(3), ["harvest", "optimal\nstorage", "suboptimal\nstorage"])
        _ax.set_title(LABELS[_row], fontsize=10)
        _good = _score[~_bad]
        _shifted = _score - np.median(_good) + _median
        _table.append(
            {
                "row": LABELS[_row],
                "good fruit": len(_good),
                "good called bad, 2526": f"{_t['good_called_bad_2526'][0]:.0%}",
                "good called bad, 2425": f"{(_good >= _cut).mean():.0%}",
                "bad found, 2425": f"{(_score[_bad] >= _cut).mean():.0%}",
                "good called bad, 2425, scores moved to the 2526 level": f"{(_shifted[~_bad] >= _cut).mean():.0%}",
            }
        )
    _axes[0].set_ylabel("score")
    _axes[0].legend(loc="upper left")
    transfer_figure.tight_layout()
    transfer_figure.savefig(figure_dir / "26_transfer_2425.png", dpi=120)
    print(pl.DataFrame(_table))
    mo.vstack([transfer_figure, mo.ui.table(pl.DataFrame(_table), selection=None)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The same plot for 2526

    The 315 open fruit, each scored by models that never saw its box (mean of 20 repeats). Top:
    per defective grade. Bottom: per box, to see whether the good fruit of some boxes sit higher,
    as the 2425 fruit do. Dashed: the Youden cut-off. Dash-dotted: 0.5. Dotted: the median of the
    good fruit. The Youden cut-off was chosen on these same scores, so it looks slightly better
    here than it is.
    """)
    return


@app.cell(hide_code=True)
def _(boxes, figure_dir, grade, run_dir, y):
    _all = pl.read_parquet(run_dir / "classifiers.parquet").filter(
        pl.col("model") == "PLS, LVs by eye"
    )
    _rows = ("hugo_vae_hr_sd", "ct_32_hr_sd", "tissue_features", "med3d")
    _names = np.unique(boxes)
    own_season_figure, _axes = plt.subplots(2, 4, figsize=(14, 8), sharey="col")
    _rng = np.random.default_rng(0)  # sideways spread of the dots only
    _bad, _table = y == 1, []
    for _col, _row in enumerate(_rows):
        _score = _all.filter(pl.col("row") == _row)["score"].to_numpy()
        _cut, _median = youden_cutoff(_score, y), np.median(_score[~_bad])
        for _ax, _place in (
            (_axes[0, _col], grade.astype(float)),
            (_axes[1, _col], np.searchsorted(_names, boxes).astype(float)),
        ):
            _x = _place + _rng.uniform(-0.25, 0.25, len(y))
            _ax.scatter(
                _x[~_bad], _score[~_bad], fc="none", ec="tab:blue", s=18, label="good"
            )
            _ax.scatter(_x[_bad], _score[_bad], color="tab:red", s=10, label="bad")
            _ax.axhline(_cut, color="k", ls="--", lw=1)
            _ax.axhline(0.5, color="k", ls="-.", lw=0.8)
            _ax.axhline(_median, color="0.5", ls=":", lw=1.5)
        _axes[0, _col].set_title(LABELS[_row], fontsize=10)
        _axes[0, _col].set_xticks(range(4))
        _axes[0, _col].set_xlabel("defective grade")
        _axes[1, _col].set_xticks(
            range(len(_names)), [b.removeprefix("2526_") for b in _names]
        )
        _axes[1, _col].set_xlabel("box")
        _line = {"row": LABELS[_row]}
        for _name, _c in ((f"Youden ({_cut:.2f})", _cut), ("0.5", 0.5)):
            _key = "Youden" if _name.startswith("Y") else "0.5"
            _line |= {
                f"{_key}: cut-off": round(_c, 2),
                f"{_key}: bad found (of {_bad.sum()})": int((_score[_bad] >= _c).sum()),
                f"{_key}: good called bad (of {(~_bad).sum()})": int(
                    (_score[~_bad] >= _c).sum()
                ),
            }
        _table.append(_line)
    _axes[0, 0].set_ylabel("score")
    _axes[1, 0].set_ylabel("score")
    _axes[0, 0].legend(loc="upper left")
    own_season_figure.tight_layout()
    own_season_figure.savefig(figure_dir / "26_scores_2526.png", dpi=120)
    print(pl.DataFrame(_table))
    mo.vstack([own_season_figure, mo.ui.table(pl.DataFrame(_table), selection=None)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Would another choice have given another result?

    To read, nothing to decide.

    **Other models.** Their settings are chosen inside the training boxes. *PLS, nested* chooses its
    LVs that way too, so it shows what choosing them by eye adds. *Difference*: this model minus
    PLS with the LVs by eye, paired over the boxes. *One repeat*: the mean AUC of single repeats,
    without averaging the 20 predictions of a fruit.
    """)
    return


@app.cell(hide_code=True)
def _(boxes, run_dir, y):
    _t = pl.read_parquet(run_dir / "classifiers.parquet")
    _rows = []
    for (_row,), _part in _t.group_by("row", maintain_order=True):
        _base = _part.filter(pl.col("model") == "PLS, LVs by eye")["score"].to_numpy()
        for (_model,), _m in _part.group_by("model", maintain_order=True):
            _d = paired_box_bootstrap_auc_difference(
                _m["score"].to_numpy(), _base, y, boxes
            )
            _name = "PLS, nested" if _model == "PLS" else _model
            _rows.append(
                {
                    "features": LABELS[_row],
                    "model": _name,
                    "AUC": round(_d["auc_a"], 3),
                    "one repeat": round(_m["mean_single_repeat_auc"][0], 3),
                    "difference": ""
                    if _name == "PLS, LVs by eye"
                    else f"{_d['difference']:+.3f} "
                    f"({_d['lower_95']:+.3f} to {_d['upper_95']:+.3f})",
                }
            )
    print(pl.DataFrame(_rows))
    mo.ui.table(pl.DataFrame(_rows), selection=None, page_size=30)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Other fruit, other EPO, shuffled labels** (final latent row, 2 LVs).
    """)
    return


@app.cell(hide_code=True)
def _(checks, run_dir, y):
    _v = pl.read_parquet(run_dir / "epo_variants.parquet")
    _null = np.array(checks["shuffled_within_box_auc"])
    _auc = {v: roc_auc_score(y, _v[v]) for v in _v.columns if v != "fruit_id"}
    _rows = [
        ("final row: EPO fitted on healthy fruit", f"{_auc['healthy']:.3f}"),
        ("EPO fitted on all fruit, no label used", f"{_auc['all']:.3f}"),
        ("EPO on all fruit, at equal grade", f"{_auc['all_with_grade']:.3f}"),
        (
            "EPO on healthy fruit, size not held equal",
            f"{_auc['healthy_stretch_only']:.3f}",
        ),
        (
            "the 31 faulty volumes kept in (346 fruit)",
            f"{checks['all_volumes']['auc']:.3f}",
        ),
        (
            "without browning 3 + cavity 3 (298 fruit)",
            f"{checks['without_b3c3']['auc']:.3f}",
        ),
        (
            f"labels shuffled in each box, {len(_null)} times: within-box AUC (0.5 = no leak)",
            f"{_null.mean():.3f} (SD {_null.std():.3f})",
        ),
    ]
    _table = pl.DataFrame(_rows, schema=["check", "AUC"], orient="row")
    print(_table)
    mo.ui.table(_table, selection=None)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Browning against cavity

    Only fruit with a clear defect: browning ≥ 2 without cavity (50) against cavity ≥ 2, with or
    without browning (61). An AUC of 0.5 means the model cannot tell which defect it is. Air
    fraction: the share of air inside the fruit, one number, no model. No EPO, because there is no
    healthy fruit in this group to fit it on.
    """)
    return


@app.cell(hide_code=True)
def _(run_dir):
    _f = pl.read_parquet(run_dir / "defect_type_fruit.parquet")
    _y, _b = _f["is_browning"].to_numpy(), _f["box"].to_numpy()
    _rows = []
    for _path in sorted((run_dir / "defect_type").glob("*.npy")):
        _p = np.load(_path).mean(axis=0)  # (fruit, LVs)
        _low, _high, _ = box_bootstrap_auc(_p[:, 1], _y, _b)
        _rows.append(
            {
                "row": LABELS[_path.stem],
                "AUC, 2 LVs": f"{roc_auc_score(_y, _p[:, 1]):.2f} ({_low:.2f} to {_high:.2f})",
                "AUC, 3 LVs": f"{roc_auc_score(_y, _p[:, 2]):.2f}",
            }
        )
    _air = -_f["air_fraction"].to_numpy()  # less air points to browning
    _low, _high, _ = box_bootstrap_auc(_air, _y, _b)
    _rows.append(
        {
            "row": "air fraction alone",
            "AUC, 2 LVs": f"{roc_auc_score(_y, _air):.2f} ({_low:.2f} to {_high:.2f})",
            "AUC, 3 LVs": "",
        }
    )
    print(pl.DataFrame(_rows))
    mo.ui.table(pl.DataFrame(_rows), selection=None)
    return


if __name__ == "__main__":
    app.run()
