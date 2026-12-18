import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="25 N-way PLS")

with app.setup(hide_code=True):
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from pearlatent.config import load_config
    from pearlatent.epo import fit_stretch_direction, remove_directions
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.npls import fit_npls
    from pearlatent.npls_run import SHAPES, run_name
    from pearlatent.plsda import (
        box_bootstrap_auc,
        classification_scores,
        paired_box_bootstrap_auc_difference,
        youden_cutoff,
    )
    from pearlatent.runs import (
        EPO_STRETCH_RUN_DIRS,
        PLSDA_BINARY23_RUN_DIRS,
        latest_run_dir,
    )

    LABELS = {
        "hugo_vae": "latent grid (x × y × z)",
        "hugo_vae_hr": "height × ring, means",
        "hugo_vae_hr_sd": "(mean, SD) × height × ring",
    }


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 25 N-way PLS

    **Question.** Does keeping the array structure of the latent (N-PLS) detect non-consumable
    fruit better than ordinary PLS on the unfolded latent, and what do its weight profiles show?

    **How it differs.** Ordinary PLS gives every cell its own weight. N-PLS gives one weight
    profile per way, and the weight of a cell is the product of its profile values. Per latent
    variable (LV) that is 96 numbers instead of 32,768 for the grid, 28 instead of 160 for
    height × ring.

    **Inputs.** The runs of `pearlatent.npls_run` (315 open 2526 fruit, 20 × 4-fold box
    cross-validation, centring only, with and without EPO on the stretch factor); the saved
    PLS-DA runs. **Outputs.** `derived/figures/25_*.png`.

    **Fruit list (18 December 2026).** The text was written on the 315 open 2526 fruit; since the
    second cut check of 14 December the code runs on 305 (`docs/outlier_rule.md`, section 11), so
    counts and numbers in the text can differ from the output. Final numbers:
    `docs/methods_plsda.md`, section 25.

    **Status.** **In use.** draft, 6 December 2026. LVs chosen by Ruben the same day (section 2). Method and the
    check against MATLAB, Solo and TensorLy: `docs/methods_npls.md`. Test boxes not used.
    """)
    return


@app.cell(hide_code=True)
def _():
    cfg = load_config()
    figure_dir = cfg.path("derived_dir") / "figures"
    results_dir = cfg.path("results_dir")

    def npls_run(row: str, epo: bool):
        """Folder of the newest N-PLS run for this input."""
        folder = latest_run_dir(results_dir, run_name(row, epo))
        if folder is None:
            raise FileNotFoundError("run: uv run python -m pearlatent.npls_run")
        return folder

    def pls_run(row: str, epo: bool):
        """Folder of the saved ordinary PLS-DA run for this input."""
        return (
            results_dir
            / (EPO_STRETCH_RUN_DIRS if epo else PLSDA_BINARY23_RUN_DIRS)[row]
        )

    return cfg, figure_dir, npls_run, pls_run


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Cross-validation error per number of LVs

    Orange: N-PLS. Blue: ordinary PLS on the same features. Top: without EPO. Bottom: with EPO.
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, npls_run, pls_run):
    curve_figure, _axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    _rows = []
    for _i, _epo in enumerate((False, True)):
        for _ax, (_row, _label) in zip(_axes[_i], LABELS.items(), strict=True):
            _n = pl.read_parquet(npls_run(_row, _epo) / "curves.parquet")
            _p = pl.read_parquet(pls_run(_row, _epo) / "curves.parquet")
            if not _epo:  # the older runs store several curves in one file
                _p = _p.filter(pl.col("curve") == "RMSECV, mean PRESS").rename(
                    {"error": "rmsecv"}
                )
            _p = _p.sort("n_lv")
            _ax.plot(_p["n_lv"], _p["rmsecv"], "o-", ms=4, label="ordinary PLS")
            _ax.plot(_n["n_lv"], _n["rmsecv"], "s-", ms=4, label="N-PLS")
            _ax.set_title(f"{_label}\n{'with' if _epo else 'without'} EPO", fontsize=10)
            _ax.set_xticks(range(1, 16, 2))
            _ax.grid(alpha=0.3)
            _rows.append(
                {
                    "input": _label,
                    "EPO": _epo,
                    **{
                        f"LV {_h}": round(_n["rmsecv"][_h - 1], 3) for _h in range(1, 8)
                    },
                }
            )
    for _ax in _axes[1]:
        _ax.set_xlabel("latent variables")
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("RMSECV (mean PRESS)")
    _axes[0, 0].legend()
    curve_figure.tight_layout()
    curve_figure.savefig(figure_dir / "25_rmsecv_curves.png", dpi=120)
    mo.vstack(
        [
            curve_figure,
            mo.md("N-PLS values:"),
            mo.ui.table(pl.DataFrame(_rows), selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Number of LVs (Ruben, at the elbow of the orange curves)

    Fill in the cell below, (input, with EPO): LVs. Section 3 appears when all six are filled.
    """)
    return


@app.cell
def _():
    CHOSEN_LV = {
        ("hugo_vae", False): 4,
        ("hugo_vae", True): 2,
        ("hugo_vae_hr", False): 4,
        ("hugo_vae_hr", True): 3,
        ("hugo_vae_hr_sd", False): 4,
        ("hugo_vae_hr_sd", True): 4,
    }
    return (CHOSEN_LV,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. N-PLS against ordinary PLS

    AUC with 95 % box bootstrap; recall and precision at the Youden cut-off. Difference: N-PLS
    minus ordinary PLS, paired on the same fruit.
    """)
    return


@app.cell(hide_code=True)
def _(CHOSEN_LV, npls_run, pls_run):
    if None in CHOSEN_LV.values():
        _out = mo.md("_Choose the LVs in section 2 first._")
    else:
        _rows = []
        for (_row, _epo), _h in CHOSEN_LV.items():
            _fruit = pl.read_parquet(npls_run(_row, _epo) / "fruit.parquet")
            _pls = pl.read_parquet(pls_run(_row, _epo) / "predictions.parquet")
            assert _fruit["fruit_id"].equals(_pls["fruit_id"]), "fruit order differs"
            _y, _box = _fruit["binary_23"].to_numpy(), _fruit["box"].to_numpy()
            # Mean of the 20 out-of-fold predictions, as for the PLS-DA rows.
            _score = np.load(npls_run(_row, _epo) / "predictions.npy")[
                :, :, _h - 1
            ].mean(axis=0)
            _low, _high, _ = box_bootstrap_auc(_score, _y, _box)
            _s = classification_scores(
                _score,
                _y,
                _fruit["defective"].to_numpy(),
                cutoff=youden_cutoff(_score, _y),
            )
            _d = paired_box_bootstrap_auc_difference(
                _score, _pls["prediction"].to_numpy(), _y, _box
            )
            _rows.append(
                {
                    "input": LABELS[_row],
                    "EPO": _epo,
                    "LVs": _h,
                    "AUC N-PLS": f"{_d['auc_a']:.3f} ({_low:.3f} to {_high:.3f})",
                    "AUC PLS": f"{_d['auc_b']:.3f}",
                    "difference": f"{_d['difference']:+.3f} ({_d['lower_95']:+.3f} to "
                    f"{_d['upper_95']:+.3f})",
                    "recall": round(_s["recall"], 2),
                    "precision": round(_s["precision"], 2),
                }
            )
        comparison = pl.DataFrame(_rows)
        print(comparison)
        _out = mo.ui.table(comparison, selection=None)
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. The weight profiles (one fit on all 315 fruit, with EPO)

    Each LV is the product of the profiles in its row. A positive product means: a higher value
    there goes with non-consumable. The sign of each LV is carried by the first panel; in the
    other panels the largest value is positive. x and y have no fixed meaning between fruit
    (free rotation about the stalk axis); height and ring do.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, figure_dir):
    _fruit = model_fruit(cfg)
    _healthy = (_fruit["defective"] == 0).to_numpy()
    # Order of the panels: the way that carries the sign first.
    _panels = {
        "hugo_vae": [(2, "z (0 = calyx end)"), (0, "x"), (1, "y")],
        "hugo_vae_hr": [(0, "height bin (0 = calyx end)"), (1, "ring (0 = axis)")],
        "hugo_vae_hr_sd": [
            (0, "statistic"),
            (1, "height bin (0 = calyx end)"),
            (2, "ring (0 = axis)"),
        ],
    }
    _n_lv = 3  # drawn, not a choice of the model size
    profile_figure, _axes = plt.subplots(3, 3, figsize=(12, 9))
    for _line, (_row, _ways) in zip(_axes, _panels.items(), strict=True):
        _x = load_features(cfg, _row, _fruit["fruit_id"].to_list()).astype(float)
        _p = fit_stretch_direction(
            _x,
            _healthy,
            _fruit["stretch_factor"].to_numpy(),
            _fruit["body_volume_cm3"].to_numpy(),
        )
        _model = fit_npls(
            remove_directions(_x, _p),
            _fruit["binary_23"].to_numpy(),
            SHAPES[_row],
            _n_lv,
        )
        for _a in range(_n_lv):
            _sign = 1.0
            # Last panel first: flip it positive and pass its sign on to the first panel.
            for _k in reversed(range(len(_ways))):
                _way, _name = _ways[_k]
                _v = _model.weights[_a][_way]
                if _k > 0:
                    _flip = np.sign(_v[np.abs(_v).argmax()])
                    _v, _sign = _v * _flip, _sign * _flip
                else:
                    _v = _v * _sign
                _ax = _line[_k]
                if _name == "statistic":
                    _ax.bar(
                        np.arange(2) + (_a - 1) * 0.25, _v, 0.25, label=f"LV {_a + 1}"
                    )
                    _ax.set_xticks([0, 1], ["mean", "SD"])
                else:
                    _ax.plot(_v, label=f"LV {_a + 1}")
                _ax.axhline(0, color="grey", lw=0.8)
                _ax.set_xlabel(_name)
        _line[0].set_title(LABELS[_row], fontsize=10, loc="left")
        _line[0].set_ylabel("weight")
        for _ax in _line[len(_ways) :]:
            _ax.set_visible(False)
    _axes[0, 0].legend(fontsize=8)
    profile_figure.tight_layout()
    profile_figure.savefig(figure_dir / "25_weight_profiles.png", dpi=120)
    profile_figure
    return


if __name__ == "__main__":
    app.run()
