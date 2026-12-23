import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="24 Meeting of 8 December")

with app.setup(hide_code=True):
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    import polars as pl

    from pearlatent.config import load_config
    from pearlatent.epo import fit_stretch_direction, remove_directions
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.npls import fit_npls
    from pearlatent.plsda import paired_box_bootstrap_auc_difference
    from pearlatent.runs import (
        ENCODING_RUN_DIR,
        EPO_STRETCH_RUN_DIRS,
        PLSDA_BINARY23_RUN_DIRS,
        STRETCH_CHECK_RUN_DIR,
        latest_run_dir,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 24 Meeting with Hugo, 8 December 2026

    **Question.** What changed since 24 November, and what is needed to finish the models?

    1. The original volumes show two different things behind "size": the **stretch** to 128
       voxels (an artefact, now removed from the latent rows) and **real fruit size** (biology,
       kept). The AUC does not change.
    2. Larger fruit are more often non-consumable, but the models see more than size.
    3. N-way PLS shows where the signal sits (around the core). It
       does not beat the best row.
    4. The ResNet-18 is ready to run. It needs the workstation.

    All numbers: 12 open 2526 boxes, 315 fruit (145 grade 0, 129 non-consumable). Test boxes F,
    J, M are still closed.

    Sections 1 to 8 are for the meeting. Sections A to E are the detail behind them.
    Section F is a side finding.

    **Inputs.** Hugo's 2526 volumes before and after the rescaling (two fruit); the real-size
    run; the stretch check; the saved PLS-DA runs without and with EPO; the latent
    height-radius features; the newest full ResNet-18 run, if there is one. **Outputs.** Figures
    in `derived/figures/24_*.png`. Fitted here: the N-PLS model of the map (section 5) and
    the EPO direction (section C), only to draw them. All scores come from saved runs.

    **Fruit list (18 December 2026).** The text was written on the 315 open 2526 fruit; since the
    second cut check of 14 December the code runs on 305 (`docs/outlier_rule.md`, section 11), so
    counts and numbers in the text can differ from the output. Final numbers:
    `docs/methods_plsda.md`, section 25.

    **Status.** **Record only:** kept as the record of a finished step; not part of the current results. Written 6 December 2026. Replaces notebook 23 (27 November), fused into this one.
    What to say: the meeting brief of 2026-12-08 in `private/meetings/`. Methods: `docs/methods_plsda.md` sections 20 to 23.
    """)
    return


@app.cell(hide_code=True)
def _():
    cfg = load_config()
    figure_dir = cfg.path("derived_dir") / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    results_dir = cfg.path("results_dir")
    return cfg, figure_dir, results_dir


@app.cell(hide_code=True)
def _(cfg):
    # The model fruit with stretch factor, real body volume and stalk length (mm).
    fruit = model_fruit(cfg)
    print(f"model fruit {fruit.height}")
    return (fruit,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. What the original volumes show

    Every fruit is scaled to 128 voxels in length, stalk included. Top: original, in mm. Bottom:
    the 128³ volume the encoder sees. There the small fruit (95 cm³) is larger than the big
    one (261 cm³), whose stalk also takes up part of the 128 voxels.

    - The rescaling is the same along all axes (ratio 0.993 ± 0.005).
    - A long stalk and a large fruit both mean more shrinking (healthy fruit, Spearman with the
      stretch factor: stalk −0.77, real volume −0.47). Stalk and real volume are unrelated (0.00).
    """)
    return


@app.cell(hide_code=True)
def _(cfg, figure_dir, fruit):
    _sorted = fruit.sort("stretch_factor")
    _pair = [_sorted.row(-1, named=True), _sorted.row(0, named=True)]
    _voxel = 0.6267
    rescaling_figure, _axes = plt.subplots(2, 2, figsize=(8, 8))
    for _c, _f in enumerate(_pair):
        _stem = _f["fruit_id"].split("_", 1)[1]
        _orig = np.asarray(
            nib.load(cfg.path("ct_orig_dir_2526") / f"{_stem}.nii").dataobj
        )
        _resc = np.asarray(nib.load(cfg.path("ct_dir_2526") / f"{_stem}.nii").dataobj)
        _o = _orig[
            _orig.shape[0] // 2
        ].T  # slice through the middle; stem–calyx axis upwards
        _axes[0, _c].imshow(
            _o,
            origin="lower",
            cmap="gray",
            extent=(0, _o.shape[1] * _voxel, 0, _o.shape[0] * _voxel),
        )
        _axes[0, _c].set_xlim(0, 120)
        _axes[0, _c].set_ylim(0, 180)
        _axes[0, _c].set_title(
            f"{_f['fruit_id']} original: {_f['fruit_length_mm']:.0f} mm, "
            f"{_f['body_volume_cm3']:.0f} cm³"
        )
        _axes[0, _c].set_xlabel("mm")
        _filled = np.flatnonzero((_resc > 0).any(axis=(1, 2)))
        _middle = (_filled[0] + _filled[-1]) // 2
        _axes[1, _c].imshow(_resc[_middle].T, origin="lower", cmap="gray")
        _axes[1, _c].set_title(f"128³ volume: s = {_f['stretch_factor']:.2f}")
        _axes[1, _c].set_xlabel("voxel")
    rescaling_figure.tight_layout()
    rescaling_figure.savefig(
        figure_dir / "24_1_rescaling.png", dpi=120, bbox_inches="tight"
    )
    rescaling_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Larger fruit are more often defective, but the models see more than size

    Left: real volume per grade; size alone gives AUC 0.79 (within a box 0.75). Right: AUC among
    fruit of similar size. Size alone drops to 0.58 to 0.71, the latent and Med3D stay above 0.9.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, figure_dir, fruit):
    _check_dir = cfg.path("results_dir") / STRETCH_CHECK_RUN_DIR
    size_auc = pl.read_parquet(_check_dir / "size_auc.parquet")
    thirds = pl.read_parquet(_check_dir / "auc_by_size_third.parquet")
    _shown_rows = {
        "size alone": "size alone",
        "hugo_vae_hr_sd": "latent height-radius mean + SD",
        "hugo_vae_hr_sd_epo_stretch": "same, with EPO on the stretch (final)",
        "med3d": "Med3D",
        "ct_32_hr_sd": "CT 32³ height-radius mean + SD",
    }
    size_figure, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    _grades = [0, 1, 2, 3]
    _axes[0].boxplot(
        [
            fruit.filter(pl.col("defective") == g)["body_volume_cm3"].to_numpy()
            for g in _grades
        ],
        tick_labels=[
            f"{g}\n(n={fruit.filter(pl.col('defective') == g).height})" for g in _grades
        ],
    )
    _axes[0].set_xlabel("defective grade")
    _axes[0].set_ylabel("real body volume (cm³)")
    _auc = size_auc.filter(pl.col("measure") == "body_volume_cm3").row(0, named=True)
    _axes[0].set_title(
        f"size alone for binary_23: AUC {_auc['auc']:.2f} ({_auc['low']:.2f} to {_auc['high']:.2f})"
    )
    for _k, (_row, _label) in enumerate(_shown_rows.items()):
        _part = thirds.filter(pl.col("row") == _row).sort("size_group")
        _x = np.arange(3) + (_k - 2) * 0.15
        _axes[1].errorbar(
            _x,
            _part["auc"],
            yerr=[_part["auc"] - _part["low"], _part["high"] - _part["auc"]],
            fmt="o",
            capsize=3,
            label=_label,
        )
    _limits = thirds.filter(pl.col("row") == "size alone").sort("size_group")
    _axes[1].set_xticks(
        range(3),
        [
            f"{lo:.0f}–{hi:.0f} cm³"
            for lo, hi in zip(_limits["volume_min"], _limits["volume_max"], strict=True)
        ],
    )
    _axes[1].axhline(0.5, color="grey", lw=0.8, ls=":")
    _axes[1].set_ylabel("AUC inside the third (95 % box bootstrap)")
    _axes[1].set_xlabel("third of real body volume")
    _axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    size_figure.tight_layout()
    size_figure.savefig(figure_dir / "24_3_size_and_defect.png", dpi=120)
    size_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. The model no longer reacts to the stretch

    **Problem.** A healthy pear should get a low score whatever its stalk length or stretch. But
    among healthy pears, the latent score went up a little when the pear was stretched more.
    That is our preprocessing, not browning.

    **Fix.** Find the pattern in the latent that changes with the stretch, between healthy pears
    of the same real size, and remove it from every pear (external parameter orthogonalisation,
    EPO).

    **Result.** Each dot: how strongly the score of healthy pears follows something. 0 = not at
    all. Blue is before, orange is after.

    - Stretch and stalk: now close to 0. That is what we wanted.
    - Real size: still there. We keep it on purpose, because larger pears really brown more.
    - Detection is just as good: AUC 0.957 before, 0.958 after.

    **Caveat.** Only 145 healthy pears, so the lines (95 % intervals) are wide. All three latent
    rows: section E.
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, results_dir):
    _links = {  # drawn from bottom to top
        "volume_given_stretch": "real size",
        "stalk_given_volume": "stalk length",
        "stretch_given_volume": "stretch",
    }
    _saved = json.loads(
        (
            results_dir / EPO_STRETCH_RUN_DIRS["hugo_vae_hr_sd"] / "scores.json"
        ).read_text()
    )["healthy_links"]
    link_figure, _ax = plt.subplots(figsize=(8, 3.2))
    for _key, _offset, _name in (
        ("without", 0.12, "before (without EPO)"),
        ("with", -0.12, "after (with EPO)"),
    ):
        _l = _saved[_key]
        _v = np.array([_l[k] for k in _links])
        _low = np.array([_l[f"{k}_low"] for k in _links])
        _high = np.array([_l[f"{k}_high"] for k in _links])
        _ax.errorbar(
            _v,
            np.arange(3) + _offset,
            xerr=[_v - _low, _high - _v],
            fmt="o",
            capsize=3,
            label=_name,
        )
    _ax.axvline(0, color="grey", lw=0.8)
    _ax.set_yticks(range(3), list(_links.values()))
    _ax.set_xlim(-0.65, 0.65)
    _ax.set_xlabel("link with the score of healthy pears (partial Spearman, 0 = none)")
    _ax.set_title("best latent row (height-radius mean + SD)", fontsize=10)
    _ax.legend(fontsize=8, loc="upper left")
    link_figure.tight_layout()
    link_figure.savefig(figure_dir / "24_9_links_best_row.png", dpi=120)
    link_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. The rows that go to the sealed test, so far

    Latent rows with EPO, the others without. Recall and precision at the Youden cut-off.
    """)
    return


@app.cell(hide_code=True)
def _(results_dir):
    _labels = {
        "hugo_vae_hr_sd": "latent height-radius mean + SD",
        "med3d": "Med3D",
        "tissue_features": "tissue features",
        "ct_32_hr_sd": "CT 32³ height-radius mean + SD",
        "hugo_vae_hr": "latent height-radius",
        "hugo_vae": "latent grid",
        "ct_32_hr": "CT 32³ height-radius",
        "ct_32": "CT 32³ grid",
    }
    # The EPO runs replace the runs without EPO for the three latent rows.
    final_run_dirs = {**PLSDA_BINARY23_RUN_DIRS, **EPO_STRETCH_RUN_DIRS}
    _rows = []
    for _row, _label in _labels.items():
        _s = json.loads(
            (results_dir / final_run_dirs[_row] / "scores.json").read_text()
        )
        _low, _high = _s["auc_box_bootstrap_95"]
        _rows.append(
            {
                "row": _label,
                "LVs": _s["n_lv"],
                "AUC": _s["auc"],
                "low": _low,
                "high": _high,
                "recall": _s["youden"]["recall"],
                "precision": _s["youden"]["precision"],
            }
        )
    final_rows = pl.DataFrame(_rows)
    return final_rows, final_run_dirs


@app.cell(hide_code=True)
def _(final_run_dirs, results_dir):
    def compare_with_latent(other: pl.DataFrame) -> dict:
        """AUC of the final latent row minus AUC of `other`, paired box bootstrap.

        In: out-of-fold predictions with `fruit_id` and `score`. Both must hold the same fruit.
        """
        latent = pl.read_parquet(
            results_dir / final_run_dirs["hugo_vae_hr_sd"] / "predictions.parquet"
        )
        both = latent.join(other, on="fruit_id", validate="1:1")
        assert both.height == latent.height == other.height, "not the same fruit"
        return paired_box_bootstrap_auc_difference(
            both["prediction"].to_numpy(),
            both["score"].to_numpy(),
            both["binary_23"].to_numpy(),
            both["box"].to_numpy(),
        )

    return (compare_with_latent,)


@app.cell(hide_code=True)
def _(
    compare_with_latent,
    figure_dir,
    final_rows,
    final_run_dirs,
    results_dir,
):
    _med3d = pl.read_parquet(
        results_dir / final_run_dirs["med3d"] / "predictions.parquet"
    ).select("fruit_id", score="prediction")
    _d = compare_with_latent(_med3d)
    _text = (
        f"Best latent row minus Med3D, same fruit: {_d['difference']:+.3f} "
        f"({_d['lower_95']:+.3f} to {_d['upper_95']:+.3f}). No difference found."
    )
    print(_text)
    rows_figure, _ax = plt.subplots(figsize=(8, 3.8))
    _y = list(range(final_rows.height))[::-1]  # first row at the top
    _ax.errorbar(
        final_rows["AUC"],
        _y,
        xerr=[
            final_rows["AUC"] - final_rows["low"],
            final_rows["high"] - final_rows["AUC"],
        ],
        fmt="o",
        capsize=3,
    )
    _ax.set_yticks(_y, final_rows["row"])
    _ax.set_xlim(0.75, 1.0)
    _ax.grid(axis="x", alpha=0.3)
    _ax.set_xlabel("AUC, consumable against non-consumable (95 % box bootstrap)")
    rows_figure.tight_layout()
    rows_figure.savefig(figure_dir / "24_final_rows.png", dpi=120)
    mo.vstack(
        [
            rows_figure,
            mo.md(_text),
            mo.ui.table(
                final_rows.with_columns(pl.selectors.float().round(3)), selection=None
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. N-way PLS: where in the pear the score comes from

    N-PLS keeps the height × ring structure of the latent instead of unfolding it into one long
    row. The model: mean and SD per height and ring, with EPO, 4 latent variables.

    A bad pear gets a higher score than a healthy one. The map shows **which part of the pear
    that difference comes from**. Red: this part raises the score of bad pears.

    - About 90 % comes from a zone around the core, 20 to 60 % up from the calyx end.
    - Bad pears without any cavity (right) show the same zone, so it is not only the holes.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, fruit):
    _x = load_features(cfg, "hugo_vae_hr_sd", fruit["fruit_id"].to_list()).astype(float)
    _healthy = (fruit["defective"] == 0).to_numpy()
    _bad = (fruit["binary_23"] == 1).to_numpy()
    _no_cavity = (fruit["cavity"] == 0).to_numpy()
    _boxes = fruit["box"].to_numpy()

    def _score_maps(keep: np.ndarray, groups: dict) -> dict:
        """Per group of bad fruit, the part of the score difference with healthy fruit per bin.

        Fit on the `keep` fruit. Part of a feature = its regression coefficient × (its mean in
        the bad fruit − its mean in the healthy fruit). The 320 parts add up to the difference
        in mean score. The mean and SD part of a bin are added: (20 heights, 8 rings).
        """
        direction = fit_stretch_direction(
            _x[keep],
            _healthy[keep],
            fruit["stretch_factor"].to_numpy()[keep],
            fruit["body_volume_cm3"].to_numpy()[keep],
        )
        x = remove_directions(_x, direction)
        # 4 latent variables: Ruben, 6 December 2026 (notebook 25).
        model = fit_npls(x[keep], fruit["binary_23"].to_numpy()[keep], (2, 20, 8), 4)
        maps = {}
        for name, group in groups.items():
            gap = x[keep & group].mean(axis=0) - x[keep & _healthy].mean(axis=0)
            parts = (model.regression_array(4) * gap).reshape(2, 20, 8)
            maps[name] = parts.sum(axis=0)
        return maps

    score_maps = _score_maps(
        np.ones(len(_bad), dtype=bool),
        {"all bad pears": _bad, "bad pears without cavity": _bad & _no_cavity},
    )
    for _name, _map in score_maps.items():
        _zone = (
            _map[4:12, :5].sum() / _map.sum()
        )  # height 0.20 to 0.60, inner 5 of 8 rings
        print(
            f"{_name}: score difference {_map.sum():.2f}, share from the zone {_zone:.0%}"
        )
    # Does one box make the map? Refit without each box and compare.
    _whole = score_maps["all bad pears"].ravel()
    _similar = []
    for _box in np.unique(_boxes):
        _map = _score_maps(_boxes != _box, {"bad": _bad})["bad"].ravel()
        _similar.append(_map @ _whole / np.linalg.norm(_map) / np.linalg.norm(_whole))
    print(f"lowest similarity (cosine) when one box is left out: {min(_similar):.2f}")
    score_map_counts = {
        "all bad pears": int(_bad.sum()),
        "bad pears without cavity": int((_bad & _no_cavity).sum()),
    }
    return score_map_counts, score_maps


@app.cell(hide_code=True)
def _(cfg, figure_dir, fruit, score_map_counts, score_maps):
    # Pear outline to draw the map in: mean radius of the body cells at 21 heights.
    _run = cfg.path("derived_dir") / ENCODING_RUN_DIR
    _manifest = pl.read_parquet(_run / "manifest.parquet").with_row_index("position")
    _positions = fruit.select("fruit_id").join(
        _manifest.select("fruit_id", "position"), on="fruit_id", validate="1:1"
    )["position"]
    _masks = np.load(_run / "masks.npy", mmap_mode="r")
    _heights = np.linspace(0, 1, 21)
    _radii, _lengths = [], []
    for _position in _positions:
        _area = (_masks[_position] > 0).sum(axis=(0, 1))  # body cells per slice
        _area = _area[_area > 0]
        _at = (np.arange(len(_area)) + 0.5) / len(_area)
        _radii.append(np.interp(_heights, _at, np.sqrt(_area / np.pi)))
        _lengths.append(len(_area))
    _radius, _length = np.mean(_radii, axis=0), np.mean(_lengths)

    map_figure, _axes = plt.subplots(1, 2, figsize=(9, 5.5), sharey=True)
    # Percent of the whole score difference, so the two panels can be compared.
    _percent = {k: 100 * m / m.sum() for k, m in score_maps.items()}
    _limit = max(np.abs(m).max() for m in _percent.values())
    for _ax, (_name, _map) in zip(_axes, _percent.items(), strict=True):
        for _side in (-1, 1):  # the same half on both sides: rings go all the way round
            _edges = _side * np.outer(_radius, np.arange(9) / 8)
            _shown = _ax.pcolormesh(
                _edges,
                np.repeat(_heights[:, None] * _length, 9, axis=1),
                _map,
                cmap="RdBu_r",
                vmin=-_limit,
                vmax=_limit,
            )
            _ax.plot(_side * _radius, _heights * _length, color="black", lw=1)
        _ax.set_aspect("equal")
        _ax.set_title(f"{_name} (n = {score_map_counts[_name]})", fontsize=10)
        _ax.set_xticks([])
        _ax.set_yticks(
            np.array([0, 0.2, 0.4, 0.6, 0.8, 1]) * _length,
            ["calyx", "20 %", "40 %", "60 %", "80 %", "stalk"],
        )
    map_figure.colorbar(_shown, ax=_axes, shrink=0.8, label="% of the score difference")
    map_figure.savefig(figure_dir / "24_8_npls.png", dpi=120, bbox_inches="tight")
    map_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Does it predict better?** On the grid perhaps a little, on the height-radius inputs no. The
    best row stays ordinary PLS on height-radius mean + SD. AUC, with the paired difference:

    | Input | EPO | LVs | N-PLS | PLS | N-PLS minus PLS |
    |---|---|---|---|---|---|
    | Latent grid | no | 4 | 0.901 | 0.887 | +0.014 (+0.002 to +0.033) |
    | Latent grid | yes | 2 | 0.898 | 0.889 | +0.010 (−0.003 to +0.025) |
    | Height × ring | no | 4 | 0.930 | 0.927 | +0.003 (−0.004 to +0.011) |
    | Height × ring | yes | 3 | 0.920 | 0.924 | −0.005 (−0.014 to +0.005) |
    | (mean, SD) × height × ring | no | 4 | 0.955 | 0.957 | −0.002 (−0.017 to +0.009) |
    | (mean, SD) × height × ring | yes | 4 | 0.951 | 0.958 | −0.007 (−0.027 to +0.008) |

    **Caveats.** The map is the model fitted on all 315 fruit, so it describes the model; it is
    not a test. Leaving out any one box gives a similar map (cosine at least 0.96). In the grid model
    without EPO (4 LVs), LV 3 has about 90 % of its weight outside every fruit (background). Numbers from notebook 25.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. ResNet-18: ready to run

    - Your `ResNet3D` from `train_clf_3d.py` (commit 183112f), width 16, your default settings,
      float32, no augmentation, no pseudo-labels.
    - The same 315 fruit as the other rows. Whole boxes held out: 4 folds of 3 boxes, and 2 of
      the 9 training boxes for early stopping. About 185 training fruit per fold.
    - Run 1: consumable against non-consumable. Run 2: the grade 0 to 3 (ordered output).
    - Difference with your split: no test fruit from an orchard seen in training, so expect a
      lower score than on your split.
    - A check script tests paths, GPU memory and time per step before the real run.
    """)
    return


@app.cell(hide_code=True)
def _(compare_with_latent, results_dir):
    # Smoke runs end in "_smoke" and a run in progress has no predictions yet: neither counts.
    _run = latest_run_dir(results_dir, "resnet18_binary23")
    _file = _run / "oof_predictions.parquet" if _run else None
    if _file is None or not _file.exists():
        _text = "**Result of run 1:** none yet, the full run has not finished."
    else:
        _oof = pl.read_parquet(_file)
        # The current open fruit list (305 since 14 December 2026), as in the saved PLS-DA runs.
        _expected = pl.read_parquet(
            results_dir / PLSDA_BINARY23_RUN_DIRS["hugo_vae"] / "predictions.parquet"
        ).height
        if _oof.height != _expected:
            _text = f"**Result of run 1:** `{_run.name}` holds {_oof.height} of {_expected} fruit, not shown."
        else:
            _d = compare_with_latent(_oof.select("fruit_id", score="probability"))
            _text = (
                f"**Result of run 1** (`{_run.name}`): AUC {_d['auc_b']:.3f}. Best latent row "
                f"minus ResNet-18: {_d['difference']:+.3f} ({_d['lower_95']:+.3f} to "
                f"{_d['upper_95']:+.3f}). One partition, against 20 for PLS-DA."
            )
    print(_text)
    mo.md(_text)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Questions

    1. **Workstation.** Can I log in today? Which GPU and how much memory, NVIDIA driver version,
       operating system? May I install `uv` and use tmux? Who else uses the GPU?
    2. **Your own ResNet runs** on 128³ at batch 16: how much GPU memory, how long per epoch?
    3. **Voxel size.** Are the 2526 originals 0.6267 mm, as in the preprint? The file headers
       say 1 mm.
    4. **Preprint.** MAE 0.0022 (section 3.1.1, test set) and 0.0025 (Table D.1, validation set)
       come with the same SSIM and PSNR. Which numbers belong to which set?

    ## 8. Next

    | # | Step | Needs |
    |---|---|---|
    | 1 | ResNet-18, runs 1 and 2 | workstation |
    | 2 | N-way PLS: core-crop and rotation checks on the grid | |
    | 3 | Counterfactuals again, without the stretch direction | |
    | 4 | Sealed test F, J, M: once, all rows together | 1 and 2 |
    | 5 | Write the thesis | |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---
    # Detail
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. The stalk and the size of the fruit both set the stretch

    Left: stretch factor against real body volume, each fruit coloured by its stalk length. At
    equal volume, a long stalk (yellow) means a small s (more shrinking). Right: the "size"
    used in check C until now (body voxels in the 128³ grid) against real volume: it hardly
    follows real volume, because it is mostly the stretch.
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, fruit):
    _corr = lambda a, b: float(np.corrcoef(fruit[a], fruit[b])[0, 1])  # noqa: E731
    stalk_figure, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    _shown = _axes[0].scatter(
        fruit["body_volume_cm3"],
        fruit["stretch_factor"],
        c=fruit["stalk_length_mm"],
        cmap="viridis",
        s=14,
    )
    stalk_figure.colorbar(_shown, ax=_axes[0], label="stalk length (mm)")
    _axes[0].set_xlabel("real body volume (cm³)")
    _axes[0].set_ylabel("stretch factor s = 128 / original length")
    _axes[0].set_title(
        f"r(s, volume) = {_corr('stretch_factor', 'body_volume_cm3'):+.2f}, "
        f"r(s, stalk) = {_corr('stretch_factor', 'stalk_length_mm'):+.2f}"
    )
    _shown = _axes[1].scatter(
        fruit["body_volume_cm3"],
        fruit["body_voxels"],
        c=fruit["stretch_factor"],
        cmap="magma",
        s=14,
    )
    stalk_figure.colorbar(_shown, ax=_axes[1], label="stretch factor s")
    _axes[1].set_xlabel("real body volume (cm³)")
    _axes[1].set_ylabel("body voxels in the 128³ grid")
    _axes[1].set_title(
        f"r(128³ voxels, volume) = {_corr('body_voxels', 'body_volume_cm3'):+.2f}, "
        f"r(128³ voxels, s) = {_corr('body_voxels', 'stretch_factor'):+.2f}"
    )
    stalk_figure.suptitle(f"{fruit.height} open 2526 fruit (Pearson r)")
    stalk_figure.tight_layout()
    stalk_figure.savefig(figure_dir / "24_2_stalk_and_stretch.png", dpi=120)
    stalk_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Which model scores follow the stretch, which follow real size

    On the healthy fruit, the score (minus its box median) against the stretch factor with real
    volume held equal, and against real volume with the stretch held equal (partial Spearman
    correlations, 95 % box bootstrap). Stretch and volume correlate (−0.52), so a plain
    correlation with one would also pick up the other. The stretch link is clear only for the
    two latent height-radius rows (latent grid: interval includes 0).
    """)
    return


@app.cell(hide_code=True)
def _(cfg, figure_dir):
    _check = pl.read_parquet(
        cfg.path("results_dir") / STRETCH_CHECK_RUN_DIR / "stretch_check.parquet"
    )
    _labels = {
        "hugo_vae": "latent grid",
        "hugo_vae_hr": "latent height-radius",
        "hugo_vae_hr_sd": "latent height-radius mean + SD",
        "ct_32": "CT 32³ grid",
        "ct_32_hr": "CT 32³ height-radius",
        "ct_32_hr_sd": "CT 32³ height-radius mean + SD",
        "tissue_features": "tissue features",
        "med3d": "Med3D",
    }
    _check = _check.filter(pl.col("row").is_in(list(_labels))).with_columns(
        label=pl.col("row").replace_strict(_labels)
    )
    partial_figure, _ax = plt.subplots(figsize=(8, 4.5))
    _y = np.arange(_check.height)
    for _key, _offset, _name in (
        ("partial_stretch_given_volume", -0.15, "stretch, volume held equal"),
        ("partial_volume_given_stretch", 0.15, "real volume, stretch held equal"),
    ):
        _ax.errorbar(
            _check[_key],
            _y + _offset,
            xerr=[
                _check[_key] - _check[f"{_key}_low"],
                _check[f"{_key}_high"] - _check[_key],
            ],
            fmt="o",
            capsize=3,
            label=_name,
        )
    _ax.set_yticks(_y, _check["label"])
    _ax.axvline(0, color="grey", lw=0.8)
    _ax.set_xlabel("partial Spearman with the score, 145 healthy fruit")
    _ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    partial_figure.tight_layout()
    partial_figure.savefig(
        figure_dir / "24_4_partial_per_row.png", dpi=120, bbox_inches="tight"
    )
    partial_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. What EPO on the stretch factor removes

    External parameter orthogonalisation (EPO), as done for the latent rows
    (`pearlatent.epo.fit_stretch_direction`), here once on all 145 healthy fruit so the
    direction can be drawn (in the cross-validation it is refitted in every fold on the
    healthy training fruit):

    1. Each of the 320 features (20 heights × 8 rings, mean and SD) is regressed on the
       stretch factor and real volume together. The 320 stretch coefficients form the
       direction p: how the latent changes per unit of stretch, at equal real size.
    2. Each fruit gets one score on it, t = x · p.
    3. t is set equal for every fruit (x* = x − t p). One of 320 dimensions is removed.

    Maps: p, and the defect direction (mean of the non-consumable fruit minus mean of the
    healthy fruit), each split into its mean and SD features. Rows: height, calyx end at the
    bottom; columns: ring, axis on the left, skin on the right.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, fruit):
    # Feature layout (methods section 11): mean of height h, ring r at 8 h + r; SD at 160 + 8 h + r.
    features = load_features(cfg, "hugo_vae_hr_sd", fruit["fruit_id"].to_list()).astype(
        float
    )
    _healthy = (fruit["defective"] == 0).to_numpy()
    stretch_direction = fit_stretch_direction(
        features,
        _healthy,
        fruit["stretch_factor"].to_numpy(),
        fruit["body_volume_cm3"].to_numpy(),
    )[:, 0]
    _y = fruit["binary_23"].to_numpy() == 1
    _defect = features[_y].mean(axis=0) - features[_healthy].mean(axis=0)
    defect_direction = _defect / np.linalg.norm(_defect)
    _centred = features[_healthy] - features[_healthy].mean(axis=0)
    epo_numbers = {
        "share_removed": float(
            ((_centred @ stretch_direction) ** 2).sum() / (_centred**2).sum()
        ),
        "cosine_defect": float(abs(stretch_direction @ defect_direction)),
        "share_on_means": float((stretch_direction[:160] ** 2).sum()),
    }
    print(
        f"share of healthy variation along p: {epo_numbers['share_removed']:.1%}; "
        f"share of p on the mean features: {epo_numbers['share_on_means']:.0%}; "
        f"cosine p with the defect direction: {epo_numbers['cosine_defect']:.2f}"
    )
    return defect_direction, epo_numbers, stretch_direction


@app.cell(hide_code=True)
def _(defect_direction, epo_numbers, figure_dir, stretch_direction):
    direction_figure, _axes = plt.subplots(1, 4, figsize=(12, 5))
    _panels = [
        (stretch_direction[:160], "stretch direction p: means"),
        (stretch_direction[160:], "stretch direction p: SDs"),
        (defect_direction[:160], "defect direction: means"),
        (defect_direction[160:], "defect direction: SDs"),
    ]
    _limit = max(np.abs(stretch_direction).max(), np.abs(defect_direction).max())
    for _ax, (_values, _title) in zip(_axes, _panels, strict=True):
        _shown = _ax.imshow(
            _values.reshape(20, 8),
            origin="lower",
            cmap="RdBu_r",
            vmin=-_limit,
            vmax=_limit,
            aspect="auto",
        )
        _ax.set_title(_title, fontsize=9)
        _ax.set_xlabel("ring (0 = axis)")
    _axes[0].set_ylabel("height bin (0 = calyx end)")
    direction_figure.colorbar(_shown, ax=_axes, shrink=0.8, label="weight")
    direction_figure.suptitle(
        f"p holds {epo_numbers['share_removed']:.0%} of the healthy variation, "
        f"{epo_numbers['share_on_means']:.0%} of it on the means; "
        f"cosine with the defect direction {epo_numbers['cosine_defect']:.2f}"
    )
    direction_figure.savefig(
        figure_dir / "24_5_directions.png", dpi=120, bbox_inches="tight"
    )
    direction_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Number of latent variables for the final latent rows (Ruben)

    The mean RMSECV curve (20 repeats of the 4-fold box cross-validation) of each latent row,
    without and with EPO. The runs with EPO kept the LVs chosen without EPO (grid 4,
    height-radius 3, height-radius mean + SD 3). Ruben, 27 November 2026, from these curves,
    before the test boxes are opened: with EPO grid 3, height-radius 2, height-radius mean + SD
    2 (`epo_stretch_run.FINAL_N_LV`).
    """)
    return


@app.cell(hide_code=True)
def _(cfg, figure_dir):
    _results = cfg.path("results_dir")
    _labels = {
        "hugo_vae": "latent grid",
        "hugo_vae_hr": "latent height-radius",
        "hugo_vae_hr_sd": "latent height-radius mean + SD",
    }
    curve_figure, _axes = plt.subplots(1, 3, figsize=(13, 3.8))
    _rows = []
    for _ax, (_row, _label) in zip(_axes, _labels.items(), strict=True):
        _base = (
            pl.read_parquet(_results / PLSDA_BINARY23_RUN_DIRS[_row] / "curves.parquet")
            .filter(pl.col("curve") == "RMSECV, mean PRESS")
            .sort("n_lv")
        )
        _epo = pl.read_parquet(
            _results / EPO_STRETCH_RUN_DIRS[_row] / "curves.parquet"
        ).sort("n_lv")
        _ax.plot(_base["n_lv"], _base["error"], "o-", label="without EPO")
        _ax.plot(_epo["n_lv"], _epo["rmsecv"], "s-", label="with EPO")
        _ax.set_title(_label, fontsize=10)
        _ax.set_xlabel("latent variables")
        _ax.set_xticks(range(1, 16, 2))
        for _h in range(1, 7):
            _rows.append(
                {
                    "row": _label,
                    "LVs": _h,
                    "without EPO": round(_base["error"][_h - 1], 3),
                    "with EPO": round(_epo["rmsecv"][_h - 1], 3),
                }
            )
    _axes[0].set_ylabel("RMSECV (mean PRESS)")
    _axes[0].legend()
    curve_figure.tight_layout()
    curve_figure.savefig(figure_dir / "24_7_rmsecv_curves.png", dpi=120)
    curve_table = pl.DataFrame(_rows)
    mo.vstack([curve_figure, curve_table])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Before and after EPO, all three latent rows

    As section 3, for every latent row. "Volume equal": compared between fruit of the same real
    size. The latent grid had no clear stretch link to begin with. The remaining link with real
    size is either the model using size, or browning in large grade 0 fruit that the cuts missed.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, figure_dir):
    _results = cfg.path("results_dir")
    _rows = {
        "hugo_vae": "latent grid",
        "hugo_vae_hr": "latent height-radius",
        "hugo_vae_hr_sd": "latent height-radius mean + SD",
    }
    _links = {
        "stretch_given_volume": "stretch,\nvolume equal",
        "stalk_given_volume": "stalk length,\nvolume equal",
        "volume_given_stretch": "real volume,\nstretch equal",
    }
    before_after_figure, _axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for _ax, (_row, _label) in zip(_axes, _rows.items(), strict=True):
        _scores = json.loads(
            (_results / EPO_STRETCH_RUN_DIRS[_row] / "scores.json").read_text()
        )
        _base_auc = json.loads(
            (_results / PLSDA_BINARY23_RUN_DIRS[_row] / "scores.json").read_text()
        )["auc"]
        _y = np.arange(len(_links))
        for _key, _offset, _name in (
            ("without", 0.15, "without EPO"),
            ("with", -0.15, "with EPO"),
        ):
            _l = _scores["healthy_links"][_key]
            _v = np.array([_l[k] for k in _links])
            _lo = np.array([_l[f"{k}_low"] for k in _links])
            _hi = np.array([_l[f"{k}_high"] for k in _links])
            _ax.errorbar(
                _v,
                _y + _offset,
                xerr=[_v - _lo, _hi - _v],
                fmt="o",
                capsize=3,
                label=_name,
            )
        _ax.axvline(0, color="grey", lw=0.8)
        _ax.set_yticks(_y, list(_links.values()), fontsize=8)
        _p = _scores["paired_minus_without_epo"]
        _ax.set_title(
            f"{_label} ({_scores['n_lv']} LVs with EPO)\nAUC {_base_auc:.3f} → {_scores['auc']:.3f},"
            f" paired {_p['difference']:+.3f} ({_p['lower_95']:+.3f} to {_p['upper_95']:+.3f})",
            fontsize=9,
        )
        _ax.set_xlabel("partial Spearman, 145 healthy fruit")
    _handles, _names = _axes[0].get_legend_handles_labels()
    before_after_figure.legend(_handles, _names, loc="lower center", ncol=2, fontsize=8)
    before_after_figure.tight_layout(rect=(0, 0.07, 1, 1))
    before_after_figure.savefig(figure_dir / "24_6_before_after_epo.png", dpi=120)
    before_after_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Side finding, only if time is left: early browning before and after the VAE

    Exploratory (7 December), not main work. Three browning grade 1 pears without cavity, drawn at
    random (seed 369). The decoded pear keeps the seed cavity; small dark spots are blurred or gone.

    - H21: close to healthy in the CT. H29: small holes beside the seed cavity. N03: clusters of
      dark spots.
    - Three examples: how much grade 1 browning the VAE removes is not measured.
    - Correction to 24 November ("grade 1 is in the CT, mostly lost in the latent"): that measure,
      the spread inside the fruit, comes mostly from air around the seeds, and it survives decoding.

    Table: share of the pears without cavity that the final latent model calls non-consumable
    (held-out boxes, Youden cut-off). Detection starts at grade 2. The model is trained to call
    grade 1 consumable, so a low share there is partly by design.

    **Two questions for later work.**

    - **Same pear over time** (your paper, section 4.3). Are you working on this yourself? Is there
      a part where I could help, or should I stay away from it?
    - **Your generated and interpolated pears.** Would you be fine with me scoring some with my
      model, and comparing the interpolation with real mildly browned 2526 pears? Or are you
      doing this yourself?
    """)
    return


@app.cell(hide_code=True)
def _(cfg, figure_dir, results_dir):
    # Saved full decodes of the three fruit (`pearlatent.decode_examples`, 7 December 2026).
    _examples = np.load(
        cfg.path("derived_dir")
        / "step0_examples"
        / "20261207T102849Z_examples"
        / "volumes.npz"
    )
    _ct = _examples["ct"].astype(float)
    _decoded = _examples["reconstruction"].astype(float)
    # Two long sections per fruit, this many voxels from the middle of the fruit.
    _offsets = (-12, -4)
    early_browning_figure, _axes = plt.subplots(3, 4, figsize=(10, 8))
    for _n, _id in enumerate(_examples["fruit_id"]):
        _middle = int(np.nonzero(_ct[_n] > 0.1)[1].mean())
        for _k, _offset in enumerate(_offsets):
            for _j, (_volume, _name) in enumerate(((_ct, "CT"), (_decoded, "decoded"))):
                _ax = _axes[_n, 2 * _k + _j]
                # Grey scale 0.5 to 1.0, so small density differences in the tissue are visible.
                _ax.imshow(
                    _volume[_n][:, _middle + _offset].T,
                    origin="lower",
                    cmap="gray",
                    vmin=0.5,
                    vmax=1,
                )
                _ax.set_title(f"{_id[5:]}, {_name}, section {_k + 1}", fontsize=9)
                _ax.axis("off")
    early_browning_figure.tight_layout()
    early_browning_figure.savefig(figure_dir / "24_F_early_browning.png", dpi=120)

    _predictions = pl.read_parquet(
        results_dir / EPO_STRETCH_RUN_DIRS["hugo_vae_hr_sd"] / "predictions.parquet"
    )
    _cavity_free = _predictions.filter(pl.col("cavity") == 0)
    print(f"{_predictions.height} fruit in, {_cavity_free.height} without cavity")
    flagged_table = (
        _cavity_free.group_by("browning")
        .agg(
            pl.len().alias("pears"),
            (100 * pl.col("called_positive_youden").mean())
            .round(0)
            .cast(pl.Int64)
            .alias("called non-consumable (%)"),
        )
        .sort("browning")
        .rename({"browning": "browning grade"})
    )
    mo.vstack([early_browning_figure, flagged_table])
    return


if __name__ == "__main__":
    app.run()
