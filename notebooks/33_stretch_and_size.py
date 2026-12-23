import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="33 Stretch and size")

with app.setup(hide_code=True):
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    import polars as pl

    from pearlatent.config import load_config
    from pearlatent.epo import fit_stretch_direction
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.runs import (
        EPO_STRETCH_RUN_DIRS,
        PLSDA_BINARY23_RUN_DIRS,
        STRETCH_CHECK_RUN_DIR,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 33 Stretch and size

    **Question.** Do the scores follow the stretch to 128 voxels (an artefact of our preprocessing) or the
    real size of the fruit (biology), and what does removing the stretch direction (EPO) change?

    **Inputs.** The 305 open 2526 fruit. Hugo's 2526 volumes before and after the rescaling (two fruit);
    the real-size run; the stretch check of 23 December 2026 (`STRETCH_CHECK_RUN_DIR`); the saved PLS-DA runs
    without and with EPO. Only the EPO direction of section 5 is fitted here, to draw it.

    **Outputs.** Figures `derived/figures/33_*.png`.

    **Status.** **In use** for claims C09 and C12. Made on 23 December 2026 from the stretch and size sections of
    notebook 24 (315 fruit, in `notebooks/archive/`). Not yet read by Ruben. Methods: `docs/methods_plsda.md`
    sections 20 to 23.

    **How to read the intervals.** They come from redrawing the 12 boxes. An interval that contains 0 means no
    link was shown, not that there is none.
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
    ## 1. The rescaling

    Every fruit is scaled to 128 voxels in length, stalk included. Top: original, in mm. Bottom: the 128³ volume
    the encoder sees. The two fruit are those with the largest and the smallest stretch factor
    s = 128 / original length. A long stalk and a large fruit both mean more shrinking.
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
        figure_dir / "33_1_rescaling.png", dpi=120, bbox_inches="tight"
    )
    rescaling_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. What sets the stretch

    x = real body volume, y = stretch factor, a dot = one fruit, colour = stalk length. **Look for** the colour
    order: at equal volume, a long stalk (yellow) means a small s. Right: the number of body voxels in the 128³
    grid hardly follows real volume, because it is mostly the stretch.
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
    stalk_figure.savefig(figure_dir / "33_2_stalk_and_stretch.png", dpi=120)
    stalk_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Larger fruit are more often defective, but the models see more than size

    Left: real volume per grade. Right: AUC among fruit of similar size (thirds of real volume). If a score only
    measured size, it would fall to the blue "size alone" dots.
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
    size_figure.savefig(figure_dir / "33_3_size_and_defect.png", dpi=120)
    size_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Which scores follow the stretch, which follow real size

    On the healthy fruit: the score (minus its box median) against the stretch with real volume held equal, and
    against real volume with the stretch held equal (partial Spearman, 95 % box bootstrap). Rows without EPO.

    **New on 305 fruit: Med3D follows the stretch** (−0.42, −0.62 to −0.18; on 315 fruit −0.12, −0.30 to +0.12).
    The difference is the number of LVs, not the fruit: on these 305 fruit the link is −0.42 at the chosen
    4 LVs and −0.15 (−0.32 to +0.07) at the earlier 7 LVs, with nearly the same AUC (0.968 and 0.965; scratch
    check of 23 December 2026, no saved run). The reason given on 27 November for EPO on the latent rows only, that the
    other rows do not follow the stretch, no longer holds for Med3D.

    **Checked with EPO on Med3D** (23 December 2026, 4 LVs, `docs/results.md` R59): the link goes to −0.10 (−0.26 to
    +0.11) and the AUC from 0.968 to 0.960 (difference −0.008, −0.021 to +0.004). So Med3D does not need the stretch
    to score well.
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
    _ax.set_xlabel(
        f"partial Spearman with the score, {_check['n_healthy'][0]} healthy fruit"
    )
    _ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    partial_figure.tight_layout()
    partial_figure.savefig(
        figure_dir / "33_4_partial_per_row.png", dpi=120, bbox_inches="tight"
    )
    partial_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. What EPO on the stretch factor removes

    External parameter orthogonalisation (EPO), here fitted once on all healthy fruit so the direction can be
    drawn; in the cross-validation it is refitted in every fold on the healthy training fruit.

    1. Each of the 320 features (20 heights × 8 rings, mean and SD) is regressed on the stretch factor and real
       volume together. The 320 stretch coefficients form the direction p.
    2. Each fruit gets one score on it, t = x · p.
    3. t is set equal for every fruit (x* = x − t p). One of 320 dimensions is removed.

    Maps: p, and the defect direction (mean of the non-consumable minus mean of the healthy fruit). Rows: height,
    calyx end at the bottom; columns: ring, axis on the left, skin on the right.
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
        figure_dir / "33_5_directions.png", dpi=120, bbox_inches="tight"
    )
    direction_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Before and after EPO

    A dot = how strongly the score of the healthy fruit follows something; 0 = not at all. **Look for** the stretch
    dot moving to 0 while the AUC stays the same. The stalk link gets smaller but does not vanish: compare its
    interval with 0 in each panel. Real size stays on purpose. The remaining link with
    real size is either the model using size, or browning in large grade 0 fruit that the cuts missed; the labels
    cannot tell these apart.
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
        _ax.set_xlabel("partial Spearman, healthy fruit")
    _handles, _names = _axes[0].get_legend_handles_labels()
    before_after_figure.legend(_handles, _names, loc="lower center", ncol=2, fontsize=8)
    before_after_figure.tight_layout(rect=(0, 0.07, 1, 1))
    before_after_figure.savefig(figure_dir / "33_6_before_after_epo.png", dpi=120)
    before_after_figure
    return


if __name__ == "__main__":
    app.run()
