import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="27 Wedge counterfactuals")

with app.setup(hide_code=True):
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from pearlatent.config import load_config
    from pearlatent.runs import ENCODING_RUN_DIR
    from pearlatent.wedge_edit import wedge
    from pearlatent.wedge_edit_run import against_decoded, summarise, volume_file

    JUDGE_NAMES = {
        "med3d": "Med3D",
        "resnet": "ResNet-18",
        "ring_latent": "our latent model (made the edit)",
    }
    # What the control is, per group; the edit it is compared with has the same number of cells.
    CONTROLS = {
        "healthy": ("wedge_360", "360° browned", "same change,\nwrong rings"),
        "bad": ("wedge_90", "worst 90°\nhealed", "best 90°\nhealed"),
    }
    TITLES = {"healthy": "Healthy pears, browned", "bad": "Bad pears, healed"}
    BLUE, ORANGE, PURPLE, GREY, INK = (
        "#2a78d6",
        "#d9822b",
        "#7b5ea7",
        "#b5b4ae",
        "#52514e",
    )
    # The two versions of the edit (Ruben, 16 December 2026: both on every pear).
    VERSIONS = {
        "wedge_": ("pattern: means shifted and rings stretched", BLUE),
        "shift_": ("pattern: means shifted only", ORANGE),
        # Along the weights w, the normal of the boundary (Atad et al. 2024); methods section 13.
        "normal_": ("weights w (normal of the boundary)", PURPLE),
    }


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 27 Counterfactual pears with one changed side

    **Question.** If one side of a healthy pear is browned in the latent, or a bad pear is healed, do
    models that had no part in the edit agree after decoding?

    **Inputs.** One scored run of `pearlatent.wedge_edit_run` in `derived/wedge_edits/` (the newest, or
    `-- --run <folder>` as a script). Method: `docs/methods_counterfactuals.md`.

    **Outputs.** `derived/figures/27_<run>_*.png`.

    **Status.** Draft (14 December 2026). No run has been decoded yet.
    """)
    return


@app.cell(hide_code=True)
def _():
    cfg = load_config()
    _asked = mo.cli_args().get("run")
    if _asked:
        _runs = [Path(str(_asked))]
    else:
        _base = cfg.path("derived_dir") / "wedge_edits"
        _runs = sorted(p.parent for p in _base.glob("*/scores.parquet"))[::-1]
    mo.stop(
        not _runs,
        mo.md("**No scored run yet.** Steps: `docs/counterfactual_run_steps.md`."),
    )
    run_choice = mo.ui.dropdown(
        {p.name: p for p in _runs}, value=_runs[0].name, label="Run"
    )
    run_choice
    return cfg, run_choice


@app.cell(hide_code=True)
def _(cfg, run_choice):
    run = run_choice.value
    plan = pl.read_parquet(run / "plan.parquet")
    scores = pl.read_parquet(run / "scores.parquet")
    edits = against_decoded(scores)
    judges = [j for j in JUDGE_NAMES if j in scores["judge"].unique()]
    figure_dir = cfg.path("derived_dir") / "figures"
    figure_dir.mkdir(exist_ok=True)
    _pears = plan.select("fruit_id", "group").unique()
    _made = sum(volume_file(run, k).exists() for k in plan["row"])
    mo.md(
        f"{_pears.height} pears ({(_pears['group'] == 'healthy').sum()} healthy,"
        f" {(_pears['group'] == 'bad').sum()} bad); {_made} of {plan.height} volumes decoded."
    )
    return edits, figure_dir, judges, plan, run, scores


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Does decoding alone change the score?

    The same pears, real CT against decoded without an edit. Every edit below is compared with the
    decoded pear, so this difference drops out. `right side` = pears on the correct side of the cut-off.
    """)
    return


@app.cell(hide_code=True)
def _(scores):
    _wide = scores.filter(pl.col("step").is_in(["real_ct", "decoded"])).pivot(
        on="step", index=["fruit_id", "group", "judge", "cutoff"], values="score"
    )
    _healthy = pl.col("group") == "healthy"
    _right = {
        s: pl.when(_healthy)
        .then(pl.col(s) < pl.col("cutoff"))
        .otherwise(pl.col(s) >= pl.col("cutoff"))
        .sum()
        for s in ("real_ct", "decoded")
    }
    decoding_table = (
        _wide.group_by("group", "judge")
        .agg(
            pl.len().alias("pears"),
            pl.col("cutoff").first().round(2),
            pl.col("real_ct").mean().round(2).alias("mean score, real CT"),
            pl.col("decoded").mean().round(2).alias("mean score, decoded"),
            _right["real_ct"].alias("right side, real CT"),
            _right["decoded"].alias("right side, decoded"),
        )
        .sort("group", "judge")
    )
    mo.ui.table(decoding_table, selection=None)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. The pears

    One slice across the pear, so the wedge shows as a slice of cake (its edges are the dashed lines).
    Second row: the edit minus the decoded pear; red = darker (lower CT value), blue = lighter.
    """)
    return


@app.cell(hide_code=True)
def _(plan):
    pear_choice = mo.ui.dropdown(
        plan["fruit_id"].unique(maintain_order=True).to_list(),
        value=plan["fruit_id"][0],
        label="Pear",
    )
    height_choice = mo.ui.slider(
        0, 127, value=40, label="Slice (0 = calyx end)", show_value=True
    )
    mo.hstack([pear_choice, height_choice], justify="start")
    return height_choice, pear_choice


@app.cell(hide_code=True)
def _(cfg, figure_dir, height_choice, pear_choice, plan, run):
    def draw_pear(fruit_id, z):
        """Slice `z` of every decoded step of one pear, and its difference with the first."""
        rows = [
            r
            for r in plan.filter(pl.col("fruit_id") == fruit_id).iter_rows(named=True)
            if volume_file(run, r["row"]).exists()
        ]
        slices = {}
        for r in rows:
            with np.load(volume_file(run, r["row"])) as saved:
                slices[r["step"]] = saved["volume"][:, :, z].astype(float)
        plain = slices["decoded"]
        masks = np.load(
            cfg.path("derived_dir") / ENCODING_RUN_DIR / "masks.npy", mmap_mode="r"
        )
        body = np.array(masks[rows[0]["position"]], dtype=bool)
        limit = max(*(np.abs(s - plain).max() for s in slices.values()), 1e-3)
        names = {
            "decoded": "only decoded",
            "wedge_90": "90°",
            "wedge_180": "180°",
            "wedge_270": "270°",
            "wedge_360": "360°",
            "control": "control",
            "shift_90": "90°, only shifted",
            "shift_180": "180°, only shifted",
            "shift_270": "270°, only shifted",
            "shift_360": "360°, only shifted",
            "normal_90": "90°, along w",
            "normal_180": "180°, along w",
            "normal_270": "270°, along w",
            "normal_360": "360°, along w",
            # Only in the pilot of 14 December 2026; dropped afterwards (looks like a cavity).
            "strong_90": "90°, full score",
        }
        fig, axes = plt.subplots(
            2,
            len(rows),
            figsize=(2.3 * len(rows), 4.9),
            squeeze=False,
            layout="constrained",
        )
        shown = None
        for column, r in enumerate(rows):
            image = slices[r["step"]]
            top, bottom = axes[:, column]
            top.imshow(image.T, cmap="gray", vmin=0, vmax=1, origin="lower")
            top.set_title(
                f"{names[r['step']]}\nlatent score {r['score_latent']:.2f}", fontsize=9
            )
            if r["step"] == "decoded":
                bottom.axis("off")
            else:
                shown = bottom.imshow(
                    (image - plain).T,
                    cmap="RdBu",
                    vmin=-limit,
                    vmax=limit,
                    origin="lower",
                )
                if 0 < r["width"] < 360:
                    # Edge of the changed cells, enlarged from 32 to 128.
                    cells = wedge(body, r["centre"], r["width"])[:, :, z // 4]
                    outline = cells.repeat(4, 0).repeat(4, 1).astype(float)
                    for ax in (top, bottom):
                        ax.contour(
                            outline.T,
                            levels=[0.5],
                            colors=INK,
                            linewidths=1,
                            linestyles="--",
                        )
            for ax in (top, bottom):
                ax.set_xticks([])
                ax.set_yticks([])
        if shown is not None:
            fig.colorbar(shown, ax=axes[1, :], shrink=0.8, label="edit minus decoded")
        fig.suptitle(f"{fruit_id}, {TITLES[rows[0]['group']].lower()}", fontsize=11)
        return fig

    pear_figure = draw_pear(pear_choice.value, height_choice.value)
    pear_figure.savefig(figure_dir / f"27_{run.name}_{pear_choice.value}.png", dpi=150)
    pear_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Score against the size of the changed side

    Grey: one pear, means shifted and rings stretched. Blue: the mean of that version, orange: the
    mean of the version with the means shifted only, purple: moved along the weights w instead of the
    pattern (methods section 13), each with a 95 % interval over boxes. Dashed: the
    cut-off of that model.
    The scales of the models differ, so compare the shape and not the height.
    """)
    return


@app.cell(hide_code=True)
def _(edits, figure_dir, judges, run, scores):
    _wedges = edits.filter(pl.col("step").str.starts_with("wedge_"))
    _summary = summarise(scores)
    size_figure, _axes = plt.subplots(
        2,
        len(judges),
        figsize=(3.3 * len(judges), 6.2),
        squeeze=False,
        sharex=True,
        sharey="col",
        layout="constrained",
    )
    for _row, _group in enumerate(TITLES):
        for _column, _judge in enumerate(judges):
            _ax = _axes[_row, _column]
            _part = _wedges.filter(
                (pl.col("group") == _group) & (pl.col("judge") == _judge)
            ).sort("width")
            for _, _pear in _part.group_by("fruit_id"):
                _ax.plot(
                    [0, *_pear["width"]],
                    [_pear["start"][0], *_pear["score"]],
                    color=GREY,
                    lw=0.8,
                )
            if _part.height:
                _start = _part.unique("fruit_id")["start"].mean()
                for _prefix, (_label, _colour) in VERSIONS.items():
                    _mean = _summary.filter(
                        (pl.col("group") == _group)
                        & (pl.col("judge") == _judge)
                        & pl.col("step").str.starts_with(_prefix)
                    ).sort("width")
                    if not _mean.height:
                        continue
                    _y = [_start, *(_start + _mean["mean_change"])]
                    _ax.plot(
                        [0, *_mean["width"]],
                        _y,
                        color=_colour,
                        lw=2,
                        marker="o",
                        ms=5,
                        label=_label,
                    )
                    for _r in _mean.iter_rows(named=True):
                        if _r["change_low"] is not None:
                            _ax.plot(
                                [_r["width"]] * 2,
                                [_start + _r["change_low"], _start + _r["change_high"]],
                                color=_colour,
                                lw=2,
                            )
                _ax.axhline(_part["cutoff"][0], color=INK, lw=0.8, ls="--")
            _ax.set_xticks([0, 90, 180, 270, 360])
            _ax.spines[["top", "right"]].set_visible(False)
            if _row == 0:
                _ax.set_title(JUDGE_NAMES[_judge], fontsize=10)
            if _column == 0:
                _ax.set_ylabel(f"{TITLES[_group]}\nscore (high = bad)")
            if _row == 1:
                _ax.set_xlabel("changed side (degrees)")
    _axes[0, 0].legend(fontsize=7, frameon=False)
    size_figure.savefig(figure_dir / f"27_{run.name}_size.png", dpi=150)
    size_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. The edit against its control

    One line per pear. Healthy pears: the whole pear browned, against an equally large change in the wrong rings.
    Bad pears: the worst quarter healed, against the best quarter healed. When the control changes the
    score as much as the edit, the model reacts to any change and not to browning.
    """)
    return


@app.cell(hide_code=True)
def _(edits, figure_dir, judges, run):
    control_figure, _axes = plt.subplots(
        2,
        len(judges),
        figsize=(3.3 * len(judges), 6.2),
        squeeze=False,
        sharey="row",
        layout="constrained",
    )
    for _row, (_group, (_step, _edit_name, _control_name)) in enumerate(
        CONTROLS.items()
    ):
        for _column, _judge in enumerate(judges):
            _ax = _axes[_row, _column]
            _part = edits.filter(
                (pl.col("group") == _group)
                & (pl.col("judge") == _judge)
                & pl.col("step").is_in([_step, "control"])
            )
            # Only pears with both volumes, so the two means are over the same pears.
            _pairs = _part.pivot(on="step", index="fruit_id", values="change")
            if {_step, "control"} <= set(_pairs.columns):
                _pairs = _pairs.drop_nulls()
                for _r in _pairs.iter_rows(named=True):
                    _ax.plot([0, 1], [_r[_step], _r["control"]], color=GREY, lw=0.8)
                _ax.plot(
                    [0, 1],
                    [_pairs[_step].mean(), _pairs["control"].mean()],
                    color=BLUE,
                    lw=2,
                    marker="o",
                    ms=6,
                )
            _ax.axhline(0, color=INK, lw=0.8)
            _ax.set_xlim(-0.3, 1.3)
            _ax.set_xticks([0, 1], [_edit_name, _control_name], fontsize=9)
            _ax.spines[["top", "right"]].set_visible(False)
            if _row == 0:
                _ax.set_title(JUDGE_NAMES[_judge], fontsize=10)
            if _column == 0:
                _ax.set_ylabel(f"{TITLES[_group]}\nchange of the score")
    control_figure.savefig(figure_dir / f"27_{run.name}_control.png", dpi=150)
    control_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Numbers

    `share_flipped`: of the pears whose decoded volume was on the right side of the cut-off
    (`n_started_right`), the share that crossed it. Intervals: 95 %, bootstrap over boxes; empty with fewer
    than 3 boxes.
    """)
    return


@app.cell(hide_code=True)
def _(scores):
    _numbers = summarise(scores)
    mo.ui.table(
        _numbers.with_columns(pl.selectors.float().round(3)),
        selection=None,
        page_size=30,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Does the CT change where the latent was changed?

    Mean CT change (decoder output, 0 to 1) inside the wedge and in the quarter on the opposite side.
    `max`: the brightest voxel. Every volume is scaled to 0 to 1 before it is judged; when the edit lowers the
    brightest voxel, that scaling undoes part of a change that is the same everywhere.
    """)
    return


@app.cell(hide_code=True)
def _(run):
    _file = run / "ct_change.parquet"
    mo.stop(not _file.exists(), mo.md("No edited volume decoded yet."))
    _change = (
        pl.read_parquet(_file)
        .group_by("group", "step", "width", maintain_order=True)
        .agg(
            pl.len().alias("pears"),
            pl.col(
                "signed_inside",
                "absolute_inside",
                "absolute_opposite",
                "max_decoded",
                "max_edited",
            )
            .mean()
            .round(4),
        )
    )
    mo.ui.table(_change, selection=None)
    return


if __name__ == "__main__":
    app.run()
