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
    from pearlatent.wedge_compare import (
        body_table,
        longitudinal_cut,
        paired_distance,
        paired_flips,
        plausibility,
    )
    from pearlatent.wedge_edit import wedge
    from pearlatent.wedge_edit_run import (
        FINAL,
        against_decoded,
        load_models,
        summarise,
        volume_file,
    )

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
    # The three directions of the edit; the prefix is the start of the step name in plan.parquet.
    VERSIONS = {
        "wedge_": ("pattern: means shifted and rings stretched", BLUE),
        "shift_": ("pattern: means shifted only", ORANGE),
        # Along the weights w, the normal of the boundary (Atad et al. 2024); methods section 13.
        "normal_": ("weights w (normal of the boundary)", PURPLE),
    }
    STEP_NAMES = {
        "decoded": "only decoded",
        "control": "control",
        # Only in the pilot of 14 December 2026; dropped afterwards (looks like a cavity).
        "strong_90": "90°, full score",
    }


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 27 Counterfactual pears with one changed side

    **Question.** If one side of a healthy pear is browned in the latent, or a bad pear is healed, do
    the CT judges agree after decoding? (Med3D and the ResNet-18: models on the CT that do not use the VAE
    latent, fitted on the real scans and grades of the other boxes; not independent of the data, methods
    section 10.) And does it matter in which direction the
    latent is moved: along the pattern (how bad pears differ from healthy ones) or along the weights w
    (straight across the model's boundary, as Atad et al. 2024)?

    **Inputs.** One scored run of `pearlatent.wedge_edit_run` in `derived/wedge_edits/` (the newest, or
    `-- --run <folder>` as a script). Method: `docs/methods_counterfactuals.md` (sections cited below).

    **Outputs.** `derived/figures/27_<run>_*.png`; in the run folder `compare_plausibility.parquet` and
    `compare_body.parquet` (section 7, made by a button).

    **Status.** **In use.** 16 December 2026: full set of 188 pears decoded and scored. Section 7 was read
    with Ruben on 18 December and is written up in the methods, section 18. The other sections are not a
    result until they have been read and written there too.

    **How to read it.** Sections 1 and 2 say what was made; 3 checks that decoding alone does not
    decide; 4 lets you look at any pear; 5 and 6 ask whether the judges follow the edit;
    7 is the comparison of the two directions fixed before decoding (methods section 13); 8 and 9 are
    the numbers behind it.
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
        f" {(_pears['group'] == 'bad').sum()} bad); {_made} of {plan.height} volumes decoded;"
        f" {scores.filter(pl.col('step') != 'real_ct')['fruit_id'].n_unique()} pears scored."
    )
    return edits, figure_dir, judges, plan, run, scores


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. What was made

    Every pear's real 32³ latent is changed and decoded to a CT volume (methods sections 3 to 6).
    The ring model (mean and SD of 20 heights × 8 radii, 2 LVs, fitted on all 12 open boxes) says how much
    each ring should move; the cells change only inside a wedge around the stem axis of 90°, 180°, 270° or
    the whole pear. Healthy pears are moved to the mean score of grade 3, bad pears (browning, no cavity) to
    the mean score of grade 0. Three directions, each to the same latent score:

    - **pattern, stretched** (`wedge_`): the ring means move along the pattern, and the cells inside a ring
      spread out or pull together to reach the new SD;
    - **pattern, shifted only** (`shift_`): only the ring means move; healthy pears only;
    - **weights w** (`normal_`): means and SDs move along w, the normal of the model's boundary.

    `control`: for healthy pears the same ring changes given to the wrong rings; for bad pears the best
    quarter healed instead of the worst. Below: the steps of one pear of each group.
    """)
    return


@app.cell(hide_code=True)
def _(plan):
    _first = {
        g: plan.filter(pl.col("group") == g)["fruit_id"][0]
        for g in plan["group"].unique(maintain_order=True)
    }
    steps_table = pl.concat(
        [
            plan.filter(pl.col("fruit_id") == f).select(
                "group", "fruit_id", "step", "width"
            )
            for f in _first.values()
        ]
    )
    mo.ui.table(steps_table, selection=None, page_size=30)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **How far apart are the two directions?** The angle between the pattern and w over the 320 ring
    features (0° = the same direction, 90° = unrelated). Final model: the one that made the edit. Folds 1 to 4:
    the ring models that judge (each without the boxes of its fold). Computed here from the saved models.
    """)
    return


@app.cell(hide_code=True)
def _(run):
    def _angle(a, b):
        cosine = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
        return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

    _models = load_models(run / "models.npz")
    # Runs before 16 December 2026 (the pilot) were edited by the fold models: no final model saved.
    _final = _models.get(FINAL, _models[min(_models)])
    if FINAL not in _models:
        print("this run has no final model; 'final' columns compare with fold 1")
    angle_table = pl.DataFrame(
        [
            {
                "model": "final (made the edit)" if k == FINAL else f"fold {k}",
                "w against pattern (°)": round(_angle(m.weights, m.pattern), 1),
                "pattern against final pattern (°)": round(
                    _angle(m.pattern, _final.pattern), 1
                ),
                "w against final w (°)": round(_angle(m.weights, _final.weights), 1),
                "target score, browned": round(m.score_bad, 3),
                "target score, healed": round(m.score_healthy, 3),
            }
            for k, m in sorted(_models.items())
        ]
    )
    mo.ui.table(angle_table, selection=None)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. The pears

    All healthy open pears (grade 0) and all bad pears with browning 2 or 3 and no cavity (methods
    section 7). Pears per box and group.
    """)
    return


@app.cell(hide_code=True)
def _(plan):
    _pears = plan.select("fruit_id", "box", "group").unique()
    pears_per_box = (
        _pears.group_by("box")
        .agg(
            healthy=(pl.col("group") == "healthy").sum(),
            bad=(pl.col("group") == "bad").sum(),
        )
        .sort("box")
    )
    mo.ui.table(pears_per_box, selection=None, page_size=15)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Does decoding alone change the score?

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
    return (decoding_table,)


@app.cell(hide_code=True)
def _(decoding_table):
    # Bad pears called bad on the real CT and after decoding alone, per judge: if decoding already
    # takes a judge below its cut-off, that judge cannot test an edit on decoded volumes.
    _bad = decoding_table.filter(pl.col("group") == "bad")
    _lines = [
        f"- **{JUDGE_NAMES[r['judge']]}:** {r['right side, real CT']} of {r['pears']} bad pears above the"
        f" cut-off on the real CT, {r['right side, decoded']} after decoding alone."
        for r in _bad.iter_rows(named=True)
    ]
    mo.md(
        "**What decoding does to the judges (seen 17 December 2026).**\n\n"
        + "\n".join(_lines)
        + "\n\nThe ResNet-18 gives probabilities (softmax) with a real cut-off (Youden on its out-of-fold"
        " real CT), but decoding alone pushes almost every pear towards 0: it relies on detail the VAE does"
        " not keep. So its flips below say little about the edit, and healing cannot be tested with it."
        " Med3D still recognises most bad pears after decoding; of the two CT judges, its verdict counts."
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Look at the pears

    Choose a pear, a direction and a cut. **Across**: one slice across the pear; the wedge shows as a slice
    of cake (dashed edge); the slider chooses the height (0 = calyx end). **Along**: a cut along the
    stem–calyx axis through the centre of the wedge, so a 90° or 180° edit is in the right half; the
    slider does not apply. Second row: the edit minus the decoded pear; red = darker, blue = lighter.
    """)
    return


@app.cell(hide_code=True)
def _(plan):
    pear_choice = mo.ui.dropdown(
        plan["fruit_id"].unique(maintain_order=True).to_list(),
        value=plan["fruit_id"][0],
        label="Pear",
    )
    version_choice = mo.ui.dropdown(
        {label: prefix for prefix, (label, _) in VERSIONS.items()},
        value=VERSIONS["wedge_"][0],
        label="Direction",
    )
    cut_choice = mo.ui.radio(["across", "along"], value="across", label="Cut")
    height_choice = mo.ui.slider(
        0, 127, value=40, label="Height (across only)", show_value=True
    )
    mo.hstack([pear_choice, version_choice, cut_choice, height_choice], justify="start")
    return cut_choice, height_choice, pear_choice, version_choice


@app.cell(hide_code=True)
def _(
    cfg,
    cut_choice,
    figure_dir,
    height_choice,
    pear_choice,
    plan,
    run,
    version_choice,
):
    def draw_pear(fruit_id, prefix, cut, z):
        """The unedited pear, the four widths of one direction and the control, in one cut."""
        _rows = [
            r
            for r in plan.filter(pl.col("fruit_id") == fruit_id).iter_rows(named=True)
            if (r["step"] in ("decoded", "control") or r["step"].startswith(prefix))
            and volume_file(run, r["row"]).exists()
        ]
        if len(_rows) < 2:
            return mo.md(
                f"{fruit_id} has no decoded `{prefix}` volumes (bad pears have no shift-only version)."
            )
        centre = _rows[0]["centre"]

        def view(volume):
            if cut == "along":
                return longitudinal_cut(volume, centre)
            return volume[:, :, z].T

        images = {}
        for r in _rows:
            with np.load(volume_file(run, r["row"])) as saved:
                images[r["step"]] = view(saved["volume"].astype(np.float32))
        plain = images["decoded"]
        masks = np.load(
            cfg.path("derived_dir") / ENCODING_RUN_DIR / "masks.npy", mmap_mode="r"
        )
        body = np.array(masks[_rows[0]["position"]], dtype=bool)
        limit = max(*(np.abs(i - plain).max() for i in images.values()), 1e-3)
        fig, axes = plt.subplots(
            2,
            len(_rows),
            figsize=(2.3 * len(_rows), 4.9),
            squeeze=False,
            layout="constrained",
        )
        shown = None
        for column, r in enumerate(_rows):
            top, bottom = axes[:, column]
            top.imshow(images[r["step"]], cmap="gray", vmin=0, vmax=1, origin="lower")
            name = STEP_NAMES.get(r["step"], f"{r['width']}°")
            top.set_title(f"{name}\nlatent score {r['score_latent']:.2f}", fontsize=9)
            if r["step"] == "decoded":
                bottom.axis("off")
            else:
                shown = bottom.imshow(
                    images[r["step"]] - plain,
                    cmap="RdBu",
                    vmin=-limit,
                    vmax=limit,
                    origin="lower",
                )
                if cut == "across" and 0 < r["width"] < 360:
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
        fig.suptitle(
            f"{fruit_id}, {TITLES[_rows[0]['group']].lower()}, {VERSIONS[prefix][0]}",
            fontsize=11,
        )
        fig.savefig(figure_dir / f"27_{run.name}_{fruit_id}_{prefix}{cut}.png", dpi=150)
        return fig

    draw_pear(
        pear_choice.value, version_choice.value, cut_choice.value, height_choice.value
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Score against the size of the changed side

    Every dot is one pear; the bar is the median. At every width the three directions stand side by side:
    blue = pattern, stretched; orange = pattern, means shifted only (healthy pears only); purple = along w.
    At 0: grey = the real CT of the same pears, black = decoded without an edit; the gap between
    them is what decoding alone does. Dashed: the cut-off of that judge; a healthy pear above it,
    or a bad pear below it, is called the other class. The scales of the judges differ, so compare the
    pattern and not the height. Med3D and the ResNet-18 (the CT judges) do not use the VAE latent but learned from the same scans and
    grades; our latent model made the edit and
    is the weakest evidence. Descriptive only; the comparison of the directions is section 7.
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, judges, run, scores):
    # Horizontal place of each series around its width, so the three do not overlap.
    _offsets = {"wedge_": -18, "shift_": 0, "normal_": 18}
    _jitter = np.random.default_rng(
        369
    )  # fixed, so the dots do not move when the cell reruns
    size_figure, _axes = plt.subplots(
        2,
        len(judges),
        figsize=(3.6 * len(judges), 6.6),
        squeeze=False,
        sharex=True,
        layout="constrained",
    )
    for _row, _group in enumerate(TITLES):
        for _column, _judge in enumerate(judges):
            _ax = _axes[_row, _column]
            _part = scores.filter(
                (pl.col("group") == _group) & (pl.col("judge") == _judge)
            )
            # The real CT (before the VAE) just left of the decoded pears, as the reference of both.
            _series = [
                ("real_ct", -18, GREY, "real CT"),
                ("decoded", 0, INK, "only decoded"),
            ]
            for _prefix, (_label, _colour) in VERSIONS.items():
                for _w in (90, 180, 270, 360):
                    _series.append(
                        (f"{_prefix}{_w}", _w + _offsets[_prefix], _colour, _label)
                    )
            _labelled = set()
            for _step, _x, _colour, _label in _series:
                _values = _part.filter(pl.col("step") == _step)["score"].to_numpy()
                if not _values.size:
                    continue
                _ax.scatter(
                    _x + _jitter.uniform(-6, 6, _values.size),
                    _values,
                    s=6,
                    color=_colour,
                    alpha=0.35,
                    linewidths=0,
                    label=None if _label in _labelled else _label,
                )
                _labelled.add(_label)
                _ax.plot(
                    [_x - 8, _x + 8], [np.median(_values)] * 2, color=_colour, lw=2.5
                )
            if _part.height:
                _ax.axhline(_part["cutoff"][0], color=INK, lw=0.8, ls="--")
            _ax.set_xticks([0, 90, 180, 270, 360])
            _ax.spines[["top", "right"]].set_visible(False)
            if _row == 0:
                _ax.set_title(JUDGE_NAMES[_judge], fontsize=10)
            if _column == 0:
                _ax.set_ylabel(f"{TITLES[_group]}\nscore (high = bad)")
            if _row == 1:
                _ax.set_xlabel("changed side (degrees)")
    # Legend under the panels, so it covers no dots.
    _handles, _labels = _axes[0, 0].get_legend_handles_labels()
    size_figure.legend(
        _handles,
        _labels,
        loc="outside lower center",
        ncol=5,
        fontsize=8,
        frameon=False,
        markerscale=3,
    )
    size_figure.savefig(figure_dir / f"27_{run.name}_size.png", dpi=150)
    size_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. The edit against its control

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
                    _ax.plot(
                        [0, 1],
                        [_r[_step], _r["control"]],
                        color=GREY,
                        lw=0.5,
                        alpha=0.5,
                    )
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
    ## 7. Pattern against w (methods section 13, fixed before decoding)

    Same pears, same target score, same wedge centres and widths; only the direction differs.
    What may be said was written down before: pattern better on 7a and 7b without a side effect in 7c means
    it goes beyond Atad et al.; no difference means the direction does not matter here; w better, or the
    pattern changes the size of the pear, is said so.

    ### 7a. Do the CT judges flip? (primary measure)

    Only pears the judge called right when unedited count; "flip" = the judge now calls them the other
    class. **Primary: healthy pears, 360°, Med3D and ResNet-18**, in the sentences below. The figure shows the
    share flipped at every width for each direction, with 95 % intervals over boxes (descriptive).

    Read the ResNet-18 rows with section 3: decoding alone already takes it to "healthy" for almost every
    pear, so a ResNet flip of a healthy pear is a strong edit, and no flip is not evidence against it.
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, judges, run, scores):
    _parts = [paired_flips(scores, w) for w in (90, 180, 270, 360)]
    _parts = [p for p in _parts if p.height]
    mo.stop(
        not _parts, mo.md("This run has no w version (the pilot): nothing to pair.")
    )
    flip_table = pl.concat(_parts, how="diagonal_relaxed").sort(
        ["group", "judge", "width"], descending=[True, False, True]
    )

    def _sentence(r):
        _interval = (
            f" (95 % interval {r['low']:+.0%} to {r['high']:+.0%})"
            if r["low"] is not None
            else ""
        )
        return (
            f"- **{JUDGE_NAMES[r['judge']]}, {TITLES[r['group']].lower()}, {r['width']}°:** of {r['n']} pears,"
            f" {r['both'] + r['only_wedge']} flip along the pattern ({r['share_wedge']:.0%}) and"
            f" {r['both'] + r['only_normal']} along w ({r['share_normal']:.0%}); {r['both']} flip both ways,"
            f" {r['only_wedge']} only along the pattern, {r['only_normal']} only along w."
            f" Difference {r['difference']:+.0%}{_interval}."
        )

    _at_360 = flip_table.filter(pl.col("width") == 360)
    _primary = _at_360.filter(
        (pl.col("group") == "healthy") & pl.col("judge").is_in(["med3d", "resnet"])
    )
    _other = _at_360.join(
        _primary.select("group", "judge"), on=["group", "judge"], how="anti"
    )
    _text = "**Primary**\n\n" + "\n".join(
        _sentence(r) for r in _primary.iter_rows(named=True)
    )
    _text += "\n\n**Secondary, 360°**\n\n" + "\n".join(
        _sentence(r) for r in _other.iter_rows(named=True)
    )

    # Share flipped per width and direction, from the per-step summary (same pears per judge).
    _summary = summarise(scores).filter(pl.col("step").str.contains("_"))
    flip_figure, _axes = plt.subplots(
        2,
        len(judges),
        figsize=(3.3 * len(judges), 5.6),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for _row, _group in enumerate(TITLES):
        for _column, _judge in enumerate(judges):
            _ax = _axes[_row, _column]
            for _prefix, (_label, _colour) in VERSIONS.items():
                _part = _summary.filter(
                    (pl.col("group") == _group)
                    & (pl.col("judge") == _judge)
                    & pl.col("step").str.starts_with(_prefix)
                ).sort("width")
                if not _part.height:
                    continue
                _ax.plot(
                    _part["width"],
                    _part["share_flipped"],
                    color=_colour,
                    marker="o",
                    lw=2,
                    label=_label,
                )
                for _r in _part.iter_rows(named=True):
                    if _r["flipped_low"] is not None:
                        _ax.plot(
                            [_r["width"]] * 2,
                            [_r["flipped_low"], _r["flipped_high"]],
                            color=_colour,
                            lw=1,
                        )
            _ax.set_ylim(-0.02, 1.02)
            _ax.set_xticks([90, 180, 270, 360])
            _ax.spines[["top", "right"]].set_visible(False)
            if _row == 0:
                _ax.set_title(JUDGE_NAMES[_judge], fontsize=10)
            if _column == 0:
                _ax.set_ylabel(f"{TITLES[_group]}\nshare flipped")
            if _row == 1:
                _ax.set_xlabel("changed side (degrees)")
    _handles, _labels = _axes[0, 0].get_legend_handles_labels()
    flip_figure.legend(
        _handles, _labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False
    )
    flip_figure.savefig(figure_dir / f"27_{run.name}_flips.png", dpi=150)
    mo.vstack(
        [
            mo.md(_text),
            flip_figure,
            mo.accordion(
                {
                    "Table behind this (all widths)": mo.ui.table(
                        flip_table.with_columns(pl.selectors.float().round(3)),
                        selection=None,
                        page_size=30,
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7b. Does the edited pear look like real pears of the target grade?

    For every pear a profile: the 2, 10, 25, 50, 75, 90 and 98 % points of the cell values in every ring
    (inner 6 radii; rings with at least 12 cells). Its distance to the mean profile of the real pears of the
    target grade (29 grade 3 pears without cavity for browned pears, 141 grade 0 pears for healed ones),
    as root mean square difference in latent units. Left: on the edited latent itself; right: on the decoded
    pear encoded again, which is what the decoded CT really is. One dot per pear, 360°: **below the diagonal,
    the pattern lands closer; above, w does**. Grey cross: the unedited pear on both axes, for scale.

    Takes a few minutes (it reads every decoded volume); the result is saved in the run folder.
    """)
    return


@app.cell(hide_code=True)
def _(run):
    near_button = mo.ui.run_button(label="Compute the distances (a few minutes)")
    _file = run / "compare_plausibility.parquet"
    near_button if not _file.exists() else mo.md(f"Read from `{_file.name}`.")
    return (near_button,)


@app.cell(hide_code=True)
def _(cfg, near_button, plan, run):
    _file = run / "compare_plausibility.parquet"
    if _file.exists():
        near = pl.read_parquet(_file)
    else:
        mo.stop(
            mo.running_in_notebook() and not near_button.value,
            mo.md("_Press the button to compute._"),
        )
        near = plausibility(cfg, run, plan)
        near.write_parquet(_file)
    distance_table = pl.concat(
        [paired_distance(near, c) for c in ("distance_latent", "distance_decoded")],
        how="diagonal_relaxed",
    )
    _where = {
        "distance_latent": "on the edited latent",
        "distance_decoded": "on the decoded pear, encoded again",
    }
    _lines = []
    for _r in distance_table.iter_rows(named=True):
        _line = f"- **{TITLES[_r['group']]}, {_where[_r['measure']]}** ({_r['n']} pears, 360°): mean distance unedited {_r['unedited']:.2f}"
        if _r.get("shift") is not None:
            _line += f", shift only {_r['shift']:.2f}"
        if _r.get("w") is not None:
            _line += (
                f", pattern {_r['pattern']:.2f}, w {_r['w']:.2f}. The pattern lands closer for"
                f" {_r['pattern_closer_share']:.0%} of the pears; mean difference pattern − w"
                f" {_r['pattern_minus_w']:+.2f} (95 % interval {_r['low']:+.2f} to {_r['high']:+.2f})."
            )
        else:
            _line += f", pattern {_r['pattern']:.2f} (no w version in this run)."
        _lines.append(_line)
    mo.vstack(
        [
            mo.md(
                "Lower = closer to the real pears of the target grade.\n\n"
                + "\n".join(_lines)
            ),
            mo.accordion(
                {
                    "Table behind this": mo.ui.table(
                        distance_table.with_columns(pl.selectors.float().round(3)),
                        selection=None,
                    )
                }
            ),
        ]
    )
    return (near,)


@app.cell(hide_code=True)
def _(figure_dir, near, run):
    _at = near.filter(pl.col("step").is_in(["decoded", "wedge_360", "normal_360"]))
    near_figure, _axes = plt.subplots(
        2, 2, figsize=(8, 8), squeeze=False, layout="constrained"
    )
    for _row, _group in enumerate(TITLES):
        for _column, (_measure, _name) in enumerate(
            (
                ("distance_latent", "edited latent"),
                ("distance_decoded", "decoded, encoded again"),
            )
        ):
            _ax = _axes[_row, _column]
            _wide = _at.filter(pl.col("group") == _group).pivot(
                on="version", index="fruit_id", values=_measure
            )
            if not {"pattern", "w"} <= set(_wide.columns):
                _ax.axis("off")
                continue
            _wide = _wide.drop_nulls(subset=["pattern", "w"])
            _ax.scatter(_wide["w"], _wide["pattern"], s=14, color=BLUE, alpha=0.7)
            _ax.scatter(
                _wide["unedited"],
                _wide["unedited"],
                s=10,
                color=GREY,
                marker="x",
                alpha=0.6,
            )
            _top = (
                float(np.nanmax(_wide.select("pattern", "w", "unedited").to_numpy()))
                * 1.05
            )
            _ax.plot([0, _top], [0, _top], color=INK, lw=0.8)
            _ax.set_xlim(0, _top)
            _ax.set_ylim(0, _top)
            _ax.set_aspect("equal")
            _ax.spines[["top", "right"]].set_visible(False)
            _closer = float((_wide["pattern"] < _wide["w"]).mean())
            _ax.set_title(
                f"{TITLES[_group]}, {_name}\npattern closer for {_closer:.0%} of {_wide.height} pears",
                fontsize=9,
            )
            _ax.set_xlabel("distance, moved along w")
            _ax.set_ylabel("distance, moved along the pattern")
    near_figure.savefig(figure_dir / f"27_{run.name}_plausibility.png", dpi=150)
    near_figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7c. Does the edit change the size or shape of the pear?

    Body of every decoded CT (scaled 0 to 1, above 0.1, largest connected part, cavities filled) against the
    same pear decoded without an edit: change in volume (as a fraction), in length along the stem–calyx axis
    and in largest width (in voxels of the 128-voxel volume). If the pattern changes the size and w does
    not, that counts against the pattern. Takes a few minutes; saved in the run folder.
    """)
    return


@app.cell(hide_code=True)
def _(run):
    body_button = mo.ui.run_button(label="Measure the bodies (a few minutes)")
    _file = run / "compare_body.parquet"
    body_button if not _file.exists() else mo.md(f"Read from `{_file.name}`.")
    return (body_button,)


@app.cell(hide_code=True)
def _(body_button, figure_dir, plan, run):
    _file = run / "compare_body.parquet"
    if _file.exists():
        _body = pl.read_parquet(_file)
    else:
        mo.stop(
            mo.running_in_notebook() and not body_button.value,
            mo.md("_Press the button to measure._"),
        )
        _body = body_table(run, plan)
        _body.write_parquet(_file)
    _edited = _body.filter(pl.col("step") != "decoded")
    body_summary = (
        _edited.group_by("group", "step", maintain_order=True)
        .agg(
            pears=pl.len(),
            volume_change_mean=pl.col("volume_change").mean(),
            volume_change_largest=pl.col("volume_change").abs().max(),
            length_change_mean=pl.col("length_change").mean(),
            length_changed_share=(pl.col("length_change") != 0).mean(),
            width_change_mean=pl.col("width_change").mean(),
        )
        .sort("group", "step")
    )
    # Volume change per pear, every direction at every width side by side (as section 5).
    _offsets = {"wedge_": -18, "shift_": 0, "normal_": 18}
    _jitter = np.random.default_rng(369)
    body_figure, _axes = plt.subplots(
        1, 2, figsize=(10, 3.8), squeeze=False, sharey=True, layout="constrained"
    )
    for _column, _group in enumerate(TITLES):
        _ax = _axes[0, _column]
        for _prefix, (_label, _colour) in VERSIONS.items():
            for _w in (90, 180, 270, 360):
                _values = (
                    100
                    * _edited.filter(
                        (pl.col("group") == _group)
                        & (pl.col("step") == f"{_prefix}{_w}")
                    )["volume_change"].to_numpy()
                )
                if not _values.size:
                    continue
                _x = _w + _offsets[_prefix]
                _ax.scatter(
                    _x + _jitter.uniform(-6, 6, _values.size),
                    _values,
                    s=6,
                    color=_colour,
                    alpha=0.35,
                    linewidths=0,
                    label=_label if _w == 90 else None,
                )
                _ax.plot(
                    [_x - 8, _x + 8], [np.median(_values)] * 2, color=_colour, lw=2.5
                )
        _ax.axhline(0, color=INK, lw=0.8)
        _ax.set_xticks([90, 180, 270, 360])
        _ax.set_title(TITLES[_group], fontsize=10)
        _ax.set_xlabel("changed side (degrees)")
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0, 0].set_ylabel("body volume against unedited (%)")
    _handles, _labels = _axes[0, 0].get_legend_handles_labels()
    body_figure.legend(
        _handles,
        _labels,
        loc="outside lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        markerscale=3,
    )
    body_figure.savefig(figure_dir / f"27_{run.name}_body.png", dpi=150)
    _lines = [
        f"- **{TITLES[r['group']]}, {r['step']}:** length changed in {r['length_changed_share']:.0%} of"
        f" {r['pears']} pears (mean {r['length_change_mean']:+.2f} voxels); width mean {r['width_change_mean']:+.2f} voxels."
        for r in body_summary.filter(pl.col("step").str.ends_with("_360")).iter_rows(
            named=True
        )
    ]
    mo.vstack(
        [
            body_figure,
            mo.md(
                "Length and width at 360° (in voxels of the 128-voxel volume):\n\n"
                + "\n".join(_lines)
            ),
            mo.accordion(
                {
                    "Table behind this (every step)": mo.ui.table(
                        body_summary.with_columns(pl.selectors.float().round(4)),
                        selection=None,
                        page_size=30,
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Does the CT change where the latent was changed?

    Left: mean CT change per pear inside the wedge (decoder output, 0 to 1; below 0 = darker). Right: mean
    absolute change in the quarter opposite to the wedge (only for 90° and 180°; above 0 = the edit spread
    there in decoding). The brightest voxel is checked in the sentence below. Every volume is scaled to 0 to 1 before it is judged; when the edit lowers the
    brightest voxel, that scaling undoes part of a change that is the same everywhere.
    """)
    return


@app.cell(hide_code=True)
def _(figure_dir, run):
    _file = run / "ct_change.parquet"
    mo.stop(not _file.exists(), mo.md("No edited volume decoded yet."))
    _all = pl.read_parquet(_file)
    _offsets = {"wedge_": -18, "shift_": 0, "normal_": 18}
    _jitter = np.random.default_rng(369)
    ct_figure, _axes = plt.subplots(
        2, 2, figsize=(10, 6.6), squeeze=False, layout="constrained"
    )
    for _row, _group in enumerate(TITLES):
        for _column, (_measure, _name) in enumerate(
            (
                ("signed_inside", "mean change inside the wedge"),
                ("absolute_opposite", "mean |change|, opposite quarter"),
            )
        ):
            _ax = _axes[_row, _column]
            for _prefix, (_label, _colour) in VERSIONS.items():
                for _w in (90, 180, 270, 360):
                    _values = (
                        _all.filter(
                            (pl.col("group") == _group)
                            & (pl.col("step") == f"{_prefix}{_w}")
                        )[_measure]
                        .drop_nulls()
                        .to_numpy()
                    )
                    if not _values.size:
                        continue
                    _x = _w + _offsets[_prefix]
                    _ax.scatter(
                        _x + _jitter.uniform(-6, 6, _values.size),
                        _values,
                        s=6,
                        color=_colour,
                        alpha=0.35,
                        linewidths=0,
                        label=_label if _w == 90 else None,
                    )
                    _ax.plot(
                        [_x - 8, _x + 8],
                        [np.median(_values)] * 2,
                        color=_colour,
                        lw=2.5,
                    )
            _ax.axhline(0, color=INK, lw=0.8)
            _ax.set_xticks([90, 180, 270, 360])
            _ax.spines[["top", "right"]].set_visible(False)
            if _row == 0:
                _ax.set_title(_name, fontsize=10)
            if _column == 0:
                _ax.set_ylabel(f"{TITLES[_group]}\nCT change (0 to 1)")
            if _row == 1:
                _ax.set_xlabel("changed side (degrees)")
    _handles, _labels = _axes[0, 0].get_legend_handles_labels()
    ct_figure.legend(
        _handles,
        _labels,
        loc="outside lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        markerscale=3,
    )
    ct_figure.savefig(figure_dir / f"27_{run.name}_ct_change.png", dpi=150)
    # Min-max scaling before judging: a lower brightest voxel would undo part of an even darkening.
    _lowered = _all.with_columns(
        drop=(pl.col("max_decoded") - pl.col("max_edited")) / pl.col("max_decoded")
    )
    _sentence = (
        f"Brightest voxel: lowered by more than 1 % in {(_lowered['drop'] > 0.01).sum()} of {_lowered.height}"
        f" edited volumes (largest drop {_lowered['drop'].max():.1%})."
    )
    _change = (
        _all.group_by("group", "step", "width", maintain_order=True)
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
        .sort("group", "step")
    )
    mo.vstack(
        [
            ct_figure,
            mo.md(_sentence),
            mo.accordion(
                {
                    "Table behind this": mo.ui.table(
                        _change, selection=None, page_size=30
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9. All numbers (for checking)

    `share_flipped`: of the pears whose decoded volume was on the right side of the cut-off
    (`n_started_right`), the share that crossed it. Intervals: 95 %, bootstrap over boxes; empty with fewer
    than 3 boxes.
    """)
    return


@app.cell(hide_code=True)
def _(scores):
    _numbers = summarise(scores)
    mo.accordion(
        {
            "All numbers per group, judge and step": mo.ui.table(
                _numbers.with_columns(pl.selectors.float().round(3)),
                selection=None,
                page_size=30,
            )
        }
    )
    return


if __name__ == "__main__":
    app.run()
