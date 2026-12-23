import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium", app_title="32 Generated pears in the PCA of the real pears"
)

with app.setup:
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from sklearn.decomposition import PCA

    from pearlatent.config import load_config
    from pearlatent.feature_sets import load_features
    from pearlatent.fruit_table import drop_faulty_volumes, open_fruit
    from pearlatent.runs import ENCODING_RUN_DIR
    from pearlatent.synthetic_run import (
        NOISY_THRESHOLD,
        WEDGE_RUN_DIR,
        generated_labels,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 32 Generated pears in the PCA of the real pears

    **Question.** Where do Hugo's 6,000 generated pears lie among the real pears, in the latent of
    our encoder and in Med3D features? Do the noisy ones (`docs/outlier_rule.md` section 13) stand
    apart? Pictures only; no numbers are drawn from them yet.

    **Inputs.** Real pears: latents of `ENCODING_RUN` and the Med3D run (open fruit, without Hugo's
    528 encoder-training fruit and without faulty volumes; the training fruit were in this PCA until
    23 December 2026, against charter rule 2). Generated pears: latents `derived/latents/hugo_vae/20261218T174511Z_synthetic`, Med3D
    features and stray counts `derived/synthetic/20261218T163708Z_check_med3d`. Decoded real pears:
    the 188 `decoded` volumes of the wedge run (latent re-encoded from the decoded volume, `mu_back`).

    **Outputs.** None (figures in the notebook).

    **Status.** **In use** for the talk with Hugo. 18 December 2026; not yet read by Ruben, and the PCA
    changed on 23 December (without Hugo's training fruit); parallel coordinates added the same day.

    **How it is made.** PCA fitted on the real pears only, centred, not scaled (as every other
    analysis in this thesis). The generated and decoded pears are projected into that PCA; they do
    not change the axes. Disclaimer: Hugo decoded the generated pears with `checkpoint.pth`, we
    encode with `best.pth`.
    """)
    return


@app.cell
def _():
    cfg = load_config()
    derived = cfg.path("derived_dir")
    check_run = derived / "synthetic/20261218T163708Z_check_med3d"
    generated_latent_run = derived / "latents/hugo_vae/20261218T174511Z_synthetic"
    wedge_med3d_run = derived / "synthetic/20261218T213831Z_wedge_med3d"
    return cfg, check_run, derived, generated_latent_run, wedge_med3d_run


@app.cell
def _(cfg, derived):
    # Real pears: the open fruit of the analysis, without Hugo's encoder-training fruit (charter
    # rule 2) and without faulty volumes (docs/outlier_rule.md).
    _all = open_fruit(cfg)
    real = drop_faulty_volumes(_all, derived / "volume_decisions.csv").with_columns(
        pl.when(pl.col("season") == "2526")
        .then(pl.lit("real 2526"))
        .otherwise(pl.lit("real 2425, Hugo's validation"))
        .alias("real_group")
    )
    print(
        f"open real fruit: {_all.height} in, {real.height} after dropping faulty volumes"
    )
    print(real.group_by("real_group").len().sort("real_group"))
    return (real,)


@app.cell
def _(check_run, wedge_med3d_run):
    generated = generated_labels(pl.read_parquet(check_run / "stray.parquet"))
    decoded = pl.read_parquet(check_run / "manifest_decoded_real.parquet")
    # The same pears edited over the whole pear (360°): along the pattern (`wedge_360`) and
    # along the weights w (`normal_360`); healthy pears browned, bad pears healed.
    edited = pl.read_parquet(wedge_med3d_run / "manifest.parquet")
    print(
        f"decoded real pears: {decoded.height}; noisy threshold: > {NOISY_THRESHOLD} stray voxels"
    )
    print(edited.group_by("step", "group").len().sort("step", "group"))
    return decoded, edited, generated


@app.cell
def _(
    cfg,
    check_run,
    decoded,
    derived,
    edited,
    generated_latent_run,
    real,
    wedge_med3d_run,
):
    def load_spaces():
        """Rows of the four groups in both spaces: space -> (real, decoded, generated, edited)."""
        _latents = np.load(derived / ENCODING_RUN_DIR / "latents.npy", mmap_mode="r")
        latent_real = np.asarray(
            _latents[real["position"].to_numpy()], np.float32
        ).reshape(real.height, -1)
        _wedge = derived / WEDGE_RUN_DIR
        latent_decoded = np.stack(
            [
                np.load(_wedge / "volumes" / f"{r:04d}.npz")["mu_back"].ravel()
                for r in decoded["row"]
            ]
        )
        latent_generated = np.load(generated_latent_run / "latents.npy", mmap_mode="r")
        latent_edited = np.stack(
            [
                np.load(_wedge / "volumes" / f"{r:04d}.npz")["mu_back"].ravel()
                for r in edited["row"]
            ]
        )
        med3d_real = load_features(cfg, "med3d", real["fruit_id"].to_list())
        med3d_decoded = np.load(check_run / "features_decoded_real.npy")
        med3d_generated = np.load(check_run / "features_generated.npy")
        med3d_edited = np.load(wedge_med3d_run / "features.npy")
        return {
            "latent (32³)": (
                latent_real,
                latent_decoded,
                latent_generated,
                latent_edited,
            ),
            "Med3D (512)": (med3d_real, med3d_decoded, med3d_generated, med3d_edited),
        }

    spaces = load_spaces()
    return (spaces,)


@app.cell
def _(spaces):
    def fit_and_project(
        real_rows, decoded_rows, generated_rows, edited_rows, n_components=10
    ):
        """PCA fitted on the real rows only (centred, not scaled); all groups projected.

        `randomized` solver with a fixed seed: the same axes on every run. The generated rows
        (6,000 × 32,768 in the latent) are projected in blocks of 500 to keep memory low.
        """
        pca = PCA(n_components=n_components, svd_solver="randomized", random_state=369)
        real_scores = pca.fit_transform(real_rows)
        decoded_scores = pca.transform(decoded_rows)
        edited_scores = pca.transform(edited_rows)
        generated_scores = np.concatenate(
            [
                pca.transform(
                    np.asarray(generated_rows[i : i + 500], np.float32).reshape(
                        min(500, len(generated_rows) - i), -1
                    )
                )
                for i in range(0, len(generated_rows), 500)
            ]
        )
        return (
            pca.explained_variance_ratio_,
            real_scores,
            decoded_scores,
            generated_scores,
            edited_scores,
        )

    projections = {name: fit_and_project(*rows) for name, rows in spaces.items()}
    for _name, (_ratio, *_rest) in projections.items():
        print(_name, "share of real variance, PC1 to PC6:", np.round(_ratio[:6], 3))
    return (projections,)


@app.cell
def _():
    space = mo.ui.dropdown(
        list(["latent (32³)", "Med3D (512)"]), value="latent (32³)", label="Space"
    )
    pc_x = mo.ui.dropdown(
        [f"PC{i}" for i in range(1, 11)], value="PC1", label="Horizontal"
    )
    pc_y = mo.ui.dropdown(
        [f"PC{i}" for i in range(1, 11)], value="PC2", label="Vertical"
    )
    mo.hstack([space, pc_x, pc_y])
    return pc_x, pc_y, space


@app.cell
def _(decoded, edited, generated, pc_x, pc_y, projections, real, space):
    _ratio, _real, _decoded, _gen, _edited = projections[space.value]
    _i, _j = int(pc_x.value[2:]) - 1, int(pc_y.value[2:]) - 1
    _xlabel = f"{pc_x.value} ({100 * _ratio[_i]:.1f} % of real variance)"
    _ylabel = f"{pc_y.value} ({100 * _ratio[_j]:.1f} % of real variance)"
    _noisy = generated["noisy"].to_numpy()

    _fig, _axes = plt.subplots(2, 3, figsize=(19, 11), sharex=True, sharey=True)
    # (a) real pears by season and Hugo's split
    _ax = _axes[0, 0]
    for _g, _c in [
        ("real 2425, Hugo's validation", "tab:cyan"),
        ("real 2526", "tab:red"),
    ]:
        _m = (real["real_group"] == _g).to_numpy()
        _ax.scatter(
            _real[_m, _i],
            _real[_m, _j],
            s=8,
            c=_c,
            alpha=0.7,
            label=f"{_g} ({_m.sum()})",
        )
    _ax.set_title("(a) real pears by season")
    # (b) real pears by defective grade
    _ax = _axes[0, 1]
    for _grade, _c in zip(
        range(4), ["#bbbbbb", "#f2c14e", "#e07a1f", "#8b0000"], strict=True
    ):
        _m = (real["defective"] == _grade).to_numpy()
        _ax.scatter(
            _real[_m, _i],
            _real[_m, _j],
            s=8,
            c=_c,
            alpha=0.8,
            label=f"defective {_grade} ({_m.sum()})",
        )
    _ax.set_title("(b) real pears by defective grade")
    # (c) generated pears, clean and noisy, over the real pears in grey
    _ax = _axes[0, 2]
    _ax.scatter(
        _real[:, _i], _real[:, _j], s=6, c="#cccccc", label=f"real ({len(_real)})"
    )
    _ax.scatter(
        _gen[~_noisy, _i],
        _gen[~_noisy, _j],
        s=3,
        c="tab:green",
        alpha=0.25,
        label=f"generated, clean ({(~_noisy).sum()})",
    )
    _ax.scatter(
        _gen[_noisy, _i],
        _gen[_noisy, _j],
        s=3,
        c="tab:purple",
        alpha=0.35,
        label=f"generated, noisy ({_noisy.sum()})",
    )
    _ax.set_title("(c) generated pears projected in")
    # (d) decoded real pears over the real pears in grey
    _ax = _axes[1, 0]
    _ax.scatter(
        _real[:, _i], _real[:, _j], s=6, c="#cccccc", label=f"real ({len(_real)})"
    )
    _ax.scatter(
        _decoded[:, _i],
        _decoded[:, _j],
        s=10,
        c="black",
        label=f"decoded real ({decoded.height})",
    )
    _ax.set_title("(d) decoded real pears projected in (yardstick for decoding)")
    # (e) and (f): the same pears edited over the whole pear, a line from each decoded pear
    # (black) to its edited version; red = healthy pear browned, blue = bad pear healed.
    _decoded_row = {f: k for k, f in enumerate(decoded["fruit_id"].to_list())}
    for _ax, _step, _title in [
        (_axes[1, 1], "wedge_360", "(e) edited along the pattern, 360°"),
        (_axes[1, 2], "normal_360", "(f) edited along w, 360°"),
    ]:
        _ax.scatter(
            _real[:, _i], _real[:, _j], s=6, c="#cccccc", label=f"real ({len(_real)})"
        )
        _ax.scatter(
            _decoded[:, _i], _decoded[:, _j], s=6, c="black", label="decoded, unedited"
        )
        for _group, _c, _what in [
            ("healthy", "tab:red", "healthy, browned"),
            ("bad", "tab:blue", "bad, healed"),
        ]:
            _rows = edited.with_row_index("k").filter(
                (pl.col("step") == _step) & (pl.col("group") == _group)
            )
            _k = _rows["k"].to_numpy()
            _d = np.array([_decoded_row[f] for f in _rows["fruit_id"]])
            for _a_row, _b_row in zip(_d, _k, strict=True):
                _ax.plot(
                    [_decoded[_a_row, _i], _edited[_b_row, _i]],
                    [_decoded[_a_row, _j], _edited[_b_row, _j]],
                    c=_c,
                    lw=0.4,
                    alpha=0.4,
                )
            _ax.scatter(
                _edited[_k, _i],
                _edited[_k, _j],
                s=12,
                c=_c,
                label=f"{_what} ({len(_k)})",
            )
        _ax.set_title(_title)
    for _a in _axes.flat:
        _a.legend(fontsize=8, markerscale=2, loc="best")
        _a.axhline(0, c="#eeeeee", lw=0.8, zorder=0)
        _a.axvline(0, c="#eeeeee", lw=0.8, zorder=0)
    for _a in _axes[1]:
        _a.set_xlabel(_xlabel)
    for _a in _axes[:, 0]:
        _a.set_ylabel(_ylabel)
    _fig.suptitle(
        f"{space.value}: PCA fitted on {len(_real)} real pears only", fontsize=13
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **How to read the six panels.** Same axes in all six. (a) and (b) show the real pears only:
    the structure the PCA was built on. (c) puts the generated pears on top: if they look like real
    pears they fall inside the grey cloud; noisy ones that land far outside are outliers in this
    space. (d) shows real pears that only went through encoding and decoding: any shift there is
    caused by the decoder, not by the generator, and is the yardstick for (c). (e) and (f) show our
    counterfactual pears (run `20261216T101741Z_wedge_edits`, the whole pear edited): each line
    runs from the decoded unedited pear (black) to its edited version, along the pattern in (e)
    and along the weights w in (f); red healthy pears browned, blue bad pears healed.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Parallel coordinates: many PCs at once

    A 2D plot shows two PCs, so a group that stands apart on another PC stays hidden. Here each
    vertical axis is one PC and each line is one pear. **Look for** axes where a group's lines leave
    the range of the real pears. Drag along an axis to keep only the lines that pass there; drag an
    axis name to move it.

    Choose the PCs and the groups below; the space (latent or Med3D) is the choice at the top. The
    generated pears shown are a random draw (seed 369), because 6,000 lines hide each other;
    a group can still lie on top of another one, so switch groups off to see what is below. PCs are
    in units of the real pears' standard deviation, so 0 is the mean real pear and ±3 is unusual for
    a real pear.
    """)
    return


@app.cell(hide_code=True)
def _():
    group_colours = {
        "real, healthy (0, 1)": "#9a9a9a",
        "real, bad (2, 3)": "#c0392b",
        "generated, clean": "#2e8b57",
        "generated, noisy": "#7d3c98",
        "decoded real": "#111111",
        "edited along the pattern, 360°": "#e08e0b",
        "edited along w, 360°": "#2874a6",
    }
    shown_pcs = mo.ui.multiselect(
        [f"PC{i}" for i in range(1, 11)],
        value=[f"PC{i}" for i in range(1, 9)],
        label="PCs",
    )
    shown_groups = mo.ui.multiselect(
        list(group_colours), value=list(group_colours)[:3], label="Groups"
    )
    n_generated = mo.ui.slider(
        50, 1500, step=50, value=100, label="Generated pears per group", show_value=True
    )
    mo.hstack([shown_pcs, shown_groups, n_generated], justify="start", wrap=True)
    return group_colours, n_generated, shown_groups, shown_pcs


@app.cell(hide_code=True)
def _(
    edited,
    generated,
    group_colours,
    n_generated,
    projections,
    real,
    shown_groups,
    shown_pcs,
    space,
):
    mo.stop(
        not shown_pcs.value or not shown_groups.value,
        mo.md("_Choose at least one PC and one group._"),
    )
    _, _real, _decoded, _gen, _edited = projections[space.value]
    _bad = (real["defective"] >= 2).to_numpy()
    _noisy = generated["noisy"].to_numpy()
    _step = edited["step"].to_numpy()
    _rng = np.random.default_rng(369)

    def _draw(mask):
        _rows = np.flatnonzero(mask)
        return _rng.choice(_rows, min(n_generated.value, len(_rows)), replace=False)

    _all = {
        "real, healthy (0, 1)": _real[~_bad],
        "real, bad (2, 3)": _real[_bad],
        "generated, clean": _gen[_draw(~_noisy)],
        "generated, noisy": _gen[_draw(_noisy)],
        "decoded real": _decoded,
        "edited along the pattern, 360°": _edited[_step == "wedge_360"],
        "edited along w, 360°": _edited[_step == "normal_360"],
    }
    _names = [g for g in group_colours if g in shown_groups.value]
    _values = np.concatenate([_all[g] for g in _names]) / _real.std(axis=0)
    _code = np.concatenate([np.full(len(_all[g]), k) for k, g in enumerate(_names)])
    print("lines: " + ", ".join(f"{g} {len(_all[g])}" for g in _names))
    # One colour band per group.
    _n = len(_names)
    _scale = [
        [_edge / _n, group_colours[g]]
        for k, g in enumerate(_names)
        for _edge in (k, k + 1)
    ]
    # The same range on every axis, so the spread of the PCs can be compared.
    _picked = sorted(int(p[2:]) - 1 for p in shown_pcs.value)
    _limit = float(np.ceil(np.abs(_values[:, _picked]).max()))
    parallel_figure = go.Figure(
        go.Parcoords(
            dimensions=[
                dict(
                    label="group",
                    values=_code,
                    range=[-0.5, _n - 0.5],
                    tickvals=list(range(_n)),
                    ticktext=_names,
                ),
                *[
                    dict(
                        label=f"PC{p + 1}",
                        values=_values[:, p],
                        range=[-_limit, _limit],
                    )
                    for p in _picked
                ],
            ],
            line=dict(color=_code, colorscale=_scale, cmin=-0.5, cmax=_n - 0.5),
        )
    )
    parallel_figure.update_layout(
        height=500,
        margin=dict(l=190, r=40, t=80, b=30),
        title=f"{space.value}: PC scores in SD of the real pears",
    )
    parallel_figure
    return


if __name__ == "__main__":
    app.run()
