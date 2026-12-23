import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="31 Generated pears viewer")

with app.setup:
    import marimo as mo
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    import polars as pl

    from pearlatent.config import load_config
    from pearlatent.med3d_features import OBJECT_THRESHOLD, fruit_mask
    from pearlatent.pooling import scale_minmax


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 31 Generated pears viewer

    **Question.** Do Hugo's generated pears contain bright material outside the fruit (a frame along
    the walls of the volume, or a volume full of noise), and how often? This notebook lets Ruben
    look at the raw volumes himself, so the stray-voxel count of run `20261218T163708Z_check_med3d`
    can be checked by eye instead of believed.

    **Inputs.** `synthetic_dir` (the 6,000 generated `.nii`), `ct_dir_2425` and `ct_dir_2526` (real
    pears for comparison), `derived/synthetic/20261218T163708Z_check_med3d/stray.parquet`.

    **Outputs.** None; viewing only.

    **Status.** **In use** for the talk with Hugo. 18 December 2026.

    How to use it:
    1. **Random sample** first: pears drawn at random (not chosen by Claude), raw, no colouring. Count
       for yourself how many have something around the pear. Change the seed for another sample.
    2. Then **one pear**: type its number and scroll through the slices. The number Claude's check gave
       is printed above, so you can see whether it matches what you see.
    3. Contrast "faint": the grey scale runs from 0 to 0.2 instead of 0 to 1, so anything above the
       black background shows up. The fruit is then plain white; this is for the background only.
    """)
    return


@app.cell
def _():
    cfg = load_config()
    stray = pl.read_parquet(
        cfg.path("derived_dir")
        / "synthetic/20261218T163708Z_check_med3d/stray.parquet"
    )
    return cfg, stray


@app.cell
def _(cfg):
    def load_generated(number: int) -> np.ndarray:
        """Generated pear `<number>.nii`, min-max scaled to [0, 1] as at every load."""
        path = cfg.path("synthetic_dir") / f"{number}.nii"
        return scale_minmax(np.asarray(nib.load(path).dataobj))

    def load_real(season: str, stem: str) -> np.ndarray:
        """Real pear `<stem>.nii` of one season, min-max scaled to [0, 1]."""
        path = cfg.path(f"ct_dir_{season}") / f"{stem}.nii"
        return scale_minmax(np.asarray(nib.load(path).dataobj))

    return load_generated, load_real


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Random sample (raw, no colouring)

    Each pear: left the maximum along one side (every voxel along the line of sight; anything bright
    anywhere in the volume shows), right the slice 3 voxels from the wall of the volume, where the
    frame sits. Long axis upward, calyx at the bottom.
    """)
    return


@app.cell
def _():
    sample_seed = mo.ui.number(start=0, stop=10_000, value=369, label="Seed of the random sample")
    sample_size = mo.ui.slider(4, 16, step=4, value=8, label="Pears in the sample")
    sample_contrast = mo.ui.radio(
        ["normal (0 to 1)", "faint (0 to 0.2)"], value="normal (0 to 1)", label="Contrast"
    )
    mo.hstack([sample_seed, sample_size, sample_contrast])
    return sample_contrast, sample_seed, sample_size


@app.cell
def _(load_generated, sample_contrast, sample_seed, sample_size):
    _rng = np.random.default_rng(sample_seed.value)
    sample_numbers = sorted(_rng.choice(6000, sample_size.value, replace=False).tolist())
    _vmax = 1.0 if sample_contrast.value.startswith("normal") else 0.2
    _cols = 4
    _rows = sample_size.value // _cols
    _fig, _axes = plt.subplots(_rows, 2 * _cols, figsize=(16, 2.4 * _rows))
    _axes = np.atleast_2d(_axes)
    for _i, _n in enumerate(sample_numbers):
        _v = load_generated(_n)
        _r, _c = divmod(_i, _cols)
        _axes[_r, 2 * _c].imshow(_v.max(axis=1).T, cmap="gray", origin="lower", vmin=0, vmax=_vmax)
        _axes[_r, 2 * _c].set_title(f"{_n}.nii  side, maximum", fontsize=8)
        _axes[_r, 2 * _c + 1].imshow(_v[:, 3, :].T, cmap="gray", origin="lower", vmin=0, vmax=_vmax)
        _axes[_r, 2 * _c + 1].set_title("slice 3 from the wall", fontsize=8)
    for _a in _axes.flat:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return (sample_numbers,)


@app.cell
def _(sample_numbers, stray):
    mo.vstack(
        [
            mo.md("Claude's count for these pears (look first, then compare):"),
            stray.filter(
                pl.col("fruit_id").is_in([f"syn_{n}" for n in sample_numbers])
            ).select("fruit_id", "stray_voxels", "stray_pieces", "stray_largest"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. One pear, slice by slice

    Generated pear by number, or a real pear for comparison. Three cuts through the volume at the
    chosen positions. "Show Claude's fruit mask" draws the outline of what the check counts as the
    fruit; everything bright outside that outline is counted as stray.
    """)
    return


@app.cell
def _():
    source = mo.ui.radio(
        ["generated", "real 2425", "real 2526"], value="generated", label="Source"
    )
    generated_number = mo.ui.number(start=0, stop=5999, value=991, label="Generated pear number")
    real_stem = mo.ui.text(value="A46", label="Real pear file (for example A46)")
    mo.hstack([source, generated_number, real_stem])
    return generated_number, real_stem, source


@app.cell
def _(generated_number, load_generated, load_real, real_stem, source):
    if source.value == "generated":
        volume = load_generated(int(generated_number.value))
        volume_id = f"syn_{int(generated_number.value)}"
    else:
        _season = source.value.split()[1]
        volume = load_real(_season, real_stem.value.strip())
        volume_id = f"{_season}_{real_stem.value.strip()}"
    return volume, volume_id


@app.cell
def _():
    cut_x = mo.ui.slider(0, 127, value=64, label="Side cut position (axis 1)")
    cut_y = mo.ui.slider(0, 127, value=64, label="Front cut position (axis 2)")
    cut_z = mo.ui.slider(0, 127, value=64, label="Cross-section height (axis 3)")
    one_contrast = mo.ui.radio(
        ["normal (0 to 1)", "faint (0 to 0.2)"], value="normal (0 to 1)", label="Contrast"
    )
    show_mask = mo.ui.checkbox(value=False, label="Show Claude's fruit mask")
    mo.vstack([mo.hstack([cut_x, cut_y, cut_z]), mo.hstack([one_contrast, show_mask])])
    return cut_x, cut_y, cut_z, one_contrast, show_mask


@app.cell
def _(volume):
    # The same mask the stray check used: largest connected part above 0.1, holes filled.
    mask = fruit_mask(volume)
    return (mask,)


@app.cell
def _(cut_x, cut_y, cut_z, mask, one_contrast, show_mask, stray, volume, volume_id):
    _vmax = 1.0 if one_contrast.value.startswith("normal") else 0.2
    _cuts = [
        ("side cut", volume[cut_x.value, :, :].T, mask[cut_x.value, :, :].T, "lower"),
        ("front cut", volume[:, cut_y.value, :].T, mask[:, cut_y.value, :].T, "lower"),
        ("cross-section", volume[:, :, cut_z.value], mask[:, :, cut_z.value], "upper"),
    ]
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 5))
    for _ax, (_title, _img, _m, _origin) in zip(_axes, _cuts, strict=True):
        _ax.imshow(_img, cmap="gray", origin=_origin, vmin=0, vmax=_vmax)
        if show_mask.value:
            _ax.contour(_m.astype(float), levels=[0.5], colors="red", linewidths=0.8, origin=_origin)
        _ax.set_title(_title)
        _ax.axis("off")
    _fig.tight_layout()
    _row = stray.filter(pl.col("fruit_id") == volume_id)
    _count = (
        f"stray voxels {_row['stray_voxels'][0]}, pieces {_row['stray_pieces'][0]}, "
        f"largest piece {_row['stray_largest'][0]}"
        if _row.height
        else "not in the stray table"
    )
    _outside = int(((volume > OBJECT_THRESHOLD) & ~mask).sum())
    mo.vstack(
        [
            mo.md(
                f"**{volume_id}**. Claude's check: {_count}. "
                f"Recomputed here: {_outside} bright voxels outside the mask."
            ),
            _fig,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
