"""Pattern against w: the comparison fixed in section 13 of `docs/methods_counterfactuals.md`.

    uv run --no-sync python -m pearlatent.wedge_compare --run derived/wedge_edits/<run>

Run after `wedge_edit_run score`. Writes three tables to the run folder and prints them:

1. `compare_flips.parquet` (section 13 item 3): per judge, group and width, the share of pears that the
   judge calls the other class after the edit along the pattern (`wedge_<width>`) and along w
   (`normal_<width>`), on the same pears (only those the judge put on the right side when unedited),
   with the paired difference and a 95 % interval by a bootstrap over boxes. Primary: healthy, 360°,
   Med3D and ResNet-18.
2. `compare_plausibility.parquet` (item 4): per pear and version, the distance of its ring profile to the
   mean profile of real pears of the target grade (grade 3 without cavity when browned, grade 0 when healed),
   on the edited latent and on the decoded pear encoded again (`mu_back`).
   Profile: 7 percentiles of the cell values of every ring, inner 6 radii only, rings with at least 12 cells
   (the scratch check of section 11, 14 December 2026).
3. `compare_body.parquet` (item 5): body volume, length and largest width of every decoded CT, against the
   same pear decoded without an edit.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import polars as pl

from pearlatent.nuisance import box_bootstrap
from pearlatent.pooling import MASK_THRESHOLD, scale_minmax
from pearlatent.wedge_edit import N_RINGS, ring_of_cell
from pearlatent.wedge_edit_run import against_decoded, open_model_fruit, volume_file

PERCENTILES = (2, 10, 25, 50, 75, 90, 98)
INNER_RADII = (
    6  # of the 8 radius bins: the outer two hold the skin and the edge of the mask
)
MIN_RING_CELLS = 12  # fewer cells give unstable percentiles
MIN_REFERENCE_PEARS = (
    10  # a ring enters the distance only when this many reference pears have it
)
DIRECTIONS = {"pattern": "wedge", "w": "normal", "shift": "shift"}


# ---------------------------------------------------------------------------
# 1. Flips, paired per pear
# ---------------------------------------------------------------------------


def paired_flips(
    scores: pl.DataFrame, width: int, a: str = "wedge", b: str = "normal"
) -> pl.DataFrame:
    """Share flipped along version a and b at one width, on the same pears, per group and judge.

    In: `scores.parquet` of a scored run. Only pears that the judge put on the right side of its cut-off
    when unedited count (as in `wedge_edit_run.summarise`). Out: one row per group and judge, with the
    counts of the four cells (both, only a, only b, neither), the two shares, their difference a - b, and
    a 95 % box-bootstrap interval of the difference.
    """
    table = against_decoded(scores).filter(pl.col("started_right"))
    step_a, step_b = f"{a}_{width}", f"{b}_{width}"
    left = table.filter(pl.col("step") == step_a).select(
        "fruit_id", "box", "group", "judge", flip_a="flipped"
    )
    right = table.filter(pl.col("step") == step_b).select(
        "fruit_id", "judge", flip_b="flipped"
    )
    paired = left.join(right, on=["fruit_id", "judge"], how="inner", validate="1:1")
    rows = []
    for (group, judge), part in paired.group_by(
        ["group", "judge"], maintain_order=True
    ):
        fa, fb = part["flip_a"].to_numpy(), part["flip_b"].to_numpy()
        row = {
            "group": group,
            "judge": judge,
            "width": width,
            "n": part.height,
            "both": int((fa & fb).sum()),
            f"only_{a}": int((fa & ~fb).sum()),
            f"only_{b}": int((~fa & fb).sum()),
            "neither": int((~fa & ~fb).sum()),
            f"share_{a}": float(fa.mean()),
            f"share_{b}": float(fb.mean()),
            "difference": float(fa.mean() - fb.mean()),
            "low": None,
            "high": None,
        }
        if part["box"].n_unique() >= 3:
            row["low"], row["high"] = box_bootstrap(
                lambda t: float(t["flip_a"].mean() - t["flip_b"].mean()), part
            )
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


# ---------------------------------------------------------------------------
# 2. Plausibility: ring profile against real pears of the target grade
# ---------------------------------------------------------------------------


def ring_profile(latent: np.ndarray, body: np.ndarray) -> np.ndarray:
    """(160, 7) percentiles of the cell values of every ring; NaN for outer radii and small rings.

    In: one 32³ latent and its body mask (32³). Rings as in `wedge_edit.ring_of_cell` (20 heights x 8 radii,
    ring = height x 8 + radius).
    """
    ring = ring_of_cell(np.asarray(body, dtype=bool))
    values = np.asarray(latent, dtype=float).reshape(ring.shape)
    out = np.full((N_RINGS, len(PERCENTILES)), np.nan)
    for r in range(N_RINGS):
        cells = values[ring == r]
        if r % 8 < INNER_RADII and cells.size >= MIN_RING_CELLS:
            out[r] = np.percentile(cells, PERCENTILES)
    return out


def reference_profile(profiles: np.ndarray) -> np.ndarray:
    """Mean profile over reference pears; NaN where fewer than MIN_REFERENCE_PEARS have the ring."""
    stacked = np.asarray(profiles, dtype=float)
    present = np.isfinite(stacked[:, :, 0]).sum(axis=0)
    # rings that no pear has give an all-NaN column; nanmean warns about those, they stay NaN
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(stacked, axis=0)
    mean[present < MIN_REFERENCE_PEARS] = np.nan
    return mean


def profile_distance(profile: np.ndarray, reference: np.ndarray) -> float:
    """Root mean square difference over the rings both have, in latent units (as the scratch check)."""
    both = np.isfinite(profile[:, 0]) & np.isfinite(reference[:, 0])
    if not both.any():
        return float("nan")
    return float(np.sqrt(((profile[both] - reference[both]) ** 2).mean()))


# ---------------------------------------------------------------------------
# 3. Body of the decoded CT
# ---------------------------------------------------------------------------


def body_size(volume: np.ndarray) -> dict:
    """Body volume (voxels), length (slices along the stem-calyx axis) and largest width (voxels).

    The volume is min-max scaled as every judged volume; fruit = above MASK_THRESHOLD (0.1, as the fruit
    masks); the largest connected part with its holes filled, so cavities count as body. Width = largest
    extent along the first two axes over all slices.
    """
    from scipy import ndimage

    fruit = scale_minmax(volume) > MASK_THRESHOLD
    labels, n = ndimage.label(fruit)
    if n == 0:
        return {"body_voxels": 0, "length": 0, "width": 0}
    body = labels == (np.argmax(np.bincount(labels.ravel())[1:]) + 1)
    body = ndimage.binary_fill_holes(body)
    slices = np.flatnonzero(body.any(axis=(0, 1)))
    extent = [
        int(np.ptp(np.flatnonzero(body.any(axis=other)))) + 1
        for other in ((1, 2), (0, 2))
    ]
    return {
        "body_voxels": int(body.sum()),
        "length": int(slices[-1] - slices[0] + 1),
        "width": max(extent),
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def longitudinal_cut(volume: np.ndarray, centre_deg: float) -> np.ndarray:
    """Plane through the stem-calyx axis at angle `centre_deg` (0 = first array axis, as `wedge_edit.cell_angle`).

    In: one volume (128, 128, 128). Out: (height, 128) image, rows = height (calyx end first), columns =
    position along the line; the side the angle points to is on the right, so a wedge around `centre_deg`
    is the right half. The axis passes through the mean position of the fruit voxels (scaled value above
    MASK_THRESHOLD) in the plane of the first two axes. Linear interpolation between voxels.
    """
    from scipy.ndimage import map_coordinates

    v = np.asarray(volume, dtype=np.float32)
    cx, cy, _ = np.argwhere(scale_minmax(v) > MASK_THRESHOLD).mean(axis=0)
    angle = np.radians(centre_deg)
    along, height = np.meshgrid(
        np.arange(-64, 64), np.arange(v.shape[2]), indexing="xy"
    )
    coords = np.stack([cx + along * np.cos(angle), cy + along * np.sin(angle), height])
    return map_coordinates(v, coords, order=1, mode="constant")


def version_of(step: str) -> str | None:
    """'wedge_360' -> 'pattern', 'normal_90' -> 'w', 'shift_180' -> 'shift'; else None."""
    prefix = step.rsplit("_", 1)[0]
    return {v: k for k, v in DIRECTIONS.items()}.get(prefix)


def plausibility(cfg, run: Path, plan: pl.DataFrame) -> pl.DataFrame:
    """Distance of every edited pear (latent and decoded) to the real pears of its target grade."""
    from pearlatent.runs import ENCODING_RUN_DIR

    fruit = open_model_fruit(cfg)
    encoding = cfg.path("derived_dir") / ENCODING_RUN_DIR
    latents = np.load(encoding / "latents.npy", mmap_mode="r")
    masks = np.load(encoding / "masks.npy", mmap_mode="r")
    targets = {
        # browned healthy pears go to grade 3 without cavity; healed bad pears to grade 0
        "healthy": fruit.filter((pl.col("browning") == 3) & (pl.col("cavity") == 0)),
        "bad": fruit.filter(pl.col("defective") == 0),
    }
    references = {}
    for group, ref in targets.items():
        profiles = [
            ring_profile(
                np.asarray(latents[p], dtype=float).reshape(32, 32, 32), masks[p]
            )
            for p in ref["position"]
        ]
        references[group] = reference_profile(np.stack(profiles))
        print(f"reference for {group} pears: {ref.height} real pears")
    edited = np.load(run / "latents.npy", mmap_mode="r")
    rows = []
    for item in plan.iter_rows(named=True):
        version = "unedited" if item["step"] == "decoded" else version_of(item["step"])
        if version is None:
            continue  # control and the plain wedges without a direction label are not compared here
        body = np.array(masks[item["position"]], dtype=bool)
        reference = references[item["group"]]
        row = {k: item[k] for k in ("fruit_id", "box", "group", "step", "width")} | {
            "version": version
        }
        row["distance_latent"] = profile_distance(
            ring_profile(np.asarray(edited[item["row"]], dtype=float), body), reference
        )
        file = volume_file(run, item["row"])
        row["distance_decoded"] = None
        if file.exists():
            with np.load(file) as saved:
                row["distance_decoded"] = profile_distance(
                    ring_profile(saved["mu_back"].astype(float), body), reference
                )
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def paired_distance(table: pl.DataFrame, column: str, width: int = 360) -> pl.DataFrame:
    """Per group: mean distance of each version at one width, and pattern - w paired per pear, with interval."""
    rows = []
    wide = table.filter(
        pl.col("step").is_in(
            [f"wedge_{width}", f"normal_{width}", f"shift_{width}", "decoded"]
        )
    ).pivot(on="version", index=["fruit_id", "box", "group"], values=column)
    for (group,), part in wide.group_by(["group"], maintain_order=True):
        # bad pears have no shift-only version: keep pears that have what is compared
        needed = [v for v in ("unedited", "pattern", "w") if v in part.columns]
        part = part.drop_nulls(subset=needed)
        row = {"group": group, "measure": column, "width": width, "n": part.height}
        row |= {
            v: part[v].mean()  # None when the group has no such version
            for v in ("unedited", "shift", "pattern", "w")
            if v in part.columns
        }
        if not {"pattern", "w"} <= set(part.columns):
            rows.append(
                row
            )  # a run without the w version (the pilot): no paired difference
            continue
        diff = part.with_columns(d=pl.col("pattern") - pl.col("w"))
        row["pattern_minus_w"] = float(diff["d"].mean())
        row["pattern_closer_share"] = float((diff["d"] < 0).mean())
        row["low"], row["high"] = box_bootstrap(lambda t: float(t["d"].mean()), diff)
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def body_table(run: Path, plan: pl.DataFrame) -> pl.DataFrame:
    """Body size of every decoded volume, and its change against the pear decoded without an edit."""
    rows = []
    for item in plan.iter_rows(named=True):
        file = volume_file(run, item["row"])
        if not file.exists():
            continue
        with np.load(file) as saved:
            size = body_size(saved["volume"].astype(np.float32))
        rows.append(
            {k: item[k] for k in ("fruit_id", "box", "group", "step", "width")} | size
        )
    table = pl.DataFrame(rows)
    plain = table.filter(pl.col("step") == "decoded").select(
        "fruit_id", **{f"{c}_plain": c for c in ("body_voxels", "length", "width")}
    )
    return table.join(plain, on="fruit_id", how="inner", validate="m:1").with_columns(
        volume_change=pl.col("body_voxels") / pl.col("body_voxels_plain") - 1,
        length_change=pl.col("length") - pl.col("length_plain"),
        width_change=pl.col("width") - pl.col("width_plain"),
    )


def main(argv: list[str] | None = None) -> None:
    from pearlatent.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config()
    run = args.run
    plan = pl.read_parquet(run / "plan.parquet")
    scores = pl.read_parquet(run / "scores.parquet")
    print(
        f"{plan.height} volumes in the plan, {scores['fruit_id'].n_unique()} pears scored"
    )

    parts = [paired_flips(scores, w) for w in (90, 180, 270, 360)]
    parts = [p for p in parts if p.height]
    print(
        "\n1. Flips, pattern (wedge) against w (normal), same pears; primary: healthy, 360, med3d and resnet"
    )
    if parts:
        flips = pl.concat(parts, how="diagonal_relaxed")
        flips.write_parquet(run / "compare_flips.parquet")
        with pl.Config(
            tbl_rows=40, tbl_cols=20, float_precision=2, tbl_width_chars=200
        ):
            print(
                flips.sort("group", "judge", "width", descending=[True, False, False])
            )
    else:
        print("no pears with both versions in this run")

    near = plausibility(cfg, run, plan)
    near.write_parquet(run / "compare_plausibility.parquet")
    distances = pl.concat(
        [paired_distance(near, c) for c in ("distance_latent", "distance_decoded")]
    )
    with pl.Config(tbl_cols=20, float_precision=3, tbl_width_chars=200):
        print(
            "\n2. Distance to the real pears of the target grade (lower = closer), 360 degrees"
        )
        print(distances)

    body = body_table(run, plan)
    body.write_parquet(run / "compare_body.parquet")
    summary = (
        body.filter(pl.col("step") != "decoded")
        .group_by("group", "step", maintain_order=True)
        .agg(
            n=pl.len(),
            volume_change_mean=pl.col("volume_change").mean(),
            volume_change_max=pl.col("volume_change").abs().max(),
            length_change_mean=pl.col("length_change").mean(),
            length_changed=(pl.col("length_change") != 0).mean(),
            width_change_mean=pl.col("width_change").mean(),
        )
        .sort("group", "step")
    )
    with pl.Config(tbl_rows=40, tbl_cols=20, float_precision=3, tbl_width_chars=200):
        print(
            "\n3. Body of the decoded CT against the unedited decode (volume as a fraction, length and width in voxels)"
        )
        print(summary)
    print(f"wrote compare_*.parquet in {run}")


if __name__ == "__main__":
    main()
