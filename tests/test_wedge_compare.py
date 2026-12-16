"""Tests for pearlatent.wedge_compare (section 13 of docs/methods_counterfactuals.md)."""

import numpy as np
import polars as pl

from pearlatent.wedge_compare import (
    body_size,
    paired_flips,
    profile_distance,
    reference_profile,
    ring_profile,
    version_of,
)


def _scores() -> pl.DataFrame:
    """6 healthy pears in 3 boxes, one judge with cut-off 0.5; pattern flips 4, w flips 2, one starts wrong."""
    rows = []
    for k in range(6):
        fid, box = f"p{k}", f"b{k // 2}"
        start = (
            0.9 if k == 5 else 0.1
        )  # p5 is already called bad unedited: does not count
        base = {
            "fruit_id": fid,
            "box": box,
            "group": "healthy",
            "judge": "j",
            "cutoff": 0.5,
            "browning": 0,
            "outer_fold": 1,
        }
        rows.append(base | {"step": "decoded", "width": 0, "score": start})
        rows.append(
            base | {"step": "wedge_360", "width": 360, "score": 0.8 if k < 4 else 0.2}
        )
        rows.append(
            base
            | {"step": "normal_360", "width": 360, "score": 0.8 if k in (0, 4) else 0.2}
        )
    return pl.DataFrame(rows)


def test_paired_flips_counts_only_pears_that_started_on_the_right_side():
    out = paired_flips(_scores(), 360).row(0, named=True)
    assert out["n"] == 5
    # p0: both; p1, p2, p3: only pattern; p4: only w
    assert (out["both"], out["only_wedge"], out["only_normal"], out["neither"]) == (
        1,
        3,
        1,
        0,
    )
    assert np.isclose(out["share_wedge"], 4 / 5) and np.isclose(
        out["share_normal"], 2 / 5
    )
    assert np.isclose(out["difference"], 2 / 5)
    assert out["low"] is not None and out["low"] <= out["difference"] <= out["high"]


def _pear_body() -> np.ndarray:
    """A cylinder along the third axis, radius 10 cells, 24 slices: enough cells for every inner ring."""
    x, y, z = np.meshgrid(*(np.arange(32),) * 3, indexing="ij")
    return ((x - 15.5) ** 2 + (y - 15.5) ** 2 <= 100) & (z >= 4) & (z < 28)


def test_ring_profile_leaves_out_outer_radii_and_small_rings():
    body = _pear_body()
    profile = ring_profile(np.random.default_rng(0).normal(size=(32, 32, 32)), body)
    assert profile.shape == (160, 7)
    radius = np.arange(160) % 8
    assert np.isnan(profile[radius >= 6]).all()
    assert np.isfinite(profile[radius < 6]).any(axis=1).sum() > 0
    filled = np.isfinite(profile[:, 0])
    assert (np.diff(profile[filled], axis=1) >= 0).all()  # percentiles increase


def test_profile_distance_is_zero_for_the_same_pear_and_grows_with_a_shift():
    body = _pear_body()
    latent = np.random.default_rng(1).normal(size=(32, 32, 32))
    reference = reference_profile(np.stack([ring_profile(latent, body)] * 12))
    assert np.isclose(profile_distance(ring_profile(latent, body), reference), 0.0)
    # every cell + 0.5 moves every percentile by 0.5, so the root mean square difference is 0.5
    assert np.isclose(
        profile_distance(ring_profile(latent + 0.5, body), reference), 0.5
    )


def test_reference_needs_enough_pears_per_ring():
    body = _pear_body()
    profile = ring_profile(np.zeros((32, 32, 32)), body)
    assert np.isnan(reference_profile(np.stack([profile] * 9))).all()
    assert np.isfinite(reference_profile(np.stack([profile] * 10))).any()


def test_body_size_counts_a_cavity_as_body():
    volume = np.zeros((128, 128, 128), dtype=np.float32)
    volume[40:80, 30:90, 20:100] = 1.0
    hollow = volume.copy()
    hollow[55:65, 50:70, 50:70] = 0.0  # an internal cavity
    full, with_hole = body_size(volume), body_size(hollow)
    assert full == {"body_voxels": 40 * 60 * 80, "length": 80, "width": 60}
    assert with_hole == full


def test_version_names():
    assert version_of("wedge_360") == "pattern"
    assert version_of("normal_90") == "w"
    assert version_of("shift_180") == "shift"
    assert version_of("control") is None


def test_longitudinal_cut_puts_the_wedge_side_on_the_right():
    from pearlatent.wedge_compare import longitudinal_cut

    volume = np.zeros((128, 128, 128), dtype=np.float32)
    volume[34:94, 34:94, 10:110] = 1.0  # a block of fruit centred at 63.5
    volume[70:94, 34:94, 10:110] = (
        0.5  # its side towards the first array axis is darker
    )
    cut = longitudinal_cut(volume, 0.0)  # angle 0 = along the first array axis
    assert cut.shape == (128, 128)
    middle = cut[60]
    # column 85 = 21 voxels to the right of the axis (first axis 84.5), column 40 = 24 to the left
    assert middle[85] == 0.5 and middle[40] == 1.0  # right half darker, left half not
    turned = longitudinal_cut(volume, 180.0)
    assert turned[60][40] == 0.5 and turned[60][85] == 1.0
