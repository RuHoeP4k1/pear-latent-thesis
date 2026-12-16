import numpy as np
import polars as pl
import pytest

from pearlatent.wedge_edit import N_RINGS, RingModel
from pearlatent.wedge_edit_run import (
    against_decoded,
    assert_held_out,
    choose_pears,
    ct_change,
    decode_rows,
    edits_of_one_pear,
    load_models,
    save_models,
    summarise,
    volume_file,
)


def _body():
    gx, gy, gz = np.meshgrid(*[np.arange(32)] * 3, indexing="ij")
    return (np.hypot(gx - 15.5, gy - 15.5) <= 8) & (gz >= 4) & (gz < 28)


def _model():
    weights = np.zeros(2 * N_RINGS)
    weights[40:80] = -0.02
    return RingModel(
        weights=weights,
        intercept=0.1,
        pattern=weights / (weights @ weights),
        healthy_mean=np.zeros(N_RINGS),
        healthy_sd=np.full(N_RINGS, 0.5),
        score_healthy=0.1,
        score_bad=0.9,
    )


def _fruit():
    rows = []
    for box in "ABC":
        for k in range(8):
            browning = 3 if k < 4 else 0
            cavity = 2 if k == 0 else 0
            rows.append(
                {
                    "fruit_id": f"2526_{box}{k:02d}",
                    "box": f"2526_{box}",
                    "browning": browning,
                    "cavity": cavity,
                    "defective": max(browning, cavity),
                }
            )
    return pl.DataFrame(rows)


def test_all_healthy_and_all_cavity_free_bad_pears_are_chosen():
    fruit = _fruit()
    chosen = choose_pears(fruit)
    # Per box: 4 healthy, 3 bad without cavity, 1 bad with cavity (left out).
    assert chosen.height == 3 * (4 + 3)
    assert chosen.equals(choose_pears(fruit.reverse()))  # row order does not matter
    joined = chosen.join(fruit, on="fruit_id")
    assert (joined["cavity"] == 0).all()
    assert joined.filter(pl.col("group") == "healthy")["defective"].max() == 0
    assert joined.filter(pl.col("group") == "bad")["browning"].min() >= 2


@pytest.mark.parametrize("group", ["healthy", "bad"])
def test_fourteen_volumes_per_pear_and_the_first_is_unchanged(group):
    latent, body = np.random.default_rng(0).normal(-1, 1, (32, 32, 32)), _body()
    edits = edits_of_one_pear(latent, body, _model(), group, "2526_A01")
    widths = (90, 180, 270, 360)
    assert [e["step"] for e in edits] == [
        "decoded",
        *[f"wedge_{w}" for w in widths],
        *[f"shift_{w}" for w in widths],
        *[f"normal_{w}" for w in widths],
        "control",
    ]
    np.testing.assert_allclose(edits[0]["latent"], latent, atol=1e-6)
    changed = {e["step"]: np.abs(e["latent"] - latent) > 1e-5 for e in edits}
    for version in ("wedge", "shift", "normal"):
        sizes = [changed[f"{version}_{w}"].sum() for w in widths]
        assert sizes == sorted(sizes) and len(set(sizes)) == 4
    assert not any(c[~body].any() for c in changed.values())
    again = edits_of_one_pear(latent, body, _model(), group, "2526_A01")
    assert all(
        (a["latent"] == b["latent"]).all() for a, b in zip(edits, again, strict=True)
    )


@pytest.mark.parametrize("group", ["healthy", "bad"])
def test_shift_and_stretch_use_the_same_wedge_and_shift_keeps_the_unevenness(group):
    from pearlatent.wedge_edit import ring_features

    latent, body = np.random.default_rng(1).normal(-1, 1, (32, 32, 32)), _body()
    model = _model()
    edits = {
        e["step"]: e for e in edits_of_one_pear(latent, body, model, group, "2526_B07")
    }
    for w in (90, 180, 270, 360):
        for other in ("shift", "normal"):
            assert edits[f"{other}_{w}"]["centre"] == edits[f"wedge_{w}"]["centre"]
            assert edits[f"{other}_{w}"]["width"] == edits[f"wedge_{w}"]["width"] == w
    # At 360 degrees both versions reach the same target score; only the shift keeps every ring SD.
    target = model.score_bad if group == "healthy" else model.score_healthy
    for version in ("wedge", "shift", "normal"):
        score = model.score_latent(
            edits[f"{version}_360"]["latent"].astype(float), body
        )
        assert score == pytest.approx(target, abs=1e-3)
    sd = slice(N_RINGS, None)
    shifted = ring_features(edits["shift_360"]["latent"].astype(float), body)
    np.testing.assert_allclose(shifted[sd], ring_features(latent, body)[sd], atol=1e-4)


def test_a_box_on_both_sides_of_a_fit_raises():
    with pytest.raises(AssertionError):
        assert_held_out(
            pl.DataFrame({"box": ["A", "A", "B"]}), np.array([True, False, True])
        )


def test_models_come_back_the_same(tmp_path):
    save_models(tmp_path / "m.npz", {1: _model(), 4: _model()})
    back = load_models(tmp_path / "m.npz")
    assert sorted(back) == [1, 4]
    assert back[4].score_bad == 0.9
    assert (back[1].weights == _model().weights).all()


class _FakeVae:
    """Decoder that repeats every cell 4 times; encoder that averages the blocks again."""

    def __init__(self):
        self.decoded = 0

    def decode(self, z):
        self.decoded += 1
        return z.repeat_interleave(4, 2).repeat_interleave(4, 3).repeat_interleave(4, 4)

    def encoder(self, x):
        import torch

        return torch.nn.functional.avg_pool3d(x, 4), None


def test_decoding_continues_where_it_stopped(tmp_path):
    latents = np.random.default_rng(1).uniform(0, 1, (3, 32, 32, 32)).astype(np.float32)
    np.save(tmp_path / "latents.npy", latents)
    vae = _FakeVae()
    assert decode_rows(tmp_path, vae, "cpu", limit=1) == 1
    assert decode_rows(tmp_path, vae, "cpu") == 2
    assert vae.decoded == 3
    with np.load(volume_file(tmp_path, 2)) as saved:
        assert saved["volume"].shape == (128, 128, 128)
        np.testing.assert_allclose(
            saved["volume"][::4, ::4, ::4], latents[2], atol=1e-3
        )
    assert not list((tmp_path / "volumes").glob("*.part*"))


def test_ct_change_sees_the_changed_side_only():
    from pearlatent.wedge_edit import wedge

    body = _body()
    plain = np.zeros((128, 128, 128), dtype=np.float32)
    changed = wedge(body, 30, 90).repeat(4, 0).repeat(4, 1).repeat(4, 2)
    out = ct_change(plain, np.where(changed, -0.2, 0), body, 30, 90)
    assert out["signed_inside"] == pytest.approx(-0.2)
    assert out["absolute_opposite"] == 0
    assert ct_change(plain, plain, body, 30, 360)["absolute_opposite"] is None


def test_flips_count_only_pears_that_started_on_the_right_side():
    rows = []
    for box, start, end in (("A", 0.1, 0.8), ("B", 0.2, 0.3), ("C", 0.7, 0.9)):
        for step, value in (("real_ct", 0.0), ("decoded", start), ("wedge_90", end)):
            rows.append(
                {
                    "fruit_id": f"2526_{box}01",
                    "box": box,
                    "group": "healthy",
                    "step": step,
                    "width": 90 if step == "wedge_90" else 0,
                    "judge": "med3d",
                    "score": value,
                    "cutoff": 0.5,
                }
            )
    scores = pl.DataFrame(rows)
    assert against_decoded(scores).height == 3
    row = summarise(scores).row(0, named=True)
    assert (row["n"], row["n_started_right"]) == (3, 2)
    assert row["share_flipped"] == pytest.approx(0.5)
    assert row["mean_change"] == pytest.approx((0.7 + 0.1 + 0.2) / 3)
    assert row["flipped_low"] is None and row["change_low"] is not None


def test_ring_agreement_reads_direction_and_size():
    from pearlatent.wedge_pilot_check import ring_agreement

    real = np.random.default_rng(0).normal(0, 1, 2 * N_RINGS)
    half = ring_agreement(0.5 * real, real)
    assert half["means: same rings"] == pytest.approx(1)
    assert half["unevenness: size"] == pytest.approx(0.5)
    assert ring_agreement(-real, real)["means: same rings"] == pytest.approx(-1)
