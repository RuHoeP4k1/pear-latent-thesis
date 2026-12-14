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


def test_at_most_two_per_group_and_box_without_cavity():
    fruit = _fruit()
    chosen = choose_pears(fruit)
    assert chosen.height == 12
    assert chosen.equals(choose_pears(fruit.reverse()))  # row order does not matter
    joined = chosen.join(fruit, on="fruit_id")
    assert (joined["cavity"] == 0).all()
    assert joined.filter(pl.col("group") == "healthy")["defective"].max() == 0


@pytest.mark.parametrize("group", ["healthy", "bad"])
def test_five_volumes_per_pear_and_the_first_is_unchanged(group):
    latent, body = np.random.default_rng(0).normal(-1, 1, (32, 32, 32)), _body()
    edits = edits_of_one_pear(latent, body, _model(), group, "2526_A01")
    assert [e["step"] for e in edits] == [
        "decoded",
        "wedge_90",
        "wedge_180",
        "wedge_360",
        "control",
    ]
    np.testing.assert_allclose(edits[0]["latent"], latent, atol=1e-6)
    changed = [(np.abs(e["latent"] - latent) > 1e-5) for e in edits]
    assert changed[1].sum() < changed[2].sum() < changed[3].sum()
    assert not any(c[~body].any() for c in changed)
    again = edits_of_one_pear(latent, body, _model(), group, "2526_A01")
    assert all(
        (a["latent"] == b["latent"]).all() for a, b in zip(edits, again, strict=True)
    )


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


def test_pilot_adds_the_variants_for_healthy_pears_only():
    latent, body = np.random.default_rng(0).normal(-1, 1, (32, 32, 32)), _body()
    healthy = edits_of_one_pear(latent, body, _model(), "healthy", "2526_A01", True)
    assert [e["step"] for e in healthy][5:] == ["shift_90", "shift_360", "strong_90"]
    assert len(edits_of_one_pear(latent, body, _model(), "bad", "2526_A01", True)) == 5


def test_ring_agreement_reads_direction_and_size():
    from pearlatent.wedge_pilot_check import ring_agreement

    real = np.random.default_rng(0).normal(0, 1, 2 * N_RINGS)
    half = ring_agreement(0.5 * real, real)
    assert half["means: same rings"] == pytest.approx(1)
    assert half["unevenness: size"] == pytest.approx(0.5)
    assert ring_agreement(-real, real)["means: same rings"] == pytest.approx(-1)
