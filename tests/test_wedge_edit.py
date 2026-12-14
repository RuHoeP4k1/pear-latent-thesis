import numpy as np
import pytest

from pearlatent.wedge_edit import (
    N_RINGS,
    RingModel,
    fit_ring_model,
    heal,
    only_in_wedge,
    ring_features,
    ring_of_cell,
    shift_to_bad,
    wedge,
    worst_and_best_quarter,
    wrong_rings,
)


def _body():
    """An upright cylinder of radius 8 cells over slices 4 to 27."""
    gx, gy, gz = np.meshgrid(*[np.arange(32)] * 3, indexing="ij")
    return (np.hypot(gx - 15.5, gy - 15.5) <= 8) & (gz >= 4) & (gz < 28)


def _latent(seed=0):
    return np.random.default_rng(seed).normal(0, 1, (32, 32, 32))


def _model():
    """Rings 40 to 79 matter: a lower mean and a higher SD raise the score."""
    weights = np.zeros(2 * N_RINGS)
    weights[40:80] = -0.02
    weights[N_RINGS + 40 : N_RINGS + 80] = 0.01
    pattern = weights / (weights @ weights)
    return RingModel(
        weights=weights,
        intercept=0.1,
        pattern=pattern,
        healthy_mean=np.zeros(N_RINGS),
        healthy_sd=np.full(N_RINGS, 0.5),
        score_healthy=0.1,
        score_bad=0.9,
    )


def test_wedges_are_nested_and_have_the_asked_share_of_cells():
    body = _body()
    quarter, half = wedge(body, 350.0, 90), wedge(body, 350.0, 180)
    assert (quarter & ~half).sum() == 0
    assert quarter.sum() / body.sum() == pytest.approx(0.25, abs=0.03)
    assert half.sum() / body.sum() == pytest.approx(0.5, abs=0.03)
    assert (wedge(body, 350.0, 360) == body).all()
    # Four quarters cover the body exactly once.
    cover = sum(wedge(body, c, 90).astype(int) for c in (0, 90, 180, 270))
    assert (cover == body).all()


def test_full_shift_reaches_the_score_of_bad_pears_and_keeps_every_ring_sd():
    body, latent, model = _body(), _latent(), _model()
    edited = shift_to_bad(latent, body, model)
    assert model.score_latent(edited, body) == pytest.approx(0.9, abs=1e-5)
    before, after = ring_features(latent, body), ring_features(edited, body)
    np.testing.assert_allclose(before[N_RINGS:], after[N_RINGS:], atol=1e-5)
    assert (edited[~body] == latent[~body]).all()


def test_cells_outside_the_wedge_keep_their_value_and_inside_get_the_full_shift():
    body, latent, model = _body(), _latent(), _model()
    edited = shift_to_bad(latent, body, model)
    selected = wedge(body, 20.0, 90)
    part = only_in_wedge(latent, edited, selected)
    assert (part[~selected] == latent[~selected]).all()
    assert (part[selected] == edited[selected]).all()


def test_shifting_one_side_of_an_even_ring_raises_its_sd():
    body, model = _body(), _model()
    even = np.ones((32, 32, 32))
    part = only_in_wedge(even, shift_to_bad(even, body, model), wedge(body, 0.0, 90))
    # A ring that the model uses and that is filled in this body.
    ring = ring_of_cell(body)
    used = [r for r in range(40, 80) if (ring == r).sum() >= 8]
    sd = ring_features(part, body)[N_RINGS:]
    assert ring_features(even, body)[N_RINGS:][used].max() == pytest.approx(0, abs=1e-4)
    assert sd[used].min() > 0.01


def test_healing_to_the_average_gives_the_healthy_mean_and_never_a_larger_sd():
    body, latent, model = _body(), _latent(), _model()
    after = ring_features(heal(latent, body, model, "average"), body)
    before = ring_features(latent, body)
    ring = ring_of_cell(body)
    filled = np.unique(ring[ring >= 0])
    np.testing.assert_allclose(after[filled], 0.0, atol=1e-5)
    assert (after[N_RINGS:][filled] <= before[N_RINGS:][filled] + 1e-5).all()
    assert (after[N_RINGS:][filled] <= 0.5 + 1e-5).all()


def test_healing_along_the_pattern_leaves_rings_the_model_does_not_use():
    body, latent, model = _body(), _latent(), _model()
    healed = heal(latent, body, model, "pattern")
    unused = (ring_of_cell(body) >= 80) | (
        (ring_of_cell(body) >= 0) & (ring_of_cell(body) < 40)
    )
    np.testing.assert_allclose(healed[unused], latent[unused], atol=1e-9)


def test_wrong_rings_changes_as_much_but_not_the_same_rings():
    body, latent, model = _body(), _latent(), _model()
    edited = shift_to_bad(latent, body, model)
    control = wrong_rings(latent, edited, body, seed=1)
    assert np.linalg.norm(control - latent) == pytest.approx(
        np.linalg.norm(edited - latent)
    )
    assert not np.allclose(control, edited)
    assert (control[~body] == latent[~body]).all()
    assert (control == wrong_rings(latent, edited, body, seed=1)).all()


def test_worst_quarter_is_the_browned_side():
    body, model = _body(), _model()
    healthy = np.zeros((32, 32, 32))
    browned = np.where(wedge(body, 120.0, 90), -2.0, healthy)
    healed = heal(browned, body, model, "average")
    worst, best = worst_and_best_quarter(browned, healed, body, model)
    assert abs((worst - 120 + 180) % 360 - 180) <= 10
    assert abs((best - 120 + 180) % 360 - 180) >= 80


def test_fitted_model_scores_raw_features_and_pattern_raises_the_score_by_one():
    rng = np.random.default_rng(3)
    grade = np.repeat([0, 1, 2, 3], 20)
    x = rng.normal(0, 1, (80, 2 * N_RINGS))
    x[:, :20] -= grade[:, None]
    stretch, volume = rng.normal(0.6, 0.05, 80), rng.normal(160, 30, 80)
    model = fit_ring_model(x, (grade >= 2).astype(int), grade, stretch, volume)
    assert model.score_bad > model.score_healthy
    assert model.score(x[0] + model.pattern) - model.score(x[0]) == pytest.approx(1.0)
    assert model.pattern[:20].mean() < 0  # bad pears have lower means there
