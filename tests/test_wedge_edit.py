import numpy as np
import pytest

from pearlatent.wedge_edit import (
    MAX_STRETCH,
    N_RINGS,
    RingModel,
    along_weights_to_score,
    fit_ring_model,
    move_to_score,
    only_in_wedge,
    ring_features,
    ring_of_cell,
    shift_to_score,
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


def test_browning_lowers_the_mean_makes_rings_uneven_and_reaches_the_score():
    body, latent, model = _body(), _latent(), _model()
    edited = move_to_score(latent, body, model, model.score_bad)
    assert model.score_latent(edited, body) == pytest.approx(0.9, abs=0.02)
    before, after = ring_features(latent, body), ring_features(edited, body)
    assert (after[40:80] < before[40:80]).all()
    assert (
        after[N_RINGS + 40 : N_RINGS + 80] > before[N_RINGS + 40 : N_RINGS + 80]
    ).all()
    assert (edited[~body] == latent[~body]).all()


def test_healing_is_the_opposite_of_browning():
    body, latent, model = _body(), _latent(), _model()
    start = model.score_latent(latent, body)
    browned = move_to_score(latent, body, model, model.score_bad)
    back = move_to_score(browned, body, model, start)
    np.testing.assert_allclose(back, latent, atol=0.05)


def test_rings_the_model_does_not_use_stay():
    body, latent, model = _body(), _latent(), _model()
    edited = move_to_score(latent, body, model, model.score_bad)
    ring = ring_of_cell(body)
    unused = (ring >= 80) | ((ring >= 0) & (ring < 40))
    np.testing.assert_allclose(edited[unused], latent[unused], atol=1e-9)


def test_an_almost_even_ring_is_not_stretched_without_limit():
    body, model = _body(), _model()
    nearly_even = 1e-3 * _latent()
    edited = move_to_score(nearly_even, body, model, model.score_bad)
    ring = ring_of_cell(body)
    for r in (45, 60):
        assert (
            edited[ring == r].std()
            <= MAX_STRETCH * nearly_even[ring == r].std() + 1e-12
        )


def test_cells_outside_the_wedge_keep_their_value_and_inside_get_the_full_change():
    body, latent, model = _body(), _latent(), _model()
    edited = move_to_score(latent, body, model, model.score_bad)
    selected = wedge(body, 20.0, 90)
    part = only_in_wedge(latent, edited, selected)
    assert (part[~selected] == latent[~selected]).all()
    assert (part[selected] == edited[selected]).all()


def test_browning_one_side_of_an_even_ring_raises_its_sd():
    body, model = _body(), _model()
    even = np.ones((32, 32, 32))
    edited = move_to_score(even, body, model, model.score_bad)
    part = only_in_wedge(even, edited, wedge(body, 0.0, 90))
    ring = ring_of_cell(body)
    used = [r for r in range(40, 80) if (ring == r).sum() >= 8]
    assert ring_features(even, body)[N_RINGS:][used].max() == pytest.approx(0, abs=1e-4)
    assert ring_features(part, body)[N_RINGS:][used].min() > 0.01


def test_wrong_rings_changes_as_much_but_not_the_same_rings():
    body, latent, model = _body(), _latent(), _model()
    edited = move_to_score(latent, body, model, 0.9)
    control = wrong_rings(latent, body, model, 0.9, seed=1)
    assert np.linalg.norm(control - latent) == pytest.approx(
        np.linalg.norm(edited - latent)
    )
    assert not np.allclose(control, edited)
    assert (control[~body] == latent[~body]).all()
    assert (control == wrong_rings(latent, body, model, 0.9, seed=1)).all()


def test_worst_quarter_is_the_browned_side():
    body, model = _body(), _model()
    healthy = np.zeros((32, 32, 32))
    browned = np.where(wedge(body, 120.0, 90), -2.0, healthy)
    healed = move_to_score(browned, body, model, model.score_healthy)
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


def test_shifting_only_reaches_the_score_and_keeps_every_ring_sd():
    body, latent, model = _body(), _latent(), _model()
    edited = shift_to_score(latent, body, model, 0.9)
    assert model.score_latent(edited, body) == pytest.approx(0.9, abs=1e-4)
    before, after = ring_features(latent, body), ring_features(edited, body)
    np.testing.assert_allclose(before[N_RINGS:], after[N_RINGS:], atol=1e-5)


def _model_with_own_pattern():
    """Same weights as `_model`, but a pattern that points elsewhere (still pattern · w = 1)."""
    base = _model()
    pattern = np.zeros(2 * N_RINGS)
    pattern[20:60] = -1.0  # half overlapping the rings that carry weight
    pattern = pattern / (pattern @ base.weights)
    return RingModel(**{**base.__dict__, "pattern": pattern})


def test_moving_along_the_weights_reaches_the_score_in_the_direction_of_w():
    body, latent, model = _body(), _latent(), _model_with_own_pattern()
    edited = along_weights_to_score(latent, body, model, 0.9)
    assert model.score_latent(edited, body) == pytest.approx(0.9, abs=0.02)
    change = ring_features(edited, body) - ring_features(latent, body)

    def cosine(a, b):
        return a @ b / np.linalg.norm(a) / np.linalg.norm(b)

    assert cosine(change, model.weights) > 0.95
    along_pattern = ring_features(move_to_score(latent, body, model, 0.9), body)
    assert cosine(along_pattern - ring_features(latent, body), model.weights) < 0.9
