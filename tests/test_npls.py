import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from pearlatent.npls import best_rank_one, fit_npls, outer_product
from pearlatent.plsda import cross_validated_predictions, predict_each_h


def _data(shape=(6, 5, 4), n=50, seed=0):
    """Noise plus one block of cells that follows y."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, *shape))
    y = rng.normal(size=n)
    x[(slice(None), *[slice(1, 3)] * len(shape))] += y.reshape(-1, *[1] * len(shape))
    return x.reshape(n, -1), y


def test_rank_one_recovers_a_true_rank_one_array():
    rng = np.random.default_rng(1)
    true = [v / np.linalg.norm(v) for v in (rng.normal(size=n) for n in (6, 5, 4))]
    found = best_rank_one(7.0 * outer_product(true))
    for a, b in zip(found, true, strict=True):
        assert abs(a @ b) == pytest.approx(1.0)


def test_one_way_is_ordinary_pls():
    x, y = _data(shape=(20,))
    ours = fit_npls(x, y, (20,), 4).predict_each_h(x)
    pls = PLSRegression(n_components=4, scale=False).fit(x, y)
    np.testing.assert_allclose(ours, predict_each_h(pls, x), atol=1e-8)


def test_deflating_x_changes_nothing():
    """The textbook algorithm (Bro 1996), with X deflated, gives the same fitted values."""
    shape = (6, 5, 4)
    x, y = _data(shape)
    model = fit_npls(x, y, shape, 4)
    x_left, y_centred = x - x.mean(axis=0), y - y.mean()
    left, scores = y_centred, []
    for a in range(4):
        template = outer_product(best_rank_one((left @ x_left).reshape(shape))).ravel()
        assert abs(template @ model.templates[:, a]) == pytest.approx(1.0, abs=1e-6)
        scores.append(x_left @ template)
        x_left = x_left - np.outer(scores[-1], template)
        t = np.column_stack(scores)
        fitted = t @ np.linalg.lstsq(t, y_centred, rcond=None)[0]
        left = y_centred - fitted
        np.testing.assert_allclose(
            model.predict_each_h(x)[:, a], fitted + y.mean(), atol=1e-5
        )


def test_regression_array_gives_the_prediction():
    x, y = _data()
    model = fit_npls(x, y, (6, 5, 4), 3)
    by_hand = y.mean() + (x - x.mean(axis=0)) @ model.regression_array(2)
    np.testing.assert_allclose(by_hand, model.predict_each_h(x)[:, 1])


def test_wrong_shape_is_refused():
    x, y = _data()
    with pytest.raises(ValueError, match="do not fold"):
        fit_npls(x, y, (6, 5, 5), 2)


def test_cross_validation_hook_matches_a_hand_made_fold_loop():
    import polars as pl

    x, y = _data(n=40)
    boxes = np.repeat(["A", "B", "C", "D"], 10)
    folds = pl.DataFrame(
        {"repeat": [1] * 4, "fold": [1, 1, 2, 2], "box": ["A", "B", "C", "D"]}
    )
    out = cross_validated_predictions(
        x, y, boxes, folds, scale=False, max_components=3, npls_shape=(6, 5, 4)
    )
    test = np.isin(boxes, ["A", "B"])
    by_hand = fit_npls(x[~test], y[~test], (6, 5, 4), 3).predict_each_h(x[test])
    np.testing.assert_allclose(out[0, test], by_hand)
    with pytest.raises(ValueError, match="centred only"):
        cross_validated_predictions(
            x, y, boxes, folds, scale=True, max_components=3, npls_shape=(6, 5, 4)
        )
