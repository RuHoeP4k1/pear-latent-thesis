import numpy as np
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from pearlatent.audit import (
    compare_classifiers,
    predictions_with_direction,
    removed_direction,
    shuffle_within_boxes,
    training_coordinates,
)
from pearlatent.plsda import cross_validated_predictions


def _data(seed=0):
    """12 boxes of 12 fruit, 30 features; features 0 to 4 carry the label."""
    rng = np.random.default_rng(seed)
    boxes = np.repeat([f"b{k:02d}" for k in range(12)], 12)
    grade = rng.integers(0, 4, len(boxes))
    y = (grade >= 2).astype(int)
    x = rng.normal(size=(len(y), 30))
    x[:, :5] += 1.5 * y[:, None]
    names = np.unique(boxes)
    folds = pl.concat(
        [
            pl.DataFrame(
                {
                    "repeat": r,
                    "fold": np.arange(12) % 4 + 1,
                    "box": rng.permutation(names),
                }
            )
            for r in (1, 2)
        ]
    )
    stretch, volume = rng.normal(0.6, 0.1, len(y)), rng.normal(160, 30, len(y))
    return x, y, grade, boxes, folds, stretch, volume


def test_training_coordinates_keep_the_inner_products():
    x = np.random.default_rng(1).normal(size=(20, 200))
    train, new = training_coordinates(x[:15], x[15:])
    centred = x[:15] - x[:15].mean(axis=0)
    np.testing.assert_allclose(train @ train.T, centred @ centred.T, atol=1e-8)
    np.testing.assert_allclose(
        new @ train.T, (x[15:] - x[:15].mean(axis=0)) @ centred.T, atol=1e-8
    )


def test_every_model_finds_a_clear_signal_and_records_its_choice():
    x, y, _, boxes, folds, *_ = _data()
    out, choices = compare_classifiers(x, y, boxes, folds, scale=True)
    assert set(out) == {"PLS", "ridge", "logistic", "SVM"}
    for values in out.values():
        assert values.shape == (2, len(y))
        assert roc_auc_score(y, values.mean(axis=0)) > 0.9
    assert choices.height == 2 * 4 * 4


def test_healthy_variant_is_the_epo_of_the_saved_rows():
    x, y, grade, boxes, folds, stretch, volume = _data()
    ours = predictions_with_direction(
        "healthy", x, y, grade, stretch, volume, boxes, folds, n_lv=2
    )
    saved = cross_validated_predictions(
        x, y, boxes, folds, False, 2, epo_stretch=(grade == 0, stretch, volume)
    )
    np.testing.assert_allclose(ours, saved[:, :, 1], atol=1e-8)


@pytest.mark.parametrize("variant", ["all", "all_with_grade", "healthy_stretch_only"])
def test_other_variants_find_a_planted_stretch_pattern(variant):
    x, _, grade, _, _, stretch, volume = _data()
    pattern = np.zeros(30)
    pattern[10:20] = 1 / np.sqrt(10)
    x = x + 500 * (stretch - stretch.mean())[:, None] * pattern
    direction = removed_direction(variant, x, grade, stretch, volume)
    assert abs(direction[:, 0] @ pattern) > 0.99


def test_shuffling_keeps_the_share_of_every_box():
    _, y, _, boxes, *_ = _data()
    shuffled = shuffle_within_boxes(y, boxes, np.random.default_rng(0))
    assert (shuffled != y).any()
    for box in np.unique(boxes):
        assert shuffled[boxes == box].sum() == y[boxes == box].sum()
