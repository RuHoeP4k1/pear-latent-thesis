"""Checks on the modelling choices behind the final rows (audit of 14 December 2026).

Why: before the test boxes are opened, every choice a reader can question is tested once on the
open boxes. This module holds the functions; `pearlatent.audit_run` runs them and saves the
predictions; notebook 26 shows them.

1. `compare_classifiers`: would another model than PLS-DA do better? PLS, ridge regression,
   logistic regression and a support vector machine, all with their settings chosen inside the
   training boxes (nested), so no model sees the boxes it is scored on. The nested PLS also
   answers how much the choice of the LVs by eye flatters the score.
2. `removed_direction`: four ways to fit the direction that EPO removes.
3. `shuffle_within_boxes`: labels shuffled inside every box, for the check that no information
   leaks from the labels into the predictions.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from pearlatent.epo import fit_stretch_direction, remove_directions
from pearlatent.plsda import predict_each_h
from pearlatent.splits import assert_no_group_leakage

# The settings each model may choose from, fixed before the saved run (14 December 2026).
PLS_LVS = 10  # 1 to 10 latent variables
RIDGE_PENALTIES = (
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
)  # times the mean squared length of a fruit
LOGISTIC_C = (0.1, 1.0, 10.0, 100.0)  # divided by the same length
SVM_SETTINGS = [(c, g) for c in (0.1, 1.0, 10.0, 100.0) for g in (0.1, 1.0)]
N_INNER = 3  # inner folds of 3 of the 9 training boxes
EPO_VARIANTS = ("healthy", "all", "all_with_grade", "healthy_stretch_only")


def training_coordinates(
    x_train: np.ndarray, x_new: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The fruit in the axes spanned by the centred training fruit.

    In: features of the training and of new fruit. Out: both, as (fruit, at most n_train − 1)
    numbers. For PLS, ridge and logistic regression nothing is lost: their weight vector is a
    combination of the training fruit, so the part of a new fruit outside these axes never
    reaches the prediction. Why: 32,768 cells become about 235 numbers.
    """
    mean = x_train.mean(axis=0)
    centred = x_train - mean
    values, vectors = np.linalg.eigh(centred @ centred.T)
    keep = values > values.max() * 1e-10
    lengths = np.sqrt(values[keep])
    axes = vectors[:, keep]
    return axes * lengths, (x_new - mean) @ centred.T @ axes / lengths


def squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every row of `a` and every row of `b`."""
    squares = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None] - 2 * a @ b.T
    return np.maximum(squares, 0.0)


def predictions_per_setting(
    x_train: np.ndarray, y_train: np.ndarray, x_new: np.ndarray
) -> dict[str, np.ndarray]:
    """Predictions for new fruit of every model at every setting.

    Out: model name -> array (new fruit, settings), settings in the order of the constants above.
    """
    train, new = training_coordinates(x_train, x_new)
    size = (train**2).sum(axis=1).mean()  # mean squared length of a centred fruit
    out = {}

    pls = PLSRegression(n_components=PLS_LVS, scale=False).fit(
        train, y_train.astype(float)
    )
    out["PLS"] = predict_each_h(pls, new)

    kernel, share = train @ train.T, y_train.mean()
    out["ridge"] = np.column_stack(
        [
            share
            + new
            @ train.T
            @ np.linalg.solve(
                kernel + penalty * size * np.eye(len(kernel)), y_train - share
            )
            for penalty in RIDGE_PENALTIES
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence messages at the weakest penalties
        out["logistic"] = np.column_stack(
            [
                LogisticRegression(C=c / size, max_iter=2000)
                .fit(train, y_train)
                .decision_function(new)
                for c in LOGISTIC_C
            ]
        )
    # Radial basis function kernel exp(−g · distance² / median distance²); the distances need
    # the full features, because the part of a new fruit outside the training axes counts.
    between = squared_distances(x_train, x_train)
    to_new = squared_distances(x_new, x_train)
    median = np.median(between[between > 0])
    out["SVM"] = np.column_stack(
        [
            SVC(kernel="precomputed", C=c)
            .fit(np.exp(-g * between / median), y_train)
            .decision_function(np.exp(-g * to_new / median))
            for c, g in SVM_SETTINGS
        ]
    )
    return out


def best_setting(model: str, predictions: np.ndarray, y: np.ndarray) -> int:
    """Column of the best setting: lowest squared error for PLS and ridge (they predict 0/1),
    highest AUC for logistic regression and SVM (their output is not on the 0/1 scale)."""
    if model in ("PLS", "ridge"):
        return int(np.argmin(((predictions - y[:, None]) ** 2).mean(axis=0)))
    return int(np.argmax([roc_auc_score(y, column) for column in predictions.T]))


def compare_classifiers(
    x: np.ndarray,
    y: np.ndarray,
    boxes: np.ndarray,
    folds: pl.DataFrame,
    scale: bool,
    epo_stretch: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    seed: int = 369,
) -> tuple[dict[str, np.ndarray], pl.DataFrame]:
    """Out-of-fold predictions of four models, settings chosen inside the training boxes.

    In: as `pearlatent.plsda.cross_validated_predictions`. For every repeat and fold: scaling and
    EPO fitted on the 9 training boxes; those 9 boxes split in 3 inner folds of 3 boxes; every
    setting scored on the inner folds; the best one refitted on the 9 boxes and used for the 3
    held-out boxes. The inner folds reuse the scaling and EPO of the 9 training boxes: the held-out
    boxes stay unseen, only the inner score is slightly optimistic.
    Out: model -> (repeats, fruit), and a table (repeat, fold, model, setting) of the choices.
    """
    boxes, rng = np.asarray(boxes), np.random.default_rng(seed)
    repeats = sorted(folds["repeat"].unique().to_list())
    out: dict[str, np.ndarray] = {}
    choices = []
    for r, repeat in enumerate(repeats):
        part = folds.filter(pl.col("repeat") == repeat)
        fold_of_box = dict(zip(part["box"], part["fold"], strict=True))
        fold_of_fruit = np.array([fold_of_box[b] for b in boxes])
        for fold in sorted(set(fold_of_fruit)):
            test = fold_of_fruit == fold
            train = ~test
            sides = pl.DataFrame(
                {"box": boxes, "side": np.where(test, "test", "train")}
            )
            assert_no_group_leakage(sides, "box", "side")
            x_train, x_test, y_train = x[train], x[test], y[train]
            if epo_stretch is not None:
                healthy, stretch, volume = epo_stretch
                direction = fit_stretch_direction(
                    x_train, healthy[train], stretch[train], volume[train]
                )
                x_train = remove_directions(x_train, direction)
                x_test = remove_directions(x_test, direction)
            if scale:
                mean, sd = x_train.mean(axis=0), x_train.std(axis=0)
                x_train, x_test = (x_train - mean) / sd, (x_test - mean) / sd

            train_boxes = boxes[train]
            order = rng.permutation(np.unique(train_boxes))
            inner: dict[str, np.ndarray] = {}
            for i in range(N_INNER):
                held = np.isin(train_boxes, order[i::N_INNER])
                scored = predictions_per_setting(
                    x_train[~held], y_train[~held], x_train[held]
                )
                for model, values in scored.items():
                    empty = np.full((len(y_train), values.shape[1]), np.nan)
                    inner.setdefault(model, empty)[held] = values
            final = predictions_per_setting(x_train, y_train, x_test)
            for model, values in final.items():
                setting = best_setting(model, inner[model], y_train)
                empty = np.full((len(repeats), len(y)), np.nan)
                out.setdefault(model, empty)[r, test] = values[:, setting]
                choices.append((repeat, fold, model, setting))
    if any(np.isnan(p).any() for p in out.values()):
        raise AssertionError("some fruit were not predicted in some repeat")
    schema = ["repeat", "fold", "model", "setting"]
    return out, pl.DataFrame(choices, schema=schema, orient="row")


def removed_direction(
    variant: str,
    x: np.ndarray,
    grade: np.ndarray,
    stretch: np.ndarray,
    volume: np.ndarray,
) -> np.ndarray:
    """The stretch direction fitted in one of four ways; a (features, 1) unit column.

    - `healthy`: the rule in use, healthy fruit, at equal real volume (`fit_stretch_direction`);
    - `all`: all fruit, at equal real volume; uses no label at all (charter rule 9);
    - `all_with_grade`: all fruit, at equal real volume and equal grade;
    - `healthy_stretch_only`: healthy fruit, real volume not held equal.
    """
    grade = np.asarray(grade)
    if variant == "healthy":
        return fit_stretch_direction(x, grade == 0, stretch, volume)
    if variant == "all":
        return fit_stretch_direction(x, np.ones(len(x), dtype=bool), stretch, volume)
    if variant not in EPO_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known: {EPO_VARIANTS}")

    use = grade == 0 if variant == "healthy_stretch_only" else np.ones(len(x), bool)
    columns = [np.ones(use.sum()), (stretch[use] - stretch[use].mean()) / stretch.std()]
    if variant == "all_with_grade":
        columns.append((volume - volume.mean()) / volume.std())
        columns += [(grade == g).astype(float) for g in (1, 2, 3)]
    coefficients, *_ = np.linalg.lstsq(np.column_stack(columns), x[use], rcond=None)
    return (coefficients[1] / np.linalg.norm(coefficients[1]))[:, None]


def predictions_with_direction(
    variant: str,
    x: np.ndarray,
    y: np.ndarray,
    grade: np.ndarray,
    stretch: np.ndarray,
    volume: np.ndarray,
    boxes: np.ndarray,
    folds: pl.DataFrame,
    n_lv: int,
) -> np.ndarray:
    """Out-of-fold PLS-DA predictions (repeats, fruit) with EPO fitted as `variant`."""
    repeats = sorted(folds["repeat"].unique().to_list())
    out = np.full((len(repeats), len(y)), np.nan)
    for r, repeat in enumerate(repeats):
        part = folds.filter(pl.col("repeat") == repeat)
        fold_of_box = dict(zip(part["box"], part["fold"], strict=True))
        fold_of_fruit = np.array([fold_of_box[b] for b in boxes])
        for fold in sorted(set(fold_of_fruit)):
            test = fold_of_fruit == fold
            train = ~test
            direction = removed_direction(
                variant, x[train], grade[train], stretch[train], volume[train]
            )
            model = PLSRegression(n_components=n_lv, scale=False)
            model.fit(remove_directions(x[train], direction), y[train].astype(float))
            out[r, test] = model.predict(remove_directions(x[test], direction)).ravel()
    return out


def shuffle_within_boxes(
    y: np.ndarray, boxes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """The labels in random order inside every box, so every box keeps its share of bad fruit."""
    shuffled = np.array(y, copy=True)
    for box in np.unique(boxes):
        members = np.flatnonzero(boxes == box)
        shuffled[members] = rng.permutation(shuffled[members])
    return shuffled
