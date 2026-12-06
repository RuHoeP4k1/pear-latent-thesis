"""PLS-DA under design A (`docs/cv_explained.md`, sections 4 to 7).

Design A, in the order the functions are used:

1. `cross_validated_predictions`: for every repeat of the box cross-validation (the 20
   partitions of `derived/outer_folds_20/outer_folds.csv`) and every fold, fit PLS on the fruit
   of the other 9 boxes and predict the 3 held-out boxes with 1 to `max_components` latent
   variables. Every fruit is predicted once per repeat.
2. `mean_squared_errors`: per fruit and number of latent variables, the squared error averaged
   over the repeats. Its column sums are the mean PRESS curve.
3. The number of latent variables: chosen by Ruben by eye at the elbow of the mean RMSECV curve
   (2 November 2026; replaces the van der Voet test of `pearlatent.component_choice`).
4. `classification_scores` and `box_bootstrap_auc`: area under the ROC curve (AUC), recall per
   grade and precision at a cut-off, and the 95 % interval by a bootstrap over boxes.
5. `youden_cutoff`: the second cut-off reported beside 0.5 (Ruben, 2 November 2026), chosen on
   the out-of-fold predictions of the open boxes and applied unchanged to the test boxes.

PLS-DA here is PLS regression on the 0/1 label (scikit-learn `PLSRegression`, NIPALS). For one
response, the model with h latent variables is the first h latent variables of the model with
more: the components are found one after the other, and the rotation matrix W (PᵀW)⁻¹ has the
property that its first h columns equal the rotation of the h-component model (PᵀW is upper
triangular). So one fit with `max_components` gives the predictions for every h
(`predict_each_h`, checked against refitting in the tests).

Scaling (`scale`): decided by Ruben on 23 October 2026, centre only, no scaling to unit
variance (`scale=False`; CLAUDE.md section 7), because background cells hardly vary and
scaling would raise their noise to the weight of fruit cells. The argument still has no
default, so every call states it. The centring is computed by `PLSRegression` from the
training fruit only (charter rule 9).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score, roc_curve

from pearlatent.core_region import apply_fill, fit_fill
from pearlatent.epo import (
    fit_epo_directions,
    fit_stretch_direction,
    remove_directions,
)
from pearlatent.npls import fit_npls
from pearlatent.splits import assert_no_group_leakage

# Fixed in advance (`docs/cv_explained.md`, section 4).
MAX_COMPONENTS = 15
CUTOFF = 0.5
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 369


def predict_each_h(model: PLSRegression, x: np.ndarray) -> np.ndarray:
    """Predictions of a fitted one-response PLS model with 1, 2, ..., H latent variables.

    In: the fitted model (H components) and new rows `x`. Out: an array (rows, H); column h-1
    holds the prediction with h latent variables.
    """
    # `_x_mean`, `_x_std`, `_y_mean`, `_y_std` are scikit-learn's stored training means and
    # scales (private names); the test against refitting fails if a version renames them.
    x_centred = (x - model._x_mean) / model._x_std
    scores = x_centred @ model.x_rotations_  # (rows, H)
    # Contribution of each latent variable to the prediction, in the units of y.
    contributions = scores * model.y_loadings_[0] * model._y_std[0]
    return model._y_mean[0] + np.cumsum(contributions, axis=1)


def cross_validated_predictions(
    x: np.ndarray,
    y: np.ndarray,
    boxes: np.ndarray,
    folds: pl.DataFrame,
    scale: bool,
    max_components: int = MAX_COMPONENTS,
    fit_on: np.ndarray | None = None,
    regions: np.ndarray | None = None,
    epo_healthy: np.ndarray | None = None,
    epo_stretch: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    npls_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Out-of-fold predictions for every repeat, fruit and number of latent variables.

    In: features `x` (fruit × features), the response `y` (0/1 labels for PLS-DA, or the grade
    0 to 3 for PLS on the grade), the box of every fruit, the fold table
    (columns repeat, fold, box) and the scaling choice. `fit_on`: optional boolean per fruit;
    a model is then fitted only on those fruit of the training boxes (`pearlatent.targets`,
    severity score), and still predicts every fruit of the held-out boxes. `regions`: optional
    boolean (fruit, cells) or (fruit, 32, 32, 32), the core region of every fruit
    (`pearlatent.core_region`); cells outside a fruit's region are then replaced by the fill
    fitted on the training fruit of each fold, for the fit and for the held-out fruit alike.
    `epo_healthy`: optional boolean per fruit (True = grade 0); external parameter
    orthogonalisation (`pearlatent.epo`) is then fitted on the healthy fruit among those a
    fold's model is fitted on, and removed from the training and held-out fruit of that fold.
    `epo_stretch`: optional (healthy, stretch factor, real body volume), one value per fruit;
    the stretch direction (`pearlatent.epo.fit_stretch_direction`) is then fitted on the
    healthy fruit among those a fold's model is fitted on and removed from both sides. Not
    together with `epo_healthy`. `npls_shape`: optional ways the features fold back into, for
    example (32, 32, 32); N-way PLS (`pearlatent.npls`) is then fitted instead of ordinary PLS,
    everything else the same.
    Out: an array (repeats, fruit, max_components). Raises if a fruit's box is missing from a repeat, if a box sits in two
    folds of one repeat, or if a box is on both sides of a fit.
    """
    boxes = np.asarray(boxes)
    if epo_healthy is not None and epo_stretch is not None:
        raise ValueError("choose one EPO variant: epo_healthy or epo_stretch")
    if npls_shape is not None and scale:
        raise ValueError("N-way PLS is centred only: use scale=False")
    fit_on = (
        np.ones(len(y), dtype=bool)
        if fit_on is None
        else np.asarray(fit_on, dtype=bool)
    )
    repeats = sorted(folds["repeat"].unique().to_list())
    out = np.full((len(repeats), len(y), max_components), np.nan)
    for r_index, repeat in enumerate(repeats):
        partition = folds.filter(pl.col("repeat") == repeat)
        if partition["box"].n_unique() != partition.height:
            raise ValueError(f"repeat {repeat}: a box is in more than one fold")
        fold_of_box = dict(zip(partition["box"], partition["fold"], strict=True))
        missing = set(boxes) - set(fold_of_box)
        if missing:
            raise ValueError(
                f"repeat {repeat}: boxes without a fold: {sorted(missing)}"
            )
        fold_of_fruit = np.array([fold_of_box[b] for b in boxes])
        for fold in sorted(set(fold_of_fruit)):
            held_out = fold_of_fruit == fold
            sides = pl.DataFrame(
                {"box": boxes, "side": np.where(held_out, "test", "train")}
            )
            assert_no_group_leakage(sides, "box", "side")
            fitted = ~held_out & fit_on
            x_fit, x_held_out = x[fitted], x[held_out]
            if regions is not None:
                # The fill is a fitted step: computed from the training fruit of this fold only.
                fill = fit_fill(x_fit, regions[fitted])
                x_fit = apply_fill(x_fit, regions[fitted], fill)
                x_held_out = apply_fill(x_held_out, regions[held_out], fill)
            if epo_healthy is not None:
                # Fitted step: the directions come from this fold's healthy training fruit.
                directions = fit_epo_directions(x_fit, epo_healthy[fitted])
                x_fit = remove_directions(x_fit, directions)
                x_held_out = remove_directions(x_held_out, directions)
            if epo_stretch is not None:
                # Fitted step: the direction comes from this fold's healthy training fruit.
                healthy, stretch, volume = (np.asarray(a) for a in epo_stretch)
                directions = fit_stretch_direction(
                    x_fit, healthy[fitted], stretch[fitted], volume[fitted]
                )
                x_fit = remove_directions(x_fit, directions)
                x_held_out = remove_directions(x_held_out, directions)
            y_fit = y[fitted].astype(float)
            if npls_shape is not None:
                model = fit_npls(x_fit, y_fit, npls_shape, max_components)
                out[r_index, held_out] = model.predict_each_h(x_held_out)
            else:
                model = PLSRegression(n_components=max_components, scale=scale)
                model.fit(x_fit, y_fit)
                out[r_index, held_out] = predict_each_h(model, x_held_out)
    if np.isnan(out).any():
        raise AssertionError("some fruit were not predicted in some repeat")
    return out


def fit_with_regions(
    x: np.ndarray,
    y: np.ndarray,
    regions: np.ndarray,
    n_components: int,
    scale: bool,
) -> tuple[PLSRegression, np.ndarray]:
    """One PLS model on the filled fruit, and the fill it was fitted with.

    In: features (fruit, cells), response, core regions (`pearlatent.core_region`), number
    of latent variables and the scaling choice. Out: the fitted model and `fill`, which new
    fruit need: `model.predict(apply_fill(x_new, regions_new, fill))`. Used for the final fit
    on all open training boxes (regression vector, counterfactuals).
    """
    fill = fit_fill(x, regions)
    model = PLSRegression(n_components=n_components, scale=scale)
    model.fit(apply_fill(x, regions, fill), np.asarray(y, dtype=float))
    return model, fill


def mean_squared_errors(predictions: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Squared error per repeat, averaged over the repeats: an array (fruit, H).

    Its column sums are the mean PRESS curve (`docs/cv_explained.md`, section 4, items a, b).
    """
    return ((predictions - np.asarray(y, dtype=float)[None, :, None]) ** 2).mean(axis=0)


def classification_scores(
    prediction: np.ndarray, y: np.ndarray, grade: np.ndarray, cutoff: float = CUTOFF
) -> dict:
    """AUC, and at the fixed cut-off: precision and the share called positive per grade.

    For grades with label 1 the share called positive is the recall; for grades with label 0
    it is the false-positive rate of that grade.
    """
    called = prediction >= cutoff
    y = np.asarray(y).astype(bool)
    grade = np.asarray(grade)
    out = {
        "auc": float(roc_auc_score(y, prediction)),
        "precision": float(y[called].mean()) if called.any() else np.nan,
        "recall": float(called[y].mean()),
    }
    for g in np.unique(grade):
        out[f"called_positive_grade_{g}"] = float(called[grade == g].mean())
    return out


def youden_cutoff(prediction: np.ndarray, y: np.ndarray) -> float:
    """Cut-off with the largest Youden index J = recall - false-positive rate.

    In: out-of-fold predictions and the 0/1 labels. Out: the cut-off; a fruit is called
    positive when its prediction is >= the cut-off, as in `classification_scores`.

    Why (Ruben, 2 November 2026): the fixed 0.5 called only 73 % of the non-consumable fruit
    in the open boxes, because many of them have outputs between 0.35 and 0.5. Youden weighs
    recall and false-positive rate equally, as Van De Looverbosch et al. (2022) did. It is
    chosen on the cross-validation predictions only, so it is slightly optimistic there; the
    sealed test boxes check it. 0.5 stays reported beside it.
    """
    false_positive_rate, recall, thresholds = roc_curve(
        np.asarray(y).astype(int), prediction
    )
    # roc_curve calls a fruit positive when prediction >= threshold. Its first threshold is
    # infinity (nothing called positive, J = 0), which is never the maximum when AUC > 0.5.
    # On ties np.argmax takes the first, i.e. the highest cut-off with that J.
    return float(thresholds[np.argmax(recall - false_positive_rate)])


def vip_scores(model: PLSRegression, n_components: int) -> np.ndarray:
    """Variable importance in projection (VIP) of every feature, for the first h LVs.

    In: a fitted one-response PLS model and h. Out: one VIP per feature (Wold et al. 1993;
    Mehmood et al. 2012): VIP_j = sqrt(p * sum_a SS_a (w_ja / ||w_a||)^2 / sum_a SS_a), with
    SS_a = q_a^2 t_a't_a the part of the sum of squares of y explained by LV a. The mean of
    VIP^2 over the features is 1, so "VIP > 1" means more than average importance.
    """
    weights = model.x_weights_[:, :n_components]
    scores = model.x_scores_[:, :n_components]
    y_loadings = model.y_loadings_[0, :n_components]
    explained = y_loadings**2 * (scores**2).sum(axis=0)  # SS_a, one per LV
    normalised = weights / np.linalg.norm(weights, axis=0)
    n_features = weights.shape[0]
    return np.sqrt(n_features * (normalised**2 @ explained) / explained.sum())


def box_bootstrap_auc(
    prediction: np.ndarray,
    y: np.ndarray,
    boxes: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, np.ndarray]:
    """95 % percentile interval of the AUC by drawing boxes with replacement.

    The predictions are not refitted, only resampled (`docs/cv_explained.md`, section 6). A
    draw without both classes has no AUC and is skipped. Out: (lower, upper, all AUCs).
    """
    boxes = np.asarray(boxes)
    names = np.unique(boxes)
    members = {b: np.flatnonzero(boxes == b) for b in names}
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_resamples):
        drawn = rng.choice(names, size=len(names), replace=True)
        index = np.concatenate([members[b] for b in drawn])
        if len(np.unique(y[index])) == 2:
            aucs.append(roc_auc_score(y[index], prediction[index]))
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)), aucs


def paired_box_bootstrap_auc_difference(
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    y: np.ndarray,
    boxes: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """AUC of method A minus AUC of method B, with a paired 95 % interval over boxes.

    In: the out-of-fold predictions of two methods for the same fruit (same order), the 0/1
    label and the box of every fruit. Out: a dict with `auc_a`, `auc_b`, `difference`
    (A minus B on all fruit), `lower_95`, `upper_95`, `share_a_better` (share of draws in
    which A has the higher AUC) and `differences` (one value per draw).

    Why paired (`docs/cv_explained.md`, section 7): in every draw both AUCs are computed on
    the same drawn boxes, and only their difference is kept. A box that is hard for both
    methods lowers both AUCs in that draw and drops out of the difference, so the interval
    of the difference is narrower than the two separate intervals suggest. The same seed as
    `box_bootstrap_auc` draws the same boxes in the same order. A draw without both classes
    is skipped (it has no AUC).
    """
    prediction_a, prediction_b = np.asarray(prediction_a), np.asarray(prediction_b)
    y, boxes = np.asarray(y), np.asarray(boxes)
    if not (prediction_a.shape == prediction_b.shape == y.shape == boxes.shape):
        raise ValueError("predictions, labels and boxes must have one value per fruit")
    names = np.unique(boxes)
    members = {b: np.flatnonzero(boxes == b) for b in names}
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_resamples):
        drawn = rng.choice(names, size=len(names), replace=True)
        index = np.concatenate([members[b] for b in drawn])
        if len(np.unique(y[index])) < 2:
            continue
        auc_a = roc_auc_score(y[index], prediction_a[index])
        auc_b = roc_auc_score(y[index], prediction_b[index])
        differences.append(auc_a - auc_b)
    differences = np.array(differences)
    auc_a_all = float(roc_auc_score(y, prediction_a))
    auc_b_all = float(roc_auc_score(y, prediction_b))
    return {
        "auc_a": auc_a_all,
        "auc_b": auc_b_all,
        "difference": auc_a_all - auc_b_all,
        "lower_95": float(np.percentile(differences, 2.5)),
        "upper_95": float(np.percentile(differences, 97.5)),
        "share_a_better": float(np.mean(differences > 0)),
        "differences": differences,
    }


def out_of_fold_scores(
    x: np.ndarray,
    y: np.ndarray,
    boxes: np.ndarray,
    folds: pl.DataFrame,
    repeat: int,
    scale: bool,
    n_components: int,
) -> np.ndarray:
    """PLS scores (t1, t2, ...) of every fruit from the model that did not see its box.

    In: as `cross_validated_predictions`, plus one `repeat` (one partition of the boxes) and
    the number of components. Out: an array (fruit, n_components).

    Why: with far more features than fruit, the scores of the fruit a model was fitted on
    separate the classes almost by construction, so a score plot of those fruit says little.
    Here each fruit is projected by the model of the fold in which its box was held out.

    The fold models are fitted separately, so a component can come out with the opposite
    sign in one fold. Each fold's component is therefore flipped when its weight vector
    points away from the same component of one model fitted on all fruit (negative dot
    product of the x rotations). The order of the components is not changed.
    """
    boxes = np.asarray(boxes)
    y = np.asarray(y, dtype=float)
    reference = PLSRegression(n_components=n_components, scale=scale).fit(x, y)
    partition = folds.filter(pl.col("repeat") == repeat)
    fold_of_box = dict(zip(partition["box"], partition["fold"], strict=True))
    fold_of_fruit = np.array([fold_of_box[b] for b in boxes])
    out = np.full((len(y), n_components), np.nan)
    for fold in sorted(set(fold_of_fruit)):
        held_out = fold_of_fruit == fold
        sides = pl.DataFrame(
            {"box": boxes, "side": np.where(held_out, "test", "train")}
        )
        assert_no_group_leakage(sides, "box", "side")
        model = PLSRegression(n_components=n_components, scale=scale)
        model.fit(x[~held_out], y[~held_out])
        signs = np.sign((model.x_rotations_ * reference.x_rotations_).sum(axis=0))
        signs[signs == 0] = 1
        out[held_out] = model.transform(x[held_out]) * signs
    return out
