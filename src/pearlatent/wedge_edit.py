"""Counterfactual edits of one side of a pear, in its 32³ latent (14 December 2026, Ruben).

Method and reasons: `docs/methods_counterfactuals.md`. In short:

- The model reads 160 rings (20 heights × 8 radii, `pearlatent.height_radius`): the mean and the SD
  of the latent cells in each ring. It says how much each ring should move.
- The edit is made in the pear's own latent cells, never in the 320 ring numbers, so the result can
  be decoded. Every body cell belongs to exactly one ring (`step0.cell_bins`).
- Only a wedge around the stem-calyx axis is changed (90, 180 or 360 degrees). The full change is
  calculated first; cells outside the wedge then keep their original value.

Browning and healing are the same step in opposite directions (`move_to_score`): a bad pear differs
from a healthy one in the mean of its rings and in how uneven they are, so both move. Example: a ring of
0.8, 1.0, 1.2 that gets a mean 0.4 lower and twice the spread becomes 0.2, 0.6, 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pearlatent.height_radius import height_radius_features
from pearlatent.step0 import N_LATENT_HEIGHT_BINS, N_LATENT_RADIUS_BINS, cell_bins

N_RINGS = N_LATENT_HEIGHT_BINS * N_LATENT_RADIUS_BINS  # 160
N_LV = 2  # final latent row with stretch EPO (Ruben, 27 November 2026, `FINAL_N_LV`)
# Candidate centres for the worst and the best quarter: every 10 degrees.
WEDGE_CENTRES = np.arange(0.0, 360.0, 10.0)
# A ring is never made more than 3 times as uneven. Without a limit a ring that is almost perfectly
# even (a few cells near the tip) was stretched up to 368 times (14 December 2026, 133 healthy pears;
# the median ring 1.2 times, 95 % of the rings of a typical pear below 2.2).
MAX_STRETCH = 3.0


def ring_of_cell(body_cells: np.ndarray) -> np.ndarray:
    """Ring number 0 to 159 of every cell of a 32³ grid, -1 outside the body.

    Ring = 8 × height bin + radius bin, the feature order of `height_radius_features`.
    """
    height, radius = cell_bins(body_cells, "slice")
    return np.where(height >= 0, N_LATENT_RADIUS_BINS * height + radius, -1)


def cell_angle(body_cells: np.ndarray) -> np.ndarray:
    """Angle in degrees [0, 360) of every cell about the centre of its own slice.

    The centre is the mean position of the body cells in that slice, as for the ring radius.
    Angle 0 is the first array axis. It has no meaning across pears: each is turned at random.
    """
    body = np.asarray(body_cells, dtype=bool)
    gx, gy, _ = np.meshgrid(*(np.arange(n) for n in body.shape), indexing="ij")
    area = np.maximum(
        body.sum(axis=(0, 1)), 1
    )  # empty slices hold no body cells anyway
    centre_x = (gx * body).sum(axis=(0, 1)) / area
    centre_y = (gy * body).sum(axis=(0, 1)) / area
    return np.degrees(np.arctan2(gy - centre_y, gx - centre_x)) % 360.0


def wedge(body_cells: np.ndarray, centre: float, width: float) -> np.ndarray:
    """Body cells within `width` / 2 degrees of the angle `centre`. Width 360 = the whole body."""
    body = np.asarray(body_cells, dtype=bool)
    if width >= 360:
        return body.copy()
    # Signed distance in angle, from -180 to 180.
    distance = (cell_angle(body) - centre + 180.0) % 360.0 - 180.0
    return body & (distance >= -width / 2) & (distance < width / 2)


@dataclass(frozen=True)
class RingModel:
    """The PLS-DA model on ring means and SDs, with what an edit needs.

    score = intercept + x · weights, x = 160 ring means followed by 160 ring SDs.
    """

    weights: np.ndarray  # (320,)
    intercept: float
    pattern: np.ndarray  # (320,) change of every feature when the score rises by 1
    healthy_mean: (
        np.ndarray
    )  # (160,) mean over the healthy training fruit of the ring means
    healthy_sd: np.ndarray  # (160,) the same for the ring SDs
    score_healthy: float  # mean score of the grade 0 training fruit
    score_bad: float  # mean score of the grade 3 training fruit

    def score(self, features: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(features, dtype=float) @ self.weights

    def score_latent(self, latent: np.ndarray, body_cells: np.ndarray) -> float:
        """Score of one 32³ latent."""
        return float(self.score(ring_features(latent, body_cells)))


def ring_features(latent: np.ndarray, body_cells: np.ndarray) -> np.ndarray:
    """The 320 features (ring means, ring SDs) of one 32³ latent."""
    features, _ = height_radius_features(
        np.asarray(latent)[None], np.asarray(body_cells, dtype=bool)[None], with_sd=True
    )
    return features[0].astype(float)


def fit_ring_model(
    x: np.ndarray,
    y: np.ndarray,
    grade: np.ndarray,
    stretch: np.ndarray,
    volume: np.ndarray,
    n_lv: int = N_LV,
) -> RingModel:
    """The final latent row (stretch EPO, centred PLS-DA) on the given training fruit.

    In: 320 features, binary_23, defective grade, stretch factor and real body volume per fruit.

    `pattern`: the covariance of every feature with the score over the training fruit, after EPO,
    divided by the variance of the score (Haufe et al. 2014, doi 10.1016/j.neuroimage.2013.10.067).
    It says how pears with a higher score differ. The weights only say what the model multiplies by:
    a ring can have a large weight because it corrects for another ring. Moving x by `pattern`
    raises the score by exactly 1.
    """
    from sklearn.cross_decomposition import PLSRegression

    from pearlatent.epo import fit_stretch_direction, remove_directions

    x, grade = np.asarray(x, dtype=float), np.asarray(grade)
    healthy = grade == 0
    direction = fit_stretch_direction(x, healthy, stretch, volume)
    corrected = remove_directions(x, direction)
    model = PLSRegression(n_components=n_lv, scale=False).fit(
        corrected, np.asarray(y, dtype=float)
    )
    weights = np.asarray(model.coef_).reshape(-1)
    fitted = model.predict(corrected).ravel()
    # The weights are orthogonal to the removed direction, so raw features give the same score.
    intercept = float(np.mean(fitted - x @ weights))
    if not np.allclose(intercept + x @ weights, fitted, atol=1e-6):
        raise AssertionError("weights do not reproduce the predictions of the model")
    centred = corrected - corrected.mean(axis=0)
    covariance = centred.T @ (fitted - fitted.mean()) / len(x)
    return RingModel(
        weights=weights,
        intercept=intercept,
        pattern=covariance / (covariance @ weights),
        healthy_mean=x[healthy, :N_RINGS].mean(axis=0),
        healthy_sd=x[healthy, N_RINGS:].mean(axis=0),
        score_healthy=float(fitted[healthy].mean()),
        score_bad=float(fitted[grade == 3].mean()),
    )


def ring_statistics(latent: np.ndarray, ring: np.ndarray) -> tuple:
    """Mean and SD of the cells of every ring (160 each); 0 for a ring the pear does not have."""
    index, cells = ring[ring >= 0], np.asarray(latent, dtype=float)[ring >= 0]
    count = np.bincount(index, minlength=N_RINGS)
    filled = count > 0
    mean, sd = np.zeros(N_RINGS), np.zeros(N_RINGS)
    mean[filled] = np.bincount(index, cells, N_RINGS)[filled] / count[filled]
    squares = np.bincount(index, (cells - mean[index]) ** 2, N_RINGS)
    sd[filled] = np.sqrt(squares[filled] / count[filled])
    return mean, sd


def move_rings(
    latent: np.ndarray,
    body_cells: np.ndarray,
    mean_change: np.ndarray,
    sd_change: np.ndarray,
) -> np.ndarray:
    """The latent with the mean and the SD of every ring changed by the given amounts.

    new cell = new mean + stretch × (cell - ring mean), stretch = new SD / ring SD, between 0 and
    `MAX_STRETCH`. Cells keep their order within the ring: the darkest stays the darkest.
    """
    latent = np.asarray(latent, dtype=float)
    ring = ring_of_cell(body_cells)
    inside = ring >= 0
    mean, sd = ring_statistics(latent, ring)
    stretch = np.ones(
        N_RINGS
    )  # a ring of one cell, or perfectly even, has no spread to change
    uneven = sd > 1e-9
    stretch[uneven] = np.clip(
        (sd[uneven] + sd_change[uneven]) / sd[uneven], 0.0, MAX_STRETCH
    )
    index = ring[inside]
    out = latent.copy()
    out[inside] = (
        mean[index]
        + mean_change[index]
        + stretch[index] * (latent[inside] - mean[index])
    )
    return out


def move_to_score(
    latent: np.ndarray, body_cells: np.ndarray, model: RingModel, target: float
) -> np.ndarray:
    """The whole pear (360 degrees) moved along `model.pattern` to about the score `target`.

    Browning: target = `model.score_bad`. Healing: target = `model.score_healthy`. The same step in
    opposite directions, so healing a browned pear gives nearly the pear back. Not exactly, and the
    target is not met exactly: of `MAX_STRETCH`, and because a ring the pear does not have takes
    its value from neighbouring rings.
    """
    step = target - model.score_latent(latent, body_cells)
    return move_rings(
        latent,
        body_cells,
        step * model.pattern[:N_RINGS],
        step * model.pattern[N_RINGS:],
    )


def shift_to_score(
    latent: np.ndarray, body_cells: np.ndarray, model: RingModel, target: float
) -> np.ndarray:
    """Pilot variant of `move_to_score`: only the ring means move, the unevenness stays."""
    nothing = np.zeros(N_RINGS)
    start = model.score_latent(latent, body_cells)
    trial = move_rings(latent, body_cells, model.pattern[:N_RINGS], nothing)
    # The score is a straight line in the size of the shift, so one trial gives the right size.
    size = (target - start) / (model.score_latent(trial, body_cells) - start)
    return move_rings(latent, body_cells, size * model.pattern[:N_RINGS], nothing)


def strong_wedge(
    latent: np.ndarray,
    body_cells: np.ndarray,
    model: RingModel,
    target: float,
    selected: np.ndarray,
    largest: float = 6.0,
) -> np.ndarray:
    """Backup variant: the change inside the wedge enlarged until the pear scores `target`.

    In the normal wedge a small wedge gives a small score change; here 90 degrees reaches the score
    of the 360 degree edit, with a larger change per cell. Stops at `largest` times the normal change.
    """
    start = model.score_latent(latent, body_cells)

    def edit(times: float) -> np.ndarray:
        aim = start + times * (target - start)
        full = move_to_score(latent, body_cells, model, aim)
        return only_in_wedge(latent, full, selected)

    low, high = 1.0, largest
    if model.score_latent(edit(high), body_cells) < target:
        return edit(high)
    for _ in range(20):  # halving the interval 20 times: exact to about 5 in a million
        middle = (low + high) / 2
        if model.score_latent(edit(middle), body_cells) < target:
            low = middle
        else:
            high = middle
    return edit(high)


def wrong_rings(
    latent: np.ndarray,
    body_cells: np.ndarray,
    model: RingModel,
    target: float,
    seed: int,
) -> np.ndarray:
    """Control for `move_to_score`: the same ring changes, handed to the wrong rings.

    The changes (mean and SD together) are permuted among the rings the pear has, then the edit is
    scaled so that its total size (root of the summed squared cell changes) equals that of the real
    edit. A judge that reacts as strongly to this reacts to any disturbance, not to browning.
    """
    latent = np.asarray(latent, dtype=float)
    step = target - model.score_latent(latent, body_cells)
    ring = ring_of_cell(body_cells)
    present = np.unique(ring[ring >= 0])
    giver = np.arange(N_RINGS)
    giver[present] = np.random.default_rng(seed).permutation(present)
    pattern_mean, pattern_sd = model.pattern[:N_RINGS], model.pattern[N_RINGS:]
    wrong = (
        move_rings(
            latent, body_cells, step * pattern_mean[giver], step * pattern_sd[giver]
        )
        - latent
    )
    right = move_to_score(latent, body_cells, model, target) - latent
    return latent + wrong * np.linalg.norm(right) / np.linalg.norm(wrong)


def only_in_wedge(
    latent: np.ndarray, edited: np.ndarray, selected: np.ndarray
) -> np.ndarray:
    """`edited` inside the selected cells, the original latent everywhere else."""
    return np.where(
        selected, np.asarray(edited, dtype=float), np.asarray(latent, dtype=float)
    )


def worst_and_best_quarter(
    latent: np.ndarray, healed: np.ndarray, body_cells: np.ndarray, model: RingModel
) -> tuple[float, float]:
    """Centres of the 90 degree wedges whose healing lowers the score most and least.

    Tried every 10 degrees. Our own model picks them, so that healing the worst quarter lowers
    its score more is true by construction; whether the other models agree is the test.
    """
    scores = [
        model.score_latent(
            only_in_wedge(latent, healed, wedge(body_cells, centre, 90.0)), body_cells
        )
        for centre in WEDGE_CENTRES
    ]
    return (
        float(WEDGE_CENTRES[int(np.argmin(scores))]),
        float(WEDGE_CENTRES[int(np.argmax(scores))]),
    )
