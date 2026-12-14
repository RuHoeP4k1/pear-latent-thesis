"""Counterfactual edits of one side of a pear, in its 32³ latent (14 December 2026, Ruben).

Method and reasons: `docs/methods_counterfactuals.md`. In short:

- The model reads 160 rings (20 heights × 8 radii, `pearlatent.height_radius`): the mean and the SD
  of the latent cells in each ring. It says how much each ring should move.
- The edit is made in the pear's own latent cells, never in the 320 ring numbers, so the result can
  be decoded. Every body cell belongs to exactly one ring (`step0.cell_bins`).
- Only a wedge around the stem-calyx axis is changed (90, 180 or 360 degrees). The full change is
  calculated first; cells outside the wedge then keep their original value.

Healthy to bad: every cell of a ring gets the same shift. In a 360 degree wedge the SD of the ring
stays the same; in a smaller wedge the ring becomes uneven and its SD changes by itself. Example:
a ring of four cells at 1.0 has SD 0; shift one cell to 0.6: mean 0.9, SD 0.17.

Bad to healthy: a browned ring must become more even, which a shift cannot do. The cells are moved
to a new mean and pulled towards it (`heal`).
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


def shift_to_bad(
    latent: np.ndarray, body_cells: np.ndarray, model: RingModel
) -> np.ndarray:
    """The whole pear (360 degrees) shifted ring by ring to the mean score of grade 3.

    Only the mean part of the pattern is used: every cell of a ring gets the same shift. The size
    is set so that the score after the edit is `model.score_bad`. The score is a straight line in
    that size (the ring SDs do not change), so one trial step gives the right one, also for rings
    that take their value from neighbouring rings because the pear has no cell there.
    """
    latent = np.asarray(latent, dtype=float)
    ring = ring_of_cell(body_cells)
    inside = ring >= 0
    trial = latent.copy()
    trial[inside] += model.pattern[:N_RINGS][ring[inside]]
    start = model.score_latent(latent, body_cells)
    gain = model.score_latent(trial, body_cells) - start
    size = (model.score_bad - start) / gain
    return latent + size * (trial - latent)


def heal(
    latent: np.ndarray,
    body_cells: np.ndarray,
    model: RingModel,
    target: str = "pattern",
) -> np.ndarray:
    """The whole pear (360 degrees) with every ring made healthy.

    new cell = new mean + factor × (cell - ring mean), factor = new SD / ring SD, at most 1, so
    a ring never becomes less even. `target` sets the new mean and SD of each ring:

    - "pattern" (Ruben, 14 December 2026): the opposite of browning. The pear's own values move
      back along `model.pattern` (means and SDs) to the mean score of grade 0. What the model does
      not link to browning stays the pear's own.
    - "average": those of the average healthy training pear; kept for comparison, not used.
    """
    latent = np.asarray(latent, dtype=float)
    ring = ring_of_cell(body_cells)
    inside = ring >= 0
    index, cells = ring[inside], latent[inside]
    count = np.bincount(index, minlength=N_RINGS)
    filled = count > 0
    mean, sd = np.zeros(N_RINGS), np.zeros(N_RINGS)
    mean[filled] = np.bincount(index, cells, N_RINGS)[filled] / count[filled]
    squares = np.bincount(index, (cells - mean[index]) ** 2, N_RINGS)
    sd[filled] = np.sqrt(squares[filled] / count[filled])

    if target == "average":
        new_mean, new_sd = model.healthy_mean, model.healthy_sd
    elif target == "pattern":
        step = model.score_healthy - model.score_latent(latent, body_cells)
        new_mean = mean + step * model.pattern[:N_RINGS]
        new_sd = np.maximum(sd + step * model.pattern[N_RINGS:], 0.0)
    else:
        raise ValueError(f"target must be 'average' or 'pattern', not {target!r}")
    factor = np.ones(N_RINGS)
    uneven = sd > 1e-9
    factor[uneven] = np.minimum(new_sd[uneven] / sd[uneven], 1.0)
    out = latent.copy()
    out[inside] = new_mean[index] + factor[index] * (cells - mean[index])
    return out


def wrong_rings(
    latent: np.ndarray, edited: np.ndarray, body_cells: np.ndarray, seed: int
) -> np.ndarray:
    """Control for `shift_to_bad`: the same ring shifts, handed to the wrong rings.

    The shifts are permuted among the rings the pear has, then scaled so that the total change
    (root of the summed squared cell changes) equals that of `edited`. A judge that reacts as
    strongly to this as to the real edit reacts to any disturbance, not to browning.
    """
    ring = ring_of_cell(body_cells)
    inside = ring >= 0
    change = np.asarray(edited, dtype=float) - np.asarray(latent, dtype=float)
    present = np.unique(ring[inside])
    shift = np.zeros(N_RINGS)
    for r in present:
        shift[r] = change[ring == r].mean()  # every cell of a ring has the same shift
    permuted = np.zeros(N_RINGS)
    permuted[present] = np.random.default_rng(seed).permutation(shift[present])
    wrong = np.zeros_like(change)
    wrong[inside] = permuted[ring[inside]]
    wrong *= np.linalg.norm(change) / np.linalg.norm(wrong)
    return np.asarray(latent, dtype=float) + wrong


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
