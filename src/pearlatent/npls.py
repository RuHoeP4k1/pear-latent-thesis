"""N-way partial least squares for one response (N-PLS1, Bro 1996), in numpy.

Ordinary PLS on unfolded data gives every cell its own weight (32,768 for a latent grid). N-PLS
keeps the array: one latent variable (LV) has one weight vector per way (x, y and z: 3 × 32
numbers), and their product is the weight of every cell (the template).

For each LV:
1. Z = covariance of every cell with what is left of y (`z = xᵀ r`), as an array.
2. The template is the best rank-one approximation of Z (`best_rank_one`).
3. Score t of a fruit = sum over the cells of its centred value times the template.
4. y is regressed on all scores so far; r = what is left of y.

X is not deflated, as in `npls.m` of the N-way Toolbox (ucph-chemometrics/N-way-Toolbox).
Deflating X by t × template gives the same weights and predictions: r is orthogonal to every
earlier score, so the removed part adds nothing to Z (tested in `tests/test_npls.py`).

Centring: every cell and y minus their mean over the training fruit; no scaling. Same as the
PLS-DA rows on the latent.

Checked on 6 December 2026 (`pearlatent.npls_check`, `docs/methods_npls.md`): on three-way data
equal to Bro's `npls.m`, Solo and TensorLy to rounding error. On the four-way latent grid Bro's
code uses one random start and can end in a local optimum (LV 5), and TensorLy's `CP_PLSR`
(0.10.0) stops after two sweeps of step 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Step 2 stops when the captured size of Z changes by less than this share. Strict, because the
# weight profiles themselves are a result.
TOLERANCE = 1e-12
MAX_SWEEPS = 5000
# With three or more ways, alternating least squares can end in a local optimum. The best of one
# start from the data and this many random starts is kept.
RANDOM_STARTS = 5
SEED = 369


def outer_product(vectors: list[np.ndarray]) -> np.ndarray:
    """The template: product of one vector per way, as an array."""
    template = vectors[0]
    for vector in vectors[1:]:
        template = np.multiply.outer(template, vector)
    return template


def _project(z: np.ndarray, vectors: list[np.ndarray], keep: int) -> np.ndarray:
    """Z multiplied by the vector of every way except `keep`. Out: one value per index of it."""
    # Last way first, so the numbering of the earlier ways does not change.
    for way in reversed(range(len(vectors))):
        if way != keep:
            z = np.tensordot(z, vectors[way], axes=(way, 0))
    return z


def _alternate(z: np.ndarray, vectors: list[np.ndarray]) -> tuple[list, float]:
    """Update one way at a time until the captured size stops changing. Out: vectors, size."""
    vectors = list(vectors)
    size = 0.0
    for _ in range(MAX_SWEEPS):
        previous = size
        for way in range(z.ndim):
            new = _project(z, vectors, keep=way)
            size = float(np.linalg.norm(new))
            if size == 0:
                return vectors, 0.0
            vectors[way] = new / size
        if abs(size - previous) <= TOLERANCE * size:
            break
    return vectors, size


def best_rank_one(z: np.ndarray) -> list[np.ndarray]:
    """One unit vector per way of `z` whose product is closest to `z`, up to its size.

    One way: z itself, scaled. Two ways: the first singular vectors (exact). More ways:
    alternating least squares from several starts.
    """
    if z.ndim == 1:
        return [z / np.linalg.norm(z)]
    if z.ndim == 2:
        u, _, vt = np.linalg.svd(z, full_matrices=False)
        return [u[:, 0], vt[0]]
    # Start from the data: the main direction of z along each way.
    from_data = []
    for way in range(z.ndim):
        unfolded = np.moveaxis(z, way, 0).reshape(z.shape[way], -1)
        from_data.append(np.linalg.eigh(unfolded @ unfolded.T)[1][:, -1])
    starts = [from_data]
    rng = np.random.default_rng(SEED)
    for _ in range(RANDOM_STARTS):
        random = [rng.normal(size=n) for n in z.shape]
        starts.append([v / np.linalg.norm(v) for v in random])
    results = [_alternate(z, start) for start in starts]
    return max(results, key=lambda result: result[1])[0]


@dataclass
class NPLSModel:
    """A fitted model with H LVs."""

    x_mean: np.ndarray  # (cells,)
    y_mean: float
    weights: list[list[np.ndarray]]  # per LV, one unit vector per way
    templates: np.ndarray  # (cells, H)
    coefficients: (
        np.ndarray
    )  # (H, H): column h-1 = regression of y on the first h scores

    def predict_each_h(self, x: np.ndarray) -> np.ndarray:
        """Predictions (rows, H) for unfolded rows `x`; column h-1 uses the first h LVs."""
        return self.y_mean + ((x - self.x_mean) @ self.templates) @ self.coefficients

    def regression_array(self, h: int) -> np.ndarray:
        """Regression coefficient of every cell (unfolded) for the model with h LVs."""
        return self.templates @ self.coefficients[:, h - 1]


def fit_npls(
    x: np.ndarray, y: np.ndarray, shape: tuple[int, ...], n_components: int
) -> NPLSModel:
    """Fit N-PLS1.

    In: unfolded features (fruit, cells), the response, the ways the cells fold back into (for
    example (32, 32, 32)), the number of LVs.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape[1] != np.prod(shape):
        raise ValueError(f"{x.shape[1]} cells do not fold into {shape}")
    x_mean, y_mean = x.mean(axis=0), float(y.mean())
    x_centred, y_centred = x - x_mean, y - y_mean
    left = y_centred  # what is left of y
    weights = []
    templates = np.zeros((x.shape[1], n_components))
    scores = np.zeros((len(y), n_components))
    coefficients = np.zeros((n_components, n_components))
    for a in range(n_components):
        z = (left @ x_centred).reshape(shape)
        weights.append(best_rank_one(z))
        templates[:, a] = outer_product(weights[a]).ravel()
        scores[:, a] = x_centred @ templates[:, a]
        used = scores[:, : a + 1]
        coefficients[: a + 1, a] = np.linalg.lstsq(used, y_centred, rcond=None)[0]
        left = y_centred - used @ coefficients[: a + 1, a]
    return NPLSModel(x_mean, y_mean, weights, templates, coefficients)
