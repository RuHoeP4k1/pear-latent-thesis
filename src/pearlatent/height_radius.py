"""Height-radius features: a 32³ grid averaged over the angle about the stem-calyx axis.

Reopened as a model row by Ruben on 7 November 2026 (the decision of 10 October had dropped the
cylindrical bins); see `docs/methods_plsda.md` section 10.

Why: rotation about the stem-calyx axis is not aligned between fruit (CLAUDE.md section 6), so
cell (x, y, z) of the grid lies at a different angle in different fruit. The mean over all
body cells of one (height, radius) bin does not depend on that angle. 20 height bins × 8
radius bins = 160 features per fruit, the same bins as the maps of notebooks 06 and 07.

Radius per slice (`latent_map_sums(..., "slice")`): distance to the centre of the body cells
of the same slice divided by the outermost body cell of that slice, so a radius bin is a
relative depth below the skin.

Empty bins: the body spans 21 to 32 slices, so each of the 20 height bins holds at least one
slice (no fruit of the 315 has an empty height bin, checked 9 November 2026). A slice has few
cells, though, so it may not reach every radius bin, most often near the axis (median 9, at most
22 of 160 per fruit in the 315 fruit). PLS needs a value in every bin, so an empty bin takes the mean of the
nearest filled bins of the same fruit (distance in bin steps). No label and no other fruit is
used, so the filling cannot leak between boxes.
"""

from __future__ import annotations

import numpy as np

from pearlatent.step0 import (
    N_LATENT_HEIGHT_BINS,
    N_LATENT_RADIUS_BINS,
    cell_bins,
    fruit_bin_means,
    latent_map_sums,
)

RADIUS_METHOD = "slice"  # Ruben, 7 November 2026


def fill_empty_bins(means: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill NaN bins of one fruit's (height, radius) map from its nearest filled bins.

    In: a 2D map with NaN where the fruit has no cell. Out: the filled map and the number of
    bins that were filled. Distance is measured in bin steps (height and radius alike); when
    several filled bins are equally near, their mean is used. Raises if the map is all NaN.
    """
    means = np.asarray(means, dtype=float)
    empty = np.isnan(means)
    if empty.all():
        raise ValueError("no filled bin to copy from")
    filled = means.copy()
    filled_h, filled_r = np.nonzero(~empty)
    for h, r in zip(*np.nonzero(empty), strict=True):
        distance = np.hypot(filled_h - h, filled_r - r)
        nearest = distance == distance.min()
        filled[h, r] = means[filled_h[nearest], filled_r[nearest]].mean()
    return filled, int(empty.sum())


def height_radius_features(
    grids: np.ndarray,
    body_cells: np.ndarray,
    n_height: int = N_LATENT_HEIGHT_BINS,
    n_radius: int = N_LATENT_RADIUS_BINS,
    with_sd: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """160 height-radius means per fruit, and with `with_sd` also the 160 SDs.

    In: grids (fruit, 32, 32, 32), the matching 32³ body cells (fruit, 32, 32, 32).
    Out: features (fruit, n_height * n_radius), ordered height first (feature index =
    n_radius * height bin + radius bin, as the spectrum of notebook 07), and the number of
    filled bins per fruit. With `with_sd` the features are (fruit, 2 * n_height * n_radius):
    the 160 means, then the 160 SDs in the same bin order.

    SD of a bin (Ruben, 9 November 2026): how much the values of the body cells in one ring
    differ from each other, SD = sqrt(mean of squares − square of mean), divided by n (not
    n − 1). A ring at one height and depth is even in a healthy fruit and patchy where tissue
    has browned; the mean of the ring cannot show that. A bin with one cell gets SD 0. Empty
    bins are filled from the nearest filled bins of the same fruit, as the means.
    """
    n_bins = n_height * n_radius
    features = np.empty(
        (len(grids), 2 * n_bins if with_sd else n_bins), dtype=np.float32
    )
    n_filled = np.empty(len(grids), dtype=int)
    for k in range(len(grids)):
        grid = np.asarray(grids[k], dtype=float)
        body = np.asarray(body_cells[k])
        counts, sums = latent_map_sums(grid, body, RADIUS_METHOD, n_height, n_radius)
        means = fruit_bin_means(counts[None], sums[None])[0]
        filled, n_filled[k] = fill_empty_bins(means)
        features[k, :n_bins] = filled.ravel()
        if with_sd:
            # Same cells and bins, summing the squared values.
            _, square_sums = latent_map_sums(
                grid**2, body, RADIUS_METHOD, n_height, n_radius
            )
            mean_squares = fruit_bin_means(counts[None], square_sums[None])[0]
            # Rounding can make the variance a tiny negative number; clip it to 0.
            sds = np.sqrt(np.clip(mean_squares - means**2, 0.0, None))
            features[k, n_bins:] = fill_empty_bins(sds)[0].ravel()
    return features, n_filled


def voxel_height_radius_features(
    volume: np.ndarray,
    body_cells: np.ndarray,
    n_height: int = N_LATENT_HEIGHT_BINS,
    n_radius: int = N_LATENT_RADIUS_BINS,
) -> np.ndarray:
    """Mean and SD of the voxels of one fruit in each height-radius bin (14 December 2026).

    In: one volume (128, 128, 128), min-max scaled, and the fruit's 32³ body cells. Out: the
    n_height * n_radius means, then the SDs, in the order of `height_radius_features`.

    Every voxel takes the bin of the 32³ cell it lies in, so a bin holds exactly the same part
    of the fruit as in the latent and CT 32³ rows; only the values inside it are finer. Example:
    a bin of 10 cells has 10 values at 32³ and 640 voxels here. Empty bins are filled as in
    `height_radius_features`.
    """
    body = np.asarray(body_cells, dtype=bool)
    factor = volume.shape[0] // body.shape[0]
    h_bins, r_bins = cell_bins(body, RADIUS_METHOD, n_height, n_radius)
    cell_bin = np.where(h_bins >= 0, h_bins * n_radius + r_bins, -1)
    voxel_bin = cell_bin.repeat(factor, 0).repeat(factor, 1).repeat(factor, 2)
    inside = voxel_bin >= 0
    values = np.asarray(volume, dtype=float)[inside]
    index, n_bins = voxel_bin[inside], n_height * n_radius
    counts = np.bincount(index, minlength=n_bins).astype(float)
    counts[counts == 0] = np.nan  # an empty bin gives NaN, filled below
    means = np.bincount(index, values, minlength=n_bins) / counts
    squares = np.bincount(index, values**2, minlength=n_bins) / counts
    # Rounding can make the variance a tiny negative number; clip it to 0.
    sds = np.sqrt(np.clip(squares - means**2, 0.0, None))
    shape = (n_height, n_radius)
    return np.concatenate(
        [fill_empty_bins(v.reshape(shape))[0].ravel() for v in (means, sds)]
    )
