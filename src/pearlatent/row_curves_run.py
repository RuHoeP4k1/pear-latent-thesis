"""Error curves of every model row on the current fruit list (14 December 2026).

Why: the exclusion list changed (`docs/outlier_rule.md`, section 11), so every row is fitted
again and Ruben chooses the latent variables (LVs) again on these curves, before any test box
is opened. Nothing is chosen here.

Per row: 20 repeats of the 4-fold box cross-validation on the open 2526 fruit, 1 to 15 LVs,
`binary_23`, centring and EPO inside the fold as in the earlier runs. Written to
`results/<run_id>_row_curves/`: `fruit.parquet` (order of every array), `<row>__<plain or
epo>.npy` (repeat, fruit, LVs), `curves.parquet` (RMSECV from the mean PRESS) and `run.json`.

    uv run python -m pearlatent.row_curves_run
"""

from __future__ import annotations

import numpy as np
import polars as pl

# (row, scale the features, with EPO). The scaling per row is the one of notebook 08.
ROWS = (
    ("hugo_vae", False, False),
    ("hugo_vae", False, True),
    ("hugo_vae_hr", False, False),
    ("hugo_vae_hr", False, True),
    ("hugo_vae_hr_sd", False, False),
    ("hugo_vae_hr_sd", False, True),
    ("ct_32", False, False),
    ("ct_32_hr", False, False),
    ("ct_32_hr_sd", False, False),
    ("ct_32_hr_sd", False, True),
    ("ct_128_hr_sd", False, False),
    ("ct_128_hr_sd", False, True),
    ("tissue_features", True, False),
    ("med3d", True, False),
    ("random_init_hr_sd", False, True),
)


def main() -> None:
    """Fit all rows and save predictions and curves (about 2 minutes on the Mac)."""
    from pearlatent.config import load_config
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.plsda import MAX_COMPONENTS, cross_validated_predictions
    from pearlatent.runs import new_run_dir, write_run_record

    cfg = load_config()
    folds = pl.read_csv(cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv")
    fruit = model_fruit(cfg)
    ids, y = fruit["fruit_id"].to_list(), fruit["binary_23"].to_numpy()
    boxes = fruit["box"].to_numpy()
    nuisance = (
        fruit["defective"].to_numpy() == 0,
        fruit["stretch_factor"].to_numpy(),
        fruit["body_volume_cm3"].to_numpy(),
    )
    out = new_run_dir(cfg.path("results_dir"), "row_curves")
    fruit.write_parquet(out / "fruit.parquet")
    curves = []
    for row, scale, epo in ROWS:
        x = load_features(cfg, row, ids).astype(float)
        # A row with few features cannot have more LVs than features.
        n_lv = min(MAX_COMPONENTS, x.shape[1])
        predictions = cross_validated_predictions(
            x, y, boxes, folds, scale, n_lv, epo_stretch=nuisance if epo else None
        )
        np.save(out / f"{row}__{'epo' if epo else 'plain'}.npy", predictions)
        rmsecv = np.sqrt(((predictions - y[None, :, None]) ** 2).mean(axis=(0, 1)))
        curves.append(
            pl.DataFrame({"n_lv": np.arange(1, n_lv + 1), "rmsecv": rmsecv}).select(
                pl.lit(row).alias("row"), pl.lit(epo).alias("epo"), "n_lv", "rmsecv"
            )
        )
    pl.concat(curves, how="vertical_relaxed").write_parquet(out / "curves.parquet")
    write_run_record(
        out,
        {
            "what": "error curves of every row, current fruit list",
            "n_fruit": fruit.height,
            "rows": ROWS,
            "folds": "derived/outer_folds_20/outer_folds.csv",
        },
        root=cfg.root,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
