"""N-way PLS-DA on `binary_23`, three latent inputs, with and without EPO (6 December 2026).

Everything as the PLS-DA rows (`pearlatent.epo_stretch_run`): the same 315 fruit, 20 repeats of
the 4-fold box cross-validation, centring only, and the same stretch EPO inside every fold. Only
the model changes, from ordinary PLS on the unfolded features to N-PLS.

| Input | Ways of one fruit |
|---|---|
| `hugo_vae` | x × y × z, 32 × 32 × 32 |
| `hugo_vae_hr` | height × ring, 20 × 8 |
| `hugo_vae_hr_sd` | statistic (mean, SD) × height × ring, 2 × 20 × 8 |

Saved per input in `results/<run_id>_npls_binary23_<input>[_epo_stretch]/`: `predictions.npy`
(repeats, fruit, LVs), `fruit.parquet` (the fruit in that order), `curves.parquet` (RMSECV per
number of LVs) and `run.json`. No number of LVs is chosen here: Ruben chooses it on the curves
(notebook 25).

    uv run python -m pearlatent.npls_run
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl

SHAPES = {
    "hugo_vae": (32, 32, 32),
    "hugo_vae_hr": (20, 8),
    "hugo_vae_hr_sd": (2, 20, 8),
}


def run_name(row: str, epo: bool) -> str:
    """Name of the run folder, without the time stamp."""
    return f"npls_binary23_{row}" + ("_epo_stretch" if epo else "")


def main() -> None:
    """Cross-validate and save the six runs."""
    from pearlatent.config import load_config
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.npls import RANDOM_STARTS, SEED
    from pearlatent.plsda import (
        MAX_COMPONENTS,
        cross_validated_predictions,
        mean_squared_errors,
    )
    from pearlatent.runs import new_run_dir, write_run_record

    cfg = load_config()
    fruit = model_fruit(cfg)
    y = fruit["binary_23"].to_numpy()
    folds = pl.read_csv(cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv")
    stretch = (
        (fruit["defective"] == 0).to_numpy(),
        fruit["stretch_factor"].to_numpy(),
        fruit["body_volume_cm3"].to_numpy(),
    )
    for row, shape in SHAPES.items():
        x = load_features(cfg, row, fruit["fruit_id"].to_list()).astype(float)
        for epo in (False, True):
            start = time.time()
            predictions = cross_validated_predictions(
                x,
                y,
                fruit["box"].to_numpy(),
                folds,
                scale=False,
                epo_stretch=stretch if epo else None,
                npls_shape=shape,
            )
            rmsecv = np.sqrt(mean_squared_errors(predictions, y).mean(axis=0))
            out_dir = new_run_dir(cfg.path("results_dir"), run_name(row, epo))
            np.save(out_dir / "predictions.npy", predictions)
            fruit.select(
                "fruit_id", "box", "defective", "browning", "cavity", "binary_23"
            ).write_parquet(out_dir / "fruit.parquet")
            pl.DataFrame(
                {"n_lv": np.arange(1, MAX_COMPONENTS + 1), "rmsecv": rmsecv}
            ).write_parquet(out_dir / "curves.parquet")
            write_run_record(
                out_dir,
                {
                    "what": "N-PLS1 on binary_23, design A",
                    "representation": row,
                    "ways": shape,
                    "epo": "stretch direction at equal real volume, healthy training "
                    "fruit, per fold"
                    if epo
                    else None,
                    "scale": False,
                    "n_fruit": fruit.height,
                    "folds": "derived/outer_folds_20/outer_folds.csv",
                    "random_starts": RANDOM_STARTS,
                    "seed": SEED,
                },
                root=cfg.root,
            )
            print(
                f"{out_dir.name} ({time.time() - start:.0f} s)\n  RMSECV, LV 1 to "
                f"{MAX_COMPONENTS}: " + " ".join(f"{v:.3f}" for v in rmsecv),
                flush=True,
            )


if __name__ == "__main__":
    main()
