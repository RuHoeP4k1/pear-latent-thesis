"""Three ordered PLS-DA models on the primary row: grade >= 1, >= 2, >= 3 (18 December 2026).

Ruben, 18 December 2026: the ordinal model of notebook 12 starts from the `binary_23` score,
which was only trained to separate grades 0 + 1 from 2 + 3, so it was never asked to tell grade 0
from grade 1. Ordered binary models keep the order of the grades and give each step its own
model: P(grade >= 1), P(grade >= 2), P(grade >= 3). Start simple: the primary row only (latent
height-radius mean + SD, EPO on the stretch factor), no LV choice here. Ruben chooses the LVs of
each model at the elbow of its RMSECV curve (notebook 28).

Same fruit (305), folds (20 repeats of the 4-fold box cross-validation), centring only and EPO as
the saved primary run (`pearlatent.epo_stretch_run`). The EPO direction is fitted on healthy
training fruit (grade 0), whatever the target. The >= 2 model is fitted again as a check: at the
primary row's 2 LVs it must reproduce the saved prediction.

Written to `results/<run_id>_ordered_binary_hugo_vae_hr_sd_epo_stretch/`:
`predictions.npy` (target, repeat, fruit, LV; targets in the order of `THRESHOLDS`),
`curves.parquet` (target, n_lv, rmsecv, rmse of no model), `fruit.parquet`, `run.json`.

    uv run python -m pearlatent.ordered_binary_run
"""

from __future__ import annotations

import numpy as np
import polars as pl

ROW = "hugo_vae_hr_sd"
THRESHOLDS = (1, 2, 3)  # target k: defective grade >= k


def main() -> None:
    """Cross-validate the three ordered targets on the primary row and save one run."""
    from pearlatent.config import load_config
    from pearlatent.epo_stretch_run import FINAL_N_LV, model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.plsda import (
        MAX_COMPONENTS,
        cross_validated_predictions,
        mean_squared_errors,
    )
    from pearlatent.runs import EPO_STRETCH_RUN_DIRS, new_run_dir, write_run_record

    cfg = load_config()
    results = cfg.path("results_dir")
    fruit = model_fruit(cfg)
    fruit_ids = fruit["fruit_id"].to_list()
    grade = fruit["defective"].to_numpy()
    boxes = fruit["box"].to_numpy()
    folds = pl.read_csv(cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv")
    epo_stretch = (
        (fruit["defective"] == 0).to_numpy(),
        fruit["stretch_factor"].to_numpy(),
        fruit["body_volume_cm3"].to_numpy(),
    )
    saved = pl.read_parquet(results / EPO_STRETCH_RUN_DIRS[ROW] / "predictions.parquet")
    if saved["fruit_id"].to_list() != fruit_ids:
        raise ValueError("fruit order differs from the saved primary run")

    x = load_features(cfg, ROW, fruit_ids).astype(float)
    n_components = min(MAX_COMPONENTS, x.shape[1])
    all_predictions, curve_rows = [], []
    for k in THRESHOLDS:
        y = (grade >= k).astype(int)
        predictions = cross_validated_predictions(
            x,
            y,
            boxes,
            folds,
            scale=False,
            max_components=n_components,
            epo_stretch=epo_stretch,
        )
        all_predictions.append(predictions)
        rmsecv = np.sqrt(mean_squared_errors(predictions, y).mean(axis=0))
        no_model = float(y.std())  # every fruit predicted at the class share
        for n_lv, value in enumerate(rmsecv, start=1):
            curve_rows.append(
                {
                    "target": f">= {k}",
                    "n_lv": n_lv,
                    "rmsecv": float(value),
                    "rmse_no_model": no_model,
                }
            )
        print(
            f"grade >= {k}: {int(y.sum())} of {y.size} positive; RMSECV LV 1 to 8 "
            + " ".join(f"{v:.3f}" for v in rmsecv[:8])
            + f"; no model {no_model:.3f}; lowest at {int(np.argmin(rmsecv)) + 1}"
        )

    # Check: the >= 2 model at the primary row's LVs reproduces the saved run.
    n_lv = FINAL_N_LV[ROW]
    again = all_predictions[THRESHOLDS.index(2)][:, :, n_lv - 1].mean(axis=0)
    max_diff = float(np.abs(again - saved["prediction"].to_numpy()).max())
    print(
        f"check >= 2 at {n_lv} LVs against the saved run: max difference {max_diff:.2e}"
    )
    if max_diff > 1e-8:
        raise ValueError("the >= 2 model does not reproduce the saved primary run")

    out_dir = new_run_dir(results, f"ordered_binary_{ROW}_epo_stretch")
    np.save(out_dir / "predictions.npy", np.stack(all_predictions))
    pl.DataFrame(curve_rows).write_parquet(out_dir / "curves.parquet")
    fruit.select("fruit_id", "box", "defective", "browning", "cavity").write_parquet(
        out_dir / "fruit.parquet"
    )
    write_run_record(
        out_dir,
        {
            "what": "ordered PLS-DA, one model per step: defective grade >= 1, >= 2, >= 3",
            "representation": ROW,
            "thresholds": list(THRESHOLDS),
            "predictions_axes": ["target", "repeat", "fruit", "n_lv"],
            "n_fruit": len(fruit_ids),
            "epo": "stretch direction at equal real volume, healthy training fruit, per fold",
            "scale": False,
            "folds": "derived/outer_folds_20/outer_folds.csv",
            "check_ge2_against": EPO_STRETCH_RUN_DIRS[ROW],
            "check_ge2_max_difference": max_diff,
            "n_lv": "not chosen here; Ruben, on the curves (notebook 28)",
        },
        root=cfg.root,
    )
    print(f"-> {out_dir.name}")


if __name__ == "__main__":
    main()
