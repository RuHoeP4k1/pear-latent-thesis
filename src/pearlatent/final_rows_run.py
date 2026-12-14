"""Save the PLS-DA rows without EPO on the current fruit list, at Ruben's LVs (14 December 2026).

Replaces the button of notebook 08 after a change of the fruit list. Reads the predictions of
`pearlatent.row_curves_run`, takes the column of the chosen latent variables (LVs) and writes one
run per row in the format of notebook 08 (`predictions.parquet`, `curves.parquet`, `scores.json`,
`run.json`). The rows with EPO follow with `pearlatent.epo_stretch_run`, which reads these runs.

    uv run python -m pearlatent.final_rows_run

Then put the printed folder names in `pearlatent.runs`.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

# LVs per row without EPO: Ruben, by eye on the curves of the 305 fruit, 14 December 2026.
# All as before, except Med3D (7 to 4).
N_LV = {
    "hugo_vae": 4,
    "ct_32": 5,
    "tissue_features": 7,
    "med3d": 4,
    "hugo_vae_hr": 3,
    "ct_32_hr": 3,
    "hugo_vae_hr_sd": 3,
    "ct_32_hr_sd": 3,
}


def main() -> None:
    """Write one run per row and print the folder names."""
    from pearlatent.config import load_config
    from pearlatent.plsda import (
        CUTOFF,
        box_bootstrap_auc,
        classification_scores,
        mean_squared_errors,
        youden_cutoff,
    )
    from pearlatent.row_curves_run import ROWS
    from pearlatent.runs import latest_run_dir, new_run_dir, write_run_record

    cfg = load_config()
    results = cfg.path("results_dir")
    source = latest_run_dir(results, "row_curves")
    fruit = pl.read_parquet(source / "fruit.parquet")
    y, grade = fruit["binary_23"].to_numpy(), fruit["defective"].to_numpy()
    boxes = fruit["box"].to_numpy()
    scaled = {row: scale for row, scale, _ in ROWS}
    print(f"{source.name}: {fruit.height} fruit")

    for row, n_lv in N_LV.items():
        predictions = np.load(source / f"{row}__plain.npy")
        mean = predictions[:, :, n_lv - 1].mean(axis=0)
        cutoff = youden_cutoff(mean, y)
        scores = classification_scores(mean, y, grade, cutoff=CUTOFF)
        scores["youden"] = {
            "cutoff": cutoff,
            **classification_scores(mean, y, grade, cutoff=cutoff),
        }
        low, high, _ = box_bootstrap_auc(mean, y, boxes)
        scores |= {"auc_box_bootstrap_95": [low, high], "n_lv": n_lv}

        mse = mean_squared_errors(predictions, y)  # (repeats, LVs)
        lvs = np.arange(1, mse.shape[1] + 1)
        curves = pl.concat(
            [
                pl.DataFrame({"n_lv": lvs, "error": np.sqrt(values)}).with_columns(
                    curve=pl.lit(name), repeat=pl.lit(repeat, dtype=pl.Int64)
                )
                for name, repeat, values in [
                    *(("RMSECV, one repeat", r + 1, m) for r, m in enumerate(mse)),
                    ("RMSECV, mean PRESS", 0, mse.mean(axis=0)),
                ]
            ]
        )
        out = new_run_dir(results, f"plsda_binary23_{row}")
        fruit.select(
            "fruit_id",
            "box",
            "defective",
            "browning",
            "cavity",
            "cause",
            "binary_23",
        ).with_columns(
            prediction=mean,
            called_positive=mean >= CUTOFF,
            called_positive_youden=mean >= cutoff,
        ).write_parquet(out / "predictions.parquet")
        curves.write_parquet(out / "curves.parquet")
        (out / "scores.json").write_text(json.dumps(scores, indent=2))
        write_run_record(
            out,
            {
                "what": "PLS-DA on binary_23, design A, 12 open 2526 boxes",
                "representation": row,
                "source_run": source.name,
                "n_fruit": fruit.height,
                "n_lv_chosen": n_lv,
                "lv_rule": "elbow of the mean RMSECV curve, chosen by Ruben by eye",
                "scale": scaled[row],
                "cutoff": CUTOFF,
                "cutoff_youden": cutoff,
                "folds": "derived/outer_folds_20/outer_folds.csv",
                "bootstrap_seed": 369,
            },
            root=cfg.root,
        )
        print(
            f'    "{row}": "{out.name}",  # AUC {scores["auc"]:.3f} ({low:.3f} to {high:.3f})'
        )


if __name__ == "__main__":
    main()
