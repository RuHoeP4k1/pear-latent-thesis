"""Run the audit of 14 December 2026 on the open boxes and save every prediction.

The open 2526 fruit of the current list (305 since the cut check of 14 December), same 20 × 4 box folds and same centring as the final rows; the sealed
fruit are not loaded. No choice is made here: the latent variables (LVs) of the new rows are
chosen by Ruben on the curves in notebook 26.

Written to `results/<run_id>_audit/`:

| File | What |
|---|---|
| `fruit.parquet` | the fruit, in the order of every array: grades, box, size, air fraction |
| `rows/<row>__<plain or epo>.npy` | predictions (repeat, fruit, 1 to 15 LVs), `binary_23` |
| `classifiers.parquet`, `settings.parquet` | nested PLS, ridge, logistic, SVM on six rows |
| `epo_variants.parquet` | the final latent row with the EPO direction fitted in four ways |
| `defect_type/<row>.npy`, `defect_type_fruit.parquet` | browning against cavity, 1 to 5 LVs |
| `transfer_2425.parquet` | scores of the final rows on Hugo's 2425 validation fruit |
| `checks.json` | shuffled labels, excluded volumes, rot row, reproduction of the saved rows |

    uv run python -m pearlatent.audit_run
"""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl

# Rows computed with and without EPO, so that no row gets a correction another did not.
GRID_ROWS = (
    "hugo_vae_hr_sd",
    "ct_128_hr_sd",
    "ct_32_hr_sd",
    "random_init_hr_sd",
    "hugo_vae",
    "ct_32",
    "random_init",
)
# The final rows: LVs, scaling and EPO as saved (`docs/methods_plsda.md`, section 25).
FINAL_ROWS = {
    "hugo_vae_hr_sd": (2, False, True),
    "hugo_vae": (3, False, True),
    "ct_32_hr_sd": (3, False, False),
    "ct_32": (5, False, False),
    "tissue_features": (7, True, False),
    "med3d": (4, True, False),
}
PRIMARY = "hugo_vae_hr_sd"
N_SHUFFLES = 100
SHUFFLE_REPEATS = 3  # of the 20 repeats, to keep the shuffles to about a minute
SEED = 369


def main() -> None:
    """Compute and save all checks (a few minutes on the Mac)."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.metrics import roc_auc_score

    from pearlatent.audit import (
        EPO_VARIANTS,
        compare_classifiers,
        predictions_with_direction,
        shuffle_within_boxes,
    )
    from pearlatent.config import load_config
    from pearlatent.epo import fit_stretch_direction, remove_directions
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.fruit_table import drop_faulty_volumes, open_fruit
    from pearlatent.nuisance import within_box_auc
    from pearlatent.plsda import (
        MAX_COMPONENTS,
        cross_validated_predictions,
        youden_cutoff,
    )
    from pearlatent.runs import (
        EPO_STRETCH_RUN_DIRS,
        PLSDA_BINARY23_RUN_DIRS,
        REAL_SIZE_RUN_DIR,
        new_run_dir,
        write_run_record,
    )

    start = time.time()
    cfg = load_config()
    derived, results = cfg.path("derived_dir"), cfg.path("results_dir")
    folds = pl.read_csv(derived / "outer_folds_20" / "outer_folds.csv")
    fruit = model_fruit(cfg)
    ids = fruit["fruit_id"].to_list()
    fruit = fruit.with_columns(
        air_fraction=pl.Series(load_features(cfg, "tissue_features", ids)[:, 0])
    )
    y, grade = fruit["binary_23"].to_numpy(), fruit["defective"].to_numpy()
    boxes = fruit["box"].to_numpy()
    stretch = fruit["stretch_factor"].to_numpy()
    volume = fruit["body_volume_cm3"].to_numpy()
    nuisance = (grade == 0, stretch, volume)

    out = new_run_dir(results, "audit")
    (out / "rows").mkdir()
    (out / "defect_type").mkdir()
    fruit.write_parquet(out / "fruit.parquet")
    checks: dict = {}

    print("\n1. Rows with and without EPO")
    for row in GRID_ROWS:
        x = load_features(cfg, row, ids).astype(float)
        for name, epo in (("plain", None), ("epo", nuisance)):
            predictions = cross_validated_predictions(
                x, y, boxes, folds, False, MAX_COMPONENTS, epo_stretch=epo
            )
            np.save(out / "rows" / f"{row}__{name}.npy", predictions)

    print("\n2. Classifiers with nested settings, and reproduction of the saved rows")
    scores, settings = [], []
    checks["reproduction_largest_difference"] = {}
    for row, (n_lv, scale, with_epo) in FINAL_ROWS.items():
        x = load_features(cfg, row, ids).astype(float)
        epo = nuisance if with_epo else None
        fixed = cross_validated_predictions(
            x, y, boxes, folds, scale, n_lv, epo_stretch=epo
        )[:, :, -1]
        saved_dir = (EPO_STRETCH_RUN_DIRS if with_epo else PLSDA_BINARY23_RUN_DIRS)[row]
        saved = pl.read_parquet(results / saved_dir / "predictions.parquet")
        if saved["fruit_id"].to_list() != ids:
            raise ValueError(f"{row}: fruit order differs from the saved run")
        checks["reproduction_largest_difference"][row] = float(
            np.abs(fixed.mean(axis=0) - saved["prediction"].to_numpy()).max()
        )
        nested, choices = compare_classifiers(x, y, boxes, folds, scale, epo, SEED)
        settings.append(choices.with_columns(row=pl.lit(row)))
        for model, values in {"PLS, LVs by eye": fixed, **nested}.items():
            single = [roc_auc_score(y, v) for v in values]
            scores.append(
                pl.DataFrame(
                    {"fruit_id": ids, "score": values.mean(axis=0)}
                ).with_columns(
                    row=pl.lit(row),
                    model=pl.lit(model),
                    mean_single_repeat_auc=pl.lit(float(np.mean(single))),
                )
            )
        print(f"  {row}: {time.time() - start:.0f} s")
    pl.concat(scores).write_parquet(out / "classifiers.parquet")
    pl.concat(settings).write_parquet(out / "settings.parquet")

    print("\n3. EPO direction fitted in four ways")
    x = load_features(cfg, PRIMARY, ids).astype(float)
    n_lv = FINAL_ROWS[PRIMARY][0]
    variants = {
        v: predictions_with_direction(
            v, x, y, grade, stretch, volume, boxes, folds, n_lv
        ).mean(axis=0)
        for v in EPO_VARIANTS
    }
    pl.DataFrame({"fruit_id": ids, **variants}).write_parquet(
        out / "epo_variants.parquet"
    )

    print("\n4. Labels shuffled within boxes")
    few = folds.filter(pl.col("repeat") <= SHUFFLE_REPEATS)
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(N_SHUFFLES):
        # Only the labels of the fit change; the EPO keeps the true healthy fruit.
        y_shuffled = shuffle_within_boxes(y, boxes, rng)
        p = cross_validated_predictions(
            x, y_shuffled, boxes, few, False, n_lv, epo_stretch=nuisance
        )[:, :, -1].mean(axis=0)
        null.append(within_box_auc(p, y_shuffled, boxes))
    checks["shuffled_within_box_auc"] = null

    print("\n5. Excluded volumes back in; fruit with browning 3 and cavity 3 out")
    sizes = pl.read_parquet(derived / REAL_SIZE_RUN_DIR / "real_size.parquet").select(
        "fruit_id", "stretch_factor", "body_volume_cm3"
    )
    everything = (
        open_fruit(cfg)
        .filter(pl.col("season") == "2526")
        .join(sizes, on="fruit_id", how="left", validate="1:1")
    )
    not_rot = fruit.filter(~((pl.col("browning") == 3) & (pl.col("cavity") == 3)))
    for name, table in (("all_volumes", everything), ("without_b3c3", not_rot)):
        g = table["defective"].to_numpy()
        p = cross_validated_predictions(
            load_features(cfg, PRIMARY, table["fruit_id"].to_list()).astype(float),
            (g >= 2).astype(int),
            table["box"].to_numpy(),
            folds,
            False,
            n_lv,
            epo_stretch=(
                g == 0,
                table["stretch_factor"].to_numpy(),
                table["body_volume_cm3"].to_numpy(),
            ),
        )[:, :, -1].mean(axis=0)
        checks[name] = {
            "fruit": table.height,
            "auc": float(roc_auc_score(g >= 2, p)),
        }
        print(f"  {name}: {checks[name]}")

    print("\n6. Browning >= 2 without cavity (1) against cavity >= 2 (0)")
    browning_only = (pl.col("browning") >= 2) & (pl.col("cavity") == 0)
    typed = fruit.filter(browning_only | (pl.col("cavity") >= 2)).with_columns(
        is_browning=browning_only.cast(pl.Int8)
    )
    typed.write_parquet(out / "defect_type_fruit.parquet")
    print(f"  {fruit.height} fruit in, {typed.height} kept")
    for row in (PRIMARY, "ct_128_hr_sd", "ct_32_hr_sd", "med3d", "tissue_features"):
        # No EPO: there is no healthy fruit among these to fit it on.
        predictions = cross_validated_predictions(
            load_features(cfg, row, typed["fruit_id"].to_list()).astype(float),
            typed["is_browning"].to_numpy(),
            typed["box"].to_numpy(),
            folds,
            FINAL_ROWS.get(row, (0, False))[1],
            5,
        )
        np.save(out / "defect_type" / f"{row}.npy", predictions)

    print("\n7. Final rows on Hugo's 2425 validation fruit")
    split = pl.read_csv(derived / "hugo_vae_split_2425" / "hugo_vae_split_2425.csv")
    validation = split.filter(pl.col("hugo_split") == "validation")
    other = drop_faulty_volumes(
        open_fruit(cfg).join(validation.select("fruit_id"), on="fruit_id", how="semi"),
        derived / "volume_decisions.csv",
    )
    print(
        f"  {validation.height} validation fruit, {other.height} after faulty volumes"
    )
    moved = []
    for row, (n_lv_row, scale, with_epo) in FINAL_ROWS.items():
        x_fit = load_features(cfg, row, ids).astype(float)
        x_new = load_features(cfg, row, other["fruit_id"].to_list()).astype(float)
        inside = cross_validated_predictions(
            x_fit,
            y,
            boxes,
            folds,
            scale,
            n_lv_row,
            epo_stretch=nuisance if with_epo else None,
        )[:, :, -1].mean(axis=0)
        if with_epo:
            # The direction comes from 2526; a 2425 fruit needs no size of its own.
            direction = fit_stretch_direction(x_fit, *nuisance)
            x_fit = remove_directions(x_fit, direction)
            x_new = remove_directions(x_new, direction)
        model = PLSRegression(n_components=n_lv_row, scale=scale).fit(
            x_fit, y.astype(float)
        )
        moved.append(
            other.select("fruit_id", "storage", "browning", "cavity", "defective")
            .with_columns(score=pl.Series(model.predict(x_new).ravel()))
            .with_columns(
                row=pl.lit(row),
                cutoff_youden_2526=pl.lit(youden_cutoff(inside, y)),
                median_good_2526=pl.lit(float(np.median(inside[y == 0]))),
                good_called_bad_2526=pl.lit(
                    float((inside[y == 0] >= youden_cutoff(inside, y)).mean())
                ),
            )
        )
    pl.concat(moved).write_parquet(out / "transfer_2425.parquet")

    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    write_run_record(
        out,
        {
            "what": "audit of the modelling choices, open 2526 boxes",
            "fruit": fruit.height,
            "folds": "derived/outer_folds_20/outer_folds.csv",
            "grid_rows": GRID_ROWS,
            "final_rows": FINAL_ROWS,
            "shuffles": N_SHUFFLES,
            "shuffle_repeats": SHUFFLE_REPEATS,
            "seed": SEED,
        },
        root=cfg.root,
    )
    print(f"\nwrote {out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
