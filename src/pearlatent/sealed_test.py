"""The sealed test (`docs/sealed_test_protocol.md`, approved 18 December 2026), with a rehearsal mode.

What it does, per row of protocol section 2:
1. fit one PLS-DA model on the training fruit, at the frozen LVs, with the row's scaling and EPO
   (the stretch direction fitted on the healthy training fruit only, as in cross-validation);
2. score the test fruit;
3. call them at the frozen Youden cut-off (from the saved out-of-fold predictions of the 305 open
   fruit) and at 0.5;
4. report AUC with an interval from redrawing fruit, recall, precision, good fruit called bad,
   recall per grade and per cause; and for the primary row whether the AUC is at least 0.92.

**Rehearsal** (protocol section 4, step 2; the default): the three boxes of fold 1, repeat 1 of
`outer_folds.csv` (2526 A, B and I) play the sealed boxes, the other nine open boxes are the
training fruit. Check built in: this is exactly one fit of the cross-validation, so every test
prediction must equal the saved out-of-fold prediction of repeat 1 at the row's LVs. The rehearsal
says nothing about the result; it only shows that the code does what the protocol says.

**The real test** (`--sealed`, protocol section 4, step 5): training fruit are the 305 open fruit,
test fruit the sealed 2526 boxes F, J and M after Ruben's cut check. Refuses to run until the cut
decisions are complete and the sealed features exist. Not written yet: loading the features of the
sealed fruit (step 4) and part B (2425); the ResNet-18 row is added separately.

    uv run python -m pearlatent.sealed_test              # rehearsal
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score

# Protocol section 2: row -> (LVs, scaled, EPO on the stretch factor). Primary row first.
FINAL_ROWS = {
    "hugo_vae_hr_sd": (2, False, True),
    "med3d": (4, True, False),
    "tissue_features": (7, True, False),
    "ct_128_hr_sd": (2, False, True),
    "ct_32_hr_sd": (3, False, False),
}
PRIMARY = "hugo_vae_hr_sd"
AUC_THRESHOLD = (
    0.92  # protocol section 3: at or above, consistent with cross-validation
)
REHEARSAL_REPEAT, REHEARSAL_FOLD = 1, 1  # its three boxes play the sealed boxes
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 2000, 369


def saved_out_of_fold(cfg, row: str) -> tuple[np.ndarray, list[str]]:
    """Saved out-of-fold predictions (repeat, fruit) of a final row at its LVs, and the fruit order.

    Where they are: the primary row in its EPO run, CT 128³ in the audit run, the other rows in the
    PLS-DA runs without EPO (`pearlatent.runs`). All on the 305 open fruit with E21 corrected.
    """
    from pearlatent.runs import AUDIT_RUN_DIR

    if row in ("med3d", "tissue_features"):
        # Not in the audit rows: the caller re-runs that fold of the cross-validation instead.
        raise KeyError(row)
    results = cfg.path("results_dir")
    n_lv, _, epo = FINAL_ROWS[row]
    audit = results / AUDIT_RUN_DIR
    # The audit run saved all repeats and LVs of these rows: (repeat, fruit, LV).
    variant = "epo" if epo else "plain"
    array = np.load(audit / "rows" / f"{row}__{variant}.npy")
    fruit_ids = pl.read_parquet(audit / "fruit.parquet")["fruit_id"].to_list()
    return array[:, :, n_lv - 1], fruit_ids


def frozen_cutoff(cfg, row: str) -> float:
    """Youden cut-off of the row, from the mean of its 20 out-of-fold predictions (protocol section 2)."""
    from pearlatent.plsda import youden_cutoff
    from pearlatent.runs import EPO_STRETCH_RUN_DIRS, PLSDA_BINARY23_RUN_DIRS

    results = cfg.path("results_dir")
    if row == PRIMARY:
        run = results / EPO_STRETCH_RUN_DIRS[row]
    elif row in PLSDA_BINARY23_RUN_DIRS:
        run = results / PLSDA_BINARY23_RUN_DIRS[row]
    else:
        run = None
    if run is not None:
        scores = json.loads((run / "scores.json").read_text())
        if scores["n_lv"] != FINAL_ROWS[row][0]:
            raise ValueError(
                f"{row}: saved run has {scores['n_lv']} LVs, protocol says {FINAL_ROWS[row][0]}"
            )
        return float(scores["youden"]["cutoff"])
    # CT 128³ with EPO has no run of its own: from the audit rows, with the audit's labels.
    from pearlatent.runs import AUDIT_RUN_DIR

    predictions, _ = saved_out_of_fold(cfg, row)
    y = pl.read_parquet(results / AUDIT_RUN_DIR / "fruit.parquet")[
        "binary_23"
    ].to_numpy()
    return youden_cutoff(predictions.mean(axis=0), y)


def fit_and_score(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_lv: int,
    scale: bool,
    epo: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """One PLS-DA fit on the training fruit; the score of every test fruit.

    In: training features and 0/1 labels, test features, LVs, scaling, and for EPO the (healthy,
    stretch factor, real volume) of the training fruit. Out: one score per test fruit. The same
    steps as one fold of `pearlatent.plsda.cross_validated_predictions`.
    """
    from pearlatent.epo import fit_stretch_direction, remove_directions

    if epo is not None:
        healthy, stretch, volume = epo
        direction = fit_stretch_direction(x_train, healthy, stretch, volume)
        x_train = remove_directions(x_train, direction)
        x_test = remove_directions(x_test, direction)
    model = PLSRegression(n_components=n_lv, scale=scale)
    model.fit(x_train, y_train.astype(float))
    return model.predict(x_test).ravel()


def auc_interval(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """95 % interval of the AUC by redrawing test fruit with replacement (protocol section 5:
    three boxes are too few to redraw boxes). Draws with one class only are skipped."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        draw = rng.integers(0, len(y), len(y))
        if y[draw].min() != y[draw].max():
            values.append(roc_auc_score(y[draw], score[draw]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_difference(primary: np.ndarray, other: np.ndarray, y: np.ndarray) -> dict:
    """AUC of the primary row minus that of another row on the same test fruit, with a 95 %
    interval by redrawing fruit (protocol section 3: reported, not ranked)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        draw = rng.integers(0, len(y), len(y))
        if y[draw].min() != y[draw].max():
            values.append(
                roc_auc_score(y[draw], primary[draw])
                - roc_auc_score(y[draw], other[draw])
            )
    low, high = np.percentile(values, [2.5, 97.5])
    difference = roc_auc_score(y, primary) - roc_auc_score(y, other)
    return {
        "primary_minus_this": float(difference),
        "difference_low": float(low),
        "difference_high": float(high),
    }


def report_row(row: str, score: np.ndarray, test: pl.DataFrame, cutoff: float) -> dict:
    """AUC with interval, and at both cut-offs: recall, precision, good fruit called bad, recall
    per grade and per cause (protocol section 5)."""
    y = test["binary_23"].to_numpy()
    out = {
        "row": row,
        "n": len(y),
        "bad": int(y.sum()),
        "auc": float(roc_auc_score(y, score)),
    }
    out["auc_low"], out["auc_high"] = auc_interval(score, y)
    for name, threshold in (("youden", cutoff), ("0.5", 0.5)):
        called = score >= threshold
        out[f"cutoff_{name}"] = threshold
        out[f"recall_{name}"] = float(called[y == 1].mean())
        out[f"precision_{name}"] = (
            float(y[called].mean()) if called.any() else float("nan")
        )
        out[f"good_called_bad_{name}"] = float(called[y == 0].mean())
        for grade in range(4):
            part = test["defective"].to_numpy() == grade
            if part.any():
                out[f"called_bad_grade_{grade}_{name}"] = float(called[part].mean())
        for cause in ("browning only", "cavity only", "both"):
            part = (test["cause"] == cause).to_numpy() & (y == 1)
            if part.any():
                out[f"recall_{cause.replace(' ', '_')}_{name}"] = float(
                    called[part].mean()
                )
    return out


def rehearsal(cfg) -> pl.DataFrame:
    """Hold out the three boxes of fold 1, repeat 1; fit on the other nine; check and report."""
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features
    from pearlatent.fruit_table import cause
    from pearlatent.splits import assert_no_group_leakage

    fruit = model_fruit(cfg).with_columns(cause())
    folds = pl.read_csv(cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv")
    test_boxes = (
        folds.filter(
            (pl.col("repeat") == REHEARSAL_REPEAT) & (pl.col("fold") == REHEARSAL_FOLD)
        )["box"]
        .sort()
        .to_list()
    )
    is_test = fruit["box"].is_in(test_boxes).to_numpy()
    assert_no_group_leakage(
        pl.DataFrame({"box": fruit["box"], "side": np.where(is_test, "test", "train")}),
        "box",
        "side",
    )
    train, test = fruit.filter(~pl.Series(is_test)), fruit.filter(pl.Series(is_test))
    print(
        f"rehearsal: test boxes {test_boxes}: {test.height} fruit ({test['binary_23'].sum()} bad); "
        f"training {train.height} fruit"
    )

    rows, scores = [], {}
    for row, (n_lv, scale, epo) in FINAL_ROWS.items():
        x = load_features(cfg, row, fruit["fruit_id"].to_list()).astype(float)
        epo_train = (
            (
                (train["defective"] == 0).to_numpy(),
                train["stretch_factor"].to_numpy(),
                train["body_volume_cm3"].to_numpy(),
            )
            if epo
            else None
        )
        score = fit_and_score(
            x[~is_test],
            train["binary_23"].to_numpy(),
            x[is_test],
            n_lv,
            scale,
            epo_train,
        )
        print(f"{row}: {check_against_saved(cfg, row, fruit, is_test, score, x)}")
        scores[row] = score
        rows.append(report_row(row, score, test, frozen_cutoff(cfg, row)))
    y = test["binary_23"].to_numpy()
    for item in rows:
        if item["row"] != PRIMARY:
            item.update(paired_difference(scores[PRIMARY], scores[item["row"]], y))
    return pl.DataFrame(rows, infer_schema_length=None)


def check_against_saved(
    cfg,
    row: str,
    fruit: pl.DataFrame,
    is_test: np.ndarray,
    score: np.ndarray,
    x: np.ndarray,
) -> str:
    """The rehearsal fit is fold 1 of repeat 1: its scores must equal the saved out-of-fold ones."""
    try:
        saved, saved_ids = saved_out_of_fold(cfg, row)
        if saved_ids != fruit["fruit_id"].to_list():
            raise ValueError(f"{row}: fruit order of the saved run differs")
        reference = saved[REHEARSAL_REPEAT - 1, is_test]
    except KeyError:
        # Med3D and tissue features: run that one fold of the cross-validation again here.
        from pearlatent.plsda import cross_validated_predictions

        n_lv, scale, _ = FINAL_ROWS[row]
        folds = pl.read_csv(
            cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv"
        )
        one_repeat = folds.filter(pl.col("repeat") == REHEARSAL_REPEAT)
        reference = cross_validated_predictions(
            x,
            fruit["binary_23"].to_numpy(),
            fruit["box"].to_numpy(),
            one_repeat,
            scale=scale,
            max_components=n_lv,
        )[0, is_test, n_lv - 1]
    difference = float(np.abs(score - reference).max())
    if difference > 1e-6:
        raise AssertionError(
            f"{row}: rehearsal differs from the cross-validation by {difference:.2e}"
        )
    return f"matches the cross-validation (max difference {difference:.1e})"


def main(argv: list[str] | None = None) -> None:
    """Run the rehearsal and save its report; the real test is refused until step 4 exists."""
    from pearlatent.config import load_config
    from pearlatent.runs import new_run_dir, write_run_record

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sealed", action="store_true", help="the real test (not ready yet)"
    )
    args = parser.parse_args(argv)
    if args.sealed:
        raise SystemExit(
            "the real test needs Ruben's cut check and the sealed features (protocol step 3 and 4)"
        )

    cfg = load_config()
    report = rehearsal(cfg)
    out_dir = new_run_dir(cfg.path("results_dir"), "sealed_test_rehearsal")
    report.write_parquet(out_dir / "report.parquet")
    write_run_record(
        out_dir,
        {
            "what": "rehearsal of the sealed test on open boxes (protocol section 4, step 2)",
            "test_boxes": f"fold {REHEARSAL_FOLD} of repeat {REHEARSAL_REPEAT}",
            "rows": {k: list(v) for k, v in FINAL_ROWS.items()},
            "auc_threshold": AUC_THRESHOLD,
            "bootstrap": {
                "resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "unit": "fruit",
            },
        },
        root=cfg.root,
    )
    primary = report.filter(pl.col("row") == PRIMARY).row(0, named=True)
    side = "at or above" if primary["auc"] >= AUC_THRESHOLD else "below"
    print(
        f"\nprimary row: AUC {primary['auc']:.3f} ({primary['auc_low']:.3f} to {primary['auc_high']:.3f}), "
        f"{side} {AUC_THRESHOLD} (rehearsal only, means nothing)"
    )
    print(f"-> {out_dir.name}")


if __name__ == "__main__":
    main()
