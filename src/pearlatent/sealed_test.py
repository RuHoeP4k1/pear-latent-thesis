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

**The real test** (`--sealed --go`, protocol section 4, step 5): one fit per row on the 305 open
fruit; test fruit are the sealed fruit, features from `pearlatent.sealed_features`. Reported apart,
never pooled:
- part A, the main test: 2526 boxes F, J, M after Ruben's cut check (76 fruit); the 0.92 threshold
  applies to the primary row here only;
- part A without the cut check (87 fruit);
- part B: Hugo's 2425 test fruit after the cut check (62), also per storage group, and without the
  cut check (66). No threshold: the 2425 cut-off is already known not to transfer
  (`docs/methods_plsda.md`, section 24), so only the AUC (the ranking) is read there.
The labels of the sealed fruit are read only inside this mode. It refuses to run without `--go`
(Ruben says go), with an incomplete cut list, without the trained ResNet-18, or when a sealed test run
exists already (the protocol allows one run; after an error, remove the failed run folder and write the
reason down).

**ResNet-18** (`pearlatent.resnet_final`): not fitted here; the real test loads the one network trained on the
open boxes. The rehearsal loads the network of fold 1 of the cross-validation run, which held out the same three
boxes, so its probabilities must equal the saved out-of-fold ones up to the difference between the GPU
and this CPU.

    uv run python -m pearlatent.sealed_test              # rehearsal
    uv run python -m pearlatent.sealed_test --sealed --go
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score

from pearlatent.resnet_final import CV_RUN, ROW, final_run, predict, resnet_cutoff

# Protocol section 2: row -> (LVs, scaled, EPO on the stretch factor). Primary row first.
FINAL_ROWS = {
    "hugo_vae_hr_sd": (2, False, True),
    "med3d": (4, True, False),
    "tissue_features": (7, True, False),
    "ct_128_hr_sd": (2, False, True),
    "ct_32_hr_sd": (3, False, False),
}
PRIMARY = "hugo_vae_hr_sd"
# Protocol section 7: a check beside the Med3D row, same LVs and scaling, with EPO. Kept out of
# FINAL_ROWS so that the main comparison (notebook 29) stays the approved rows.
CHECK_ROWS = {"med3d_epo": (4, True, True)}
TESTED_ROWS = {**FINAL_ROWS, **CHECK_ROWS}
FEATURES_OF = {"med3d_epo": "med3d"}  # rows that use the features of another row
AUC_THRESHOLD = (
    0.92  # protocol section 3: at or above, consistent with cross-validation
)
REHEARSAL_REPEAT, REHEARSAL_FOLD = 1, 1
RESNET_TOLERANCE = (
    1e-3  # probability, GPU against CPU; fixed before the first rehearsal
)
SEALED_FEATURES_RUN = "sealed/features/20261218T140907Z_sealed_features"
CUT_DECISIONS = (
    "sealed/cut_check/cut_decisions.csv"  # its three boxes play the sealed boxes
)
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 2000, 369


def saved_out_of_fold(cfg, row: str) -> tuple[np.ndarray, list[str]]:
    """Saved out-of-fold predictions (repeat, fruit) of a final row at its LVs, and the fruit order.

    Where they are: the primary row in its EPO run, CT 128³ in the audit run, the other rows in the
    PLS-DA runs without EPO (`pearlatent.runs`). All on the 305 open fruit with E21 corrected.
    """
    from pearlatent.runs import AUDIT_RUN_DIR

    if row in ("med3d", "med3d_epo", "tissue_features"):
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
    from pearlatent.runs import (
        EPO_STRETCH_RUN_DIRS,
        MED3D_EPO_RUN_DIR,
        PLSDA_BINARY23_RUN_DIRS,
    )

    results = cfg.path("results_dir")
    if row == "med3d_epo":
        run = results / MED3D_EPO_RUN_DIR
    elif row == PRIMARY:
        run = results / EPO_STRETCH_RUN_DIRS[row]
    elif row in PLSDA_BINARY23_RUN_DIRS:
        run = results / PLSDA_BINARY23_RUN_DIRS[row]
    else:
        run = None
    if run is not None:
        scores = json.loads((run / "scores.json").read_text())
        if scores["n_lv"] != TESTED_ROWS[row][0]:
            raise ValueError(
                f"{row}: saved run has {scores['n_lv']} LVs, protocol says {TESTED_ROWS[row][0]}"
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
    for row, (n_lv, scale, epo) in TESTED_ROWS.items():
        x = load_features(
            cfg, FEATURES_OF.get(row, row), fruit["fruit_id"].to_list()
        ).astype(float)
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
    scores[ROW] = rehearse_resnet(cfg, test)
    rows.append(report_row(ROW, scores[ROW], test, resnet_cutoff(cfg)))
    y = test["binary_23"].to_numpy()
    for item in rows:
        if item["row"] != PRIMARY:
            item.update(paired_difference(scores[PRIMARY], scores[item["row"]], y))
    return pl.DataFrame(rows, infer_schema_length=None)


def rehearse_resnet(cfg, test: pl.DataFrame) -> np.ndarray:
    """Probabilities of the fold 1 network for the rehearsal boxes; must equal the saved ones."""
    from pearlatent.resnet_baseline import FOLD_REPEAT
    from pearlatent.runs import RESNET_RUN_DIRS

    if FOLD_REPEAT != REHEARSAL_REPEAT:
        raise AssertionError("the ResNet-18 was trained on another partition")
    run = cfg.path("results_dir") / RESNET_RUN_DIRS[CV_RUN]
    score = predict(cfg, run / f"best_fold{REHEARSAL_FOLD}.pth", test)
    saved = pl.read_parquet(run / "oof_predictions.parquet").filter(
        pl.col("outer_fold") == REHEARSAL_FOLD
    )
    both = test.select("fruit_id").join(
        saved, on="fruit_id", how="left", validate="1:1", maintain_order="left"
    )
    if both["probability"].null_count() or saved.height != test.height:
        raise AssertionError(f"{ROW}: not the fruit of fold {REHEARSAL_FOLD}")
    difference = float(np.abs(score - both["probability"].to_numpy()).max())
    if difference > RESNET_TOLERANCE:
        raise AssertionError(
            f"{ROW}: rehearsal differs from the saved run by {difference:.2e}"
        )
    print(f"{ROW}: matches the saved run (max difference {difference:.1e})")
    return score


def epo_inputs(train: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(healthy, stretch factor, real volume) of the training fruit, for the stretch EPO."""
    return (
        (train["defective"] == 0).to_numpy(),
        train["stretch_factor"].to_numpy(),
        train["body_volume_cm3"].to_numpy(),
    )


def sealed_test_features(cfg, row: str, fruit_ids: list[str]) -> np.ndarray:
    """Features of sealed fruit for one row, in the order of `fruit_ids` (`pearlatent.sealed_features`)."""
    run = cfg.path("derived_dir") / SEALED_FEATURES_RUN
    manifest = pl.read_parquet(run / "manifest.parquet").with_row_index("position")
    order = pl.DataFrame({"fruit_id": fruit_ids}).join(
        manifest.select("fruit_id", "position"), on="fruit_id", how="left"
    )
    if order["position"].null_count():
        raise ValueError(f"{row}: some test fruit have no sealed features")
    positions = order["position"].to_numpy()
    if row == "tissue_features":
        from pearlatent.tissue_features import FEATURE_NAMES

        table = pl.read_parquet(run / "tissue_features.parquet")
        table = pl.DataFrame({"fruit_id": fruit_ids}).join(
            table, on="fruit_id", how="left"
        )
        return table.select(FEATURE_NAMES).to_numpy().astype(float)
    return np.load(run / f"{row}.npy")[positions].astype(float)


def sealed_fruit_with_labels(cfg) -> pl.DataFrame:
    """The 153 sealed fruit with grades, `binary_23`, cause, storage group and Ruben's cut decision.

    Reads the labels of the sealed fruit: only called by the real test.
    """
    from pearlatent.fruit_table import cause
    from pearlatent.labels import load_labels

    derived = cfg.path("derived_dir")
    manifest = pl.read_parquet(derived / SEALED_FEATURES_RUN / "manifest.parquet")
    decisions = pl.read_csv(
        derived / CUT_DECISIONS, schema_overrides={"decision": pl.String}
    )
    undecided = decisions.filter(~pl.col("decision").is_in(["keep", "out"]))
    if undecided.height:
        raise SystemExit(f"cut check incomplete: {undecided['fruit_id'].to_list()[:5]}")
    fruit = (
        manifest.join(
            decisions.select("fruit_id", "decision"),
            on="fruit_id",
            how="left",
            validate="1:1",
        )
        .join(
            load_labels(cfg).select("fruit_id", "browning", "cavity"),
            on="fruit_id",
            how="left",
            validate="1:1",
        )
        .with_columns(defective=pl.max_horizontal("browning", "cavity"))
        .with_columns(
            binary_23=(pl.col("defective") >= 2).cast(pl.Int8), **{"cause": cause()}
        )
    )
    if fruit["browning"].null_count() or fruit["decision"].null_count():
        raise ValueError("a sealed fruit has no grade or no cut decision")
    return fruit


def real_test(cfg) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One fit per row on the 305 open fruit; scores and reports of every sealed part."""
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features

    resnet_run = final_run(cfg)  # first: without it nothing sealed is read
    train = model_fruit(cfg)
    sealed = sealed_fruit_with_labels(cfg)
    if set(train["fruit_id"]) & set(sealed["fruit_id"]):
        raise AssertionError("a sealed fruit is among the training fruit")
    print(f"training: {train.height} open fruit; sealed: {sealed.height} fruit")

    scores = sealed.select(
        "fruit_id",
        "season",
        "box",
        "storage",
        "decision",
        "defective",
        "binary_23",
        "cause",
    )
    for row, (n_lv, scale, epo) in TESTED_ROWS.items():
        features = FEATURES_OF.get(row, row)
        x_train = load_features(cfg, features, train["fruit_id"].to_list()).astype(
            float
        )
        x_test = sealed_test_features(cfg, features, sealed["fruit_id"].to_list())
        score = fit_and_score(
            x_train,
            train["binary_23"].to_numpy(),
            x_test,
            n_lv,
            scale,
            epo_inputs(train) if epo else None,
        )
        scores = scores.with_columns(pl.Series(row, score))
    stems = pl.read_parquet(
        cfg.path("derived_dir") / SEALED_FEATURES_RUN / "manifest.parquet"
    ).select("fruit_id", "file_stem")
    volumes = scores.select("fruit_id", "season").join(
        stems, on="fruit_id", how="left", validate="1:1", maintain_order="left"
    )
    scores = scores.with_columns(
        pl.Series(ROW, predict(cfg, resnet_run / "best.pth", volumes))
    )
    cutoffs = {row: frozen_cutoff(cfg, row) for row in TESTED_ROWS}
    cutoffs[ROW] = resnet_cutoff(cfg)

    parts = {
        "A: 2526 F, J, M, after cut check": (pl.col("season") == "2526")
        & (pl.col("decision") == "keep"),
        "A: 2526 F, J, M, all fruit": pl.col("season") == "2526",
        "B: 2425 test fruit, after cut check": (pl.col("season") == "2425")
        & (pl.col("decision") == "keep"),
        "B: 2425 test fruit, all fruit": pl.col("season") == "2425",
    }
    for group in sorted(sealed.filter(pl.col("season") == "2425")["storage"].unique()):
        parts[f"B: 2425, {group}, after cut check"] = (
            (pl.col("season") == "2425")
            & (pl.col("decision") == "keep")
            & (pl.col("storage") == group)
        )
    reports = []
    for part, condition in parts.items():
        test = scores.filter(condition)
        y = test["binary_23"].to_numpy()
        if test.height == 0:
            print(f"{part}: no fruit")
            continue
        if y.min() == y.max():
            print(f"{part}: only one class ({test.height} fruit), no AUC")
            continue
        for row, cutoff in cutoffs.items():
            item = {
                "part": part,
                **report_row(row, test[row].to_numpy(), test, cutoff),
            }
            if row != PRIMARY:
                item.update(
                    paired_difference(test[PRIMARY].to_numpy(), test[row].to_numpy(), y)
                )
            reports.append(item)
    return scores, pl.DataFrame(reports, infer_schema_length=None)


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

        n_lv, scale, epo = TESTED_ROWS[row]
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
            epo_stretch=epo_inputs(fruit) if epo else None,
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
    parser.add_argument("--sealed", action="store_true", help="the real test, once")
    parser.add_argument(
        "--go", action="store_true", help="Ruben said go (protocol step 5)"
    )
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.sealed:
        if not args.go:
            raise SystemExit("the real test runs once, after Ruben says go: add --go")
        done = sorted(cfg.path("results_dir").glob("*_sealed_test"))
        if done:
            raise SystemExit(f"a sealed test run exists already: {done[-1].name}")
        scores, report = real_test(cfg)
        out_dir = new_run_dir(cfg.path("results_dir"), "sealed_test")
        scores.write_parquet(out_dir / "scores.parquet")
        report.write_parquet(out_dir / "report.parquet")
        write_run_record(
            out_dir,
            {
                "what": "the sealed test (docs/sealed_test_protocol.md), one run",
                "rows": {k: list(v) for k, v in TESTED_ROWS.items()},
                "resnet18": final_run(cfg).name,
                "sealed_features": SEALED_FEATURES_RUN,
                "auc_threshold": AUC_THRESHOLD,
                "bootstrap": {
                    "resamples": BOOTSTRAP_RESAMPLES,
                    "seed": BOOTSTRAP_SEED,
                    "unit": "fruit",
                },
            },
            root=cfg.root,
        )
        main_part = report.filter(
            (pl.col("part") == "A: 2526 F, J, M, after cut check")
            & (pl.col("row") == PRIMARY)
        ).row(0, named=True)
        side = "at or above" if main_part["auc"] >= AUC_THRESHOLD else "below"
        print(
            f"\nprimary row, part A: AUC {main_part['auc']:.3f} ({main_part['auc_low']:.3f} to "
            f"{main_part['auc_high']:.3f}), {side} {AUC_THRESHOLD}"
        )
        print(f"-> {out_dir.name}")
        return

    report = rehearsal(cfg)
    out_dir = new_run_dir(cfg.path("results_dir"), "sealed_test_rehearsal")
    report.write_parquet(out_dir / "report.parquet")
    write_run_record(
        out_dir,
        {
            "what": "rehearsal of the sealed test on open boxes (protocol section 4, step 2)",
            "test_boxes": f"fold {REHEARSAL_FOLD} of repeat {REHEARSAL_REPEAT}",
            "rows": {k: list(v) for k, v in TESTED_ROWS.items()},
            "resnet18": f"{CV_RUN}, network of fold {REHEARSAL_FOLD}",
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
