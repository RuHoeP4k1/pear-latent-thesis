"""Out-of-fold scores of the five PLS-DA rows of the sealed test protocol, one table (18 December 2026).

For the main comparison of the models (Ruben, 14 December 2026): a 4 × 2 table per row (true defective
grade against called consumable or not at the row's Youden cut-off) and the AUC between neighbouring
grades. Nothing is refitted: the scores are the saved means of the 20 out-of-fold predictions on the
305 open fruit, at the LVs of `pearlatent.sealed_test.FINAL_ROWS`, and the cut-offs are the frozen
ones of the protocol. The ResNet-18 scores (`resnet_scores`) come from one partition, not 20.
"""

from __future__ import annotations

import numpy as np
import polars as pl

ROW_NAMES = {
    "hugo_vae_hr_sd": "Latent height-radius mean + SD, EPO (primary)",
    "med3d": "Med3D",
    "med3d_epo": "Med3D with EPO (check)",
    "tissue_features": "Tissue features",
    "ct_128_hr_sd": "CT 128³ height-radius mean + SD, EPO",
    "ct_32_hr_sd": "CT 32³ height-radius mean + SD",
    "resnet18": "ResNet-18 (second recipe, seed 369; one partition)",
}
# The seed fixed before the runs (`docs/methods_resnet.md`, section 11b).
RESNET_ROW = "second recipe, seed 369"


def final_row_scores(cfg) -> tuple[pl.DataFrame, dict[str, float]]:
    """One row per open fruit with grade, cause, box and the score of every final row; and the cut-offs.

    In: the config. Out: (table, {row: Youden cut-off}). Raises when the saved runs disagree on the
    fruit or their order.
    """
    from pearlatent.fruit_table import cause
    from pearlatent.runs import EPO_STRETCH_RUN_DIRS, PLSDA_BINARY23_RUN_DIRS
    from pearlatent.sealed_test import (
        FINAL_ROWS,
        PRIMARY,
        frozen_cutoff,
        saved_out_of_fold,
    )

    results = cfg.path("results_dir")
    base = pl.read_parquet(
        results / EPO_STRETCH_RUN_DIRS[PRIMARY] / "predictions.parquet"
    )
    table = base.select(
        "fruit_id", "box", "defective", "browning", "cavity"
    ).with_columns(cause())
    for row in FINAL_ROWS:
        if row == PRIMARY:
            ids, score = base["fruit_id"], base["prediction"].to_numpy()
        elif row in PLSDA_BINARY23_RUN_DIRS:
            saved = pl.read_parquet(
                results / PLSDA_BINARY23_RUN_DIRS[row] / "predictions.parquet"
            )
            ids, score = saved["fruit_id"], saved["prediction"].to_numpy()
        else:
            predictions, id_list = saved_out_of_fold(cfg, row)
            ids, score = pl.Series(id_list), predictions.mean(axis=0)
        if ids.to_list() != table["fruit_id"].to_list():
            raise ValueError(f"{row}: fruit order differs from the primary run")
        table = table.with_columns(pl.Series(row, score))
    cutoffs = {row: frozen_cutoff(cfg, row) for row in FINAL_ROWS}
    return table, cutoffs


def resnet_scores(cfg, table: pl.DataFrame) -> pl.DataFrame:
    """Out-of-fold probability of every ResNet-18 run, one column per run, in the fruit order of `table`.

    Every fruit is predicted once, by the network that did not see its box. Raises when a run does
    not hold exactly the fruit of `table`, or when its label differs.
    """
    from pearlatent.runs import RESNET_RUN_DIRS

    out = table.select("fruit_id")
    label = (table["defective"] >= 2).cast(pl.Int64).to_list()
    for name, run in RESNET_RUN_DIRS.items():
        saved = pl.read_parquet(
            cfg.path("results_dir") / run / "oof_predictions.parquet"
        )
        if set(saved["fruit_id"]) != set(out["fruit_id"]):
            raise ValueError(f"{name}: not the same fruit")
        saved = out.select("fruit_id").join(
            saved, on="fruit_id", validate="1:1", maintain_order="left"
        )
        if (saved["defective"] >= 2).cast(pl.Int64).to_list() != label:
            raise ValueError(f"{name}: labels differ")
        out = out.with_columns(saved["probability"].cast(pl.Float64).alias(name))
    return out


def compare_with_resnet(
    score: np.ndarray, table: pl.DataFrame, resnet: pl.DataFrame
) -> pl.DataFrame:
    """AUC of `score` minus the AUC of each ResNet-18 run, paired box bootstrap, on `binary_23`."""
    from pearlatent.plsda import paired_box_bootstrap_auc_difference

    y = (table["defective"] >= 2).cast(pl.Int64).to_numpy()
    rows = []
    for name in resnet.columns[1:]:
        d = paired_box_bootstrap_auc_difference(
            score, resnet[name].to_numpy(), y, table["box"].to_numpy()
        )
        rows.append(
            {
                "ResNet-18 run": name,
                "AUC ResNet-18": round(d["auc_b"], 3),
                "difference": round(d["difference"], 3),
                "95 % low": round(d["lower_95"], 3),
                "95 % high": round(d["upper_95"], 3),
            }
        )
    return pl.DataFrame(rows)


def four_by_two(table: pl.DataFrame, row: str, cutoff: float) -> pl.DataFrame:
    """True defective grade (rows) against called consumable / not consumable at the cut-off.

    Grades 0 and 1 are consumable, 2 and 3 are not (`binary_23`), so the share called "not
    consumable" is the false-alarm rate in rows 0 and 1 and the recall in rows 2 and 3.
    """
    return (
        table.with_columns(called_bad=pl.col(row) >= cutoff)
        .group_by("defective")
        .agg(
            fruit=pl.len(),
            called_consumable=(~pl.col("called_bad")).sum(),
            called_not_consumable=pl.col("called_bad").sum(),
        )
        .sort("defective")
        .with_columns(
            share_not_consumable=(
                pl.col("called_not_consumable") / pl.col("fruit")
            ).round(2)
        )
        .rename({"defective": "true grade"})
    )


def neighbour_auc(table: pl.DataFrame, row: str) -> list[dict]:
    """AUC between neighbouring grades (0 vs 1, 1 vs 2, 2 vs 3) with a 95 % box bootstrap interval."""
    from sklearn.metrics import roc_auc_score

    from pearlatent.plsda import box_bootstrap_auc

    out = []
    for low in (0, 1, 2):
        part = table.filter(pl.col("defective").is_in([low, low + 1]))
        y = (part["defective"].to_numpy() == low + 1).astype(int)
        score = part[row].to_numpy()
        lower, upper, _ = box_bootstrap_auc(score, y, part["box"].to_numpy())
        out.append(
            {
                "row": row,
                "grades": f"{low} vs {low + 1}",
                "fruit": f"{int((y == 0).sum())} / {int(y.sum())}",
                "AUC": round(float(roc_auc_score(y, score)), 3),
                "95 % low": round(lower, 3),
                "95 % high": round(upper, 3),
            }
        )
    return out


def recall_by_cause(table: pl.DataFrame, row: str, cutoff: float) -> dict:
    """Share of the non-consumable fruit called not consumable, per cause (charter rule 5)."""
    bad = table.filter(pl.col("defective") >= 2)
    out = {"row": row}
    for name in ("browning only", "cavity only", "both"):
        part = bad.filter(pl.col("cause") == name)
        out[f"{name} (n {part.height})"] = (
            round(float(np.mean(part[row].to_numpy() >= cutoff)), 2)
            if part.height
            else None
        )
    return out
