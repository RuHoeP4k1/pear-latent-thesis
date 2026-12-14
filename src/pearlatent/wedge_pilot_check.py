"""Four questions to the decoded pilot pears (14 December 2026; `docs/methods_counterfactuals.md`).

    uv run python -m pearlatent.wedge_pilot_check --run derived/wedge_edits/<run>

Run after `wedge_edit_run score`. Prints, and writes to `pilot_check.txt` in the run folder:

1. Does the workstation GPU decode a pear to the same volume as the Mac? Against the unedited Mac
   decodes in `derived/step0_examples`.
2. Does browning make the CT darker inside the wedge, and leave the other side alone?
3. Does the CT change in the same rings as in real bad pears? Per variant, over the 160 rings: the
   correlation between the change of the edited pear and the difference of real pears (grade 3 without
   cavity minus grade 0, training boxes of the pear's fold), for the ring means and for the unevenness (SD).
   1 = the same rings, 0 = no relation, -1 = the opposite. `size` = how large the change is against
   the real difference (1 = as large, below 0 = the opposite way).
4. What does every judge say?

Read 3 and 4 beside the images: four pears are too few for more than a choice between variants.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from pearlatent.height_radius import height_radius_features
from pearlatent.pooling import block_mean, scale_minmax
from pearlatent.wedge_edit import N_RINGS
from pearlatent.wedge_edit_run import against_decoded, open_model_fruit, volume_file


def ring_agreement(change: np.ndarray, real: np.ndarray) -> dict:
    """Correlation and relative size of two changes over the 320 ring features.

    size = slope of `change` on `real` through zero: the part of the real difference that the edit
    reproduces, over all rings together.
    """
    out = {}
    for name, part in (
        ("means", slice(0, N_RINGS)),
        ("unevenness", slice(N_RINGS, None)),
    ):
        a, b = change[part], real[part]
        out[f"{name}: same rings"] = float(np.corrcoef(a, b)[0, 1])
        out[f"{name}: size"] = float(a @ b / (b @ b))
    return out


def mac_decodes(folder: Path) -> dict[str, np.ndarray]:
    """The unedited volumes decoded on the Mac, by fruit."""
    out = {}
    for file in sorted(folder.glob("*/volumes.npz")):
        with np.load(file) as saved:
            for k, fruit_id in enumerate(saved["fruit_id"]):
                out[str(fruit_id)] = saved["reconstruction"][k].astype(np.float32)
    return out


def ring_changes(
    plan: pl.DataFrame,
    volumes,
    masks: np.ndarray,
    fruit: pl.DataFrame,
    ct: np.ndarray,
) -> pl.DataFrame:
    """Question 3, one row per edited volume.

    In: the plan, a function row -> volume or None, the 32³ bodies, the model fruit and their 320 CT
    ring features (same order). The volumes are scaled and averaged to 32³ as the real CT.
    """
    grade, cavity = fruit["defective"].to_numpy(), fruit["cavity"].to_numpy()
    fold = fruit["outer_fold"].to_numpy()

    def rings(volume: np.ndarray, position: int) -> np.ndarray:
        grid = block_mean(scale_minmax(volume))
        body = np.array(masks[position], dtype=bool)
        return height_radius_features(grid[None], body[None], with_sd=True)[0][0]

    rows, plain = [], {}
    for item in plan.iter_rows(named=True):
        volume = volumes(item["row"])
        if volume is None:
            continue
        features = rings(volume, item["position"]).astype(float)
        if item["step"] == "decoded":
            plain[item["fruit_id"]] = features
            continue
        if item["fruit_id"] not in plain:
            continue
        train = fold != item["outer_fold"]
        bad = ct[train & (grade == 3) & (cavity == 0)].mean(axis=0)
        healthy = ct[train & (grade == 0)].mean(axis=0)
        # A healed pear must change the opposite way.
        real = bad - healthy if item["group"] == "healthy" else healthy - bad
        change = features - plain[item["fruit_id"]]
        key = {k: item[k] for k in ("group", "fruit_id", "step")}
        rows.append({**key, **ring_agreement(change, real)})
    return pl.DataFrame(rows)


def main() -> None:
    from pearlatent.config import load_config
    from pearlatent.feature_sets import load_features
    from pearlatent.runs import ENCODING_RUN_DIR

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    cfg = load_config()
    derived = cfg.path("derived_dir")
    plan = pl.read_parquet(run / "plan.parquet")
    fruit = open_model_fruit(cfg)
    ct = load_features(cfg, "ct_32_hr_sd", fruit["fruit_id"].to_list()).astype(float)
    masks = np.load(derived / ENCODING_RUN_DIR / "masks.npy", mmap_mode="r")

    def volume(row: int) -> np.ndarray | None:
        file = volume_file(run, row)
        if not file.exists():
            return None
        with np.load(file) as saved:
            return saved["volume"].astype(np.float32)

    blocks = []
    mac = mac_decodes(derived / "step0_examples")
    same = []
    for item in plan.filter(pl.col("step") == "decoded").iter_rows(named=True):
        gpu = volume(item["row"])
        if gpu is not None and item["fruit_id"] in mac:
            difference = np.abs(gpu - mac[item["fruit_id"]])
            same.append(
                {
                    "fruit_id": item["fruit_id"],
                    "mean difference": float(difference.mean()),
                    "largest difference": float(difference.max()),
                }
            )
    blocks.append(
        ("1. GPU against Mac, unedited pears (CT from 0 to 1)", pl.DataFrame(same))
    )

    ct_change = pl.read_parquet(run / "ct_change.parquet").select(
        "group",
        "fruit_id",
        "step",
        pl.col("signed_inside").alias("change inside (below 0 = darker)"),
        "absolute_inside",
        "absolute_opposite",
        "max_decoded",
        "max_edited",
    )
    blocks.append(("2. CT change inside the wedge and on the other side", ct_change))
    blocks.append(
        (
            "3. Does the CT change as in real bad pears?",
            ring_changes(plan, volume, masks, fruit, ct),
        )
    )
    judged = against_decoded(pl.read_parquet(run / "scores.parquet")).select(
        "group", "fruit_id", "judge", "step", "start", "score", "cutoff", "flipped"
    )
    blocks.append(
        (
            "4. The judges (start = only decoded)",
            judged.sort("judge", maintain_order=True),
        )
    )

    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=200,
        float_precision=3,
        tbl_hide_dataframe_shape=True,
    ):
        text = "\n\n".join(f"{title}\n{table}" for title, table in blocks)
    print(text)
    (run / "pilot_check.txt").write_text(text, encoding="utf-8")
    print(f"\nwrote {run / 'pilot_check.txt'}")


if __name__ == "__main__":
    main()
