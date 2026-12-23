"""The mistakes that would invalidate the thesis, checked on the real split files and saved runs.

1. A box on both sides of a split (charter rule 1).
2. One of the 528 fruit Hugo's encoder was trained on in an analysis (charter rule 2). The one
   permitted use is the comparison of reconstruction errors in Step 0 (notebook 06).
3. A sealed test fruit in exploration (charter rule 3).

Reads only fold tables and fruit IDs: no labels, scores or volumes of sealed fruit. Skipped on a
machine without `derived/`. Not caught: a notebook that reads `latents.npy` directly, without
`open_fruit` or `load_features`.
"""

import importlib.util
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pearlatent.config import load_config
from pearlatent.feature_sets import load_features
from pearlatent.fruit_table import open_fruit
from pearlatent.plsda import cross_validated_predictions
from pearlatent.runs import (
    DESCRIPTORS_RUN_DIR,
    ENCODING_RUN_DIR,
    MED3D_RUN_DIR,
    RANDOM_INIT_RUN_DIR,
    TISSUE_FEATURES_RUN_DIR,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(
    [
        *(ROOT / "notebooks").glob("*.py"),
        *(ROOT / "notebooks" / "archive").glob("*.py"),
    ]
)

# May ask for Hugo's training fruit: 06 is the Step 0 comparison of the charter; 05 is the record of
# the first look at the latents in October 2026 (Ruben, 23 December 2026: kept as it was).
MAY_USE_HUGO_TRAINING = {
    "05_latent_sanity.py",
    "06_step0_reconstruction.py",
}
# The feature runs in use that hold open fruit only.
OPEN_RUN_TABLES = (
    f"{ENCODING_RUN_DIR}/manifest.parquet",
    f"{RANDOM_INIT_RUN_DIR}/manifest.parquet",
    f"{MED3D_RUN_DIR}/manifest.parquet",
    f"{DESCRIPTORS_RUN_DIR}/descriptors.parquet",
    f"{TISSUE_FEATURES_RUN_DIR}/tissue_features.parquet",
)


@pytest.fixture(scope="module")
def cfg():
    try:
        config = load_config()
        derived = config.path("derived_dir")
    except Exception as err:  # no config/local.toml on this machine
        pytest.skip(f"no config: {err}")
    if not (derived / "sealed_fruit.csv").exists():
        pytest.skip(f"no derived data on this machine: {derived}")
    return config


@pytest.fixture(scope="module")
def sealed(cfg) -> set[str]:
    ids = pl.read_csv(cfg.path("derived_dir") / "sealed_fruit.csv")["fruit_id"]
    assert len(ids) == ids.n_unique() == 153  # 87 of boxes F, J, M and 66 of 2425
    return set(ids)


@pytest.fixture(scope="module")
def hugo_training(cfg) -> set[str]:
    split = pl.read_csv(
        cfg.path("derived_dir") / "hugo_vae_split_2425" / "hugo_vae_split_2425.csv"
    )
    ids = split.filter(pl.col("hugo_split") == "train")["fruit_id"]
    assert len(ids) == ids.n_unique() == 528
    return set(ids)


@pytest.fixture(scope="module")
def result_fruit(cfg) -> dict[str, set[str]]:
    """Table in `results/` -> its fruit IDs, except a real sealed test run (never opened here)."""
    results = cfg.path("results_dir")
    out = {}
    for path in sorted([*results.rglob("*.parquet"), *results.rglob("*.csv")]):
        name = str(path.relative_to(results))
        if re.search(r"_sealed_test(/|$)", name):
            continue
        scan = pl.scan_parquet if path.suffix == ".parquet" else pl.scan_csv
        if "fruit_id" in scan(path).collect_schema().names():
            out[name] = set(scan(path).select("fruit_id").collect()["fruit_id"])
    assert out, "no result table with fruit IDs found"
    return out


def offenders(tables: dict[str, set[str]], forbidden: set[str]) -> dict[str, int]:
    """Table name -> number of forbidden fruit in it, only for tables that have any."""
    return {
        name: len(ids & forbidden) for name, ids in tables.items() if ids & forbidden
    }


# 1. No box on both sides -------------------------------------------------------------------------


def test_every_repeat_has_each_open_box_in_one_fold_and_no_test_box(cfg):
    derived = cfg.path("derived_dir")
    folds = pl.read_csv(derived / "outer_folds_20" / "outer_folds.csv")
    test_fruit = pl.read_csv(derived / "test_boxes" / "test_box_fruit.csv")["fruit_id"]
    test_boxes = set(test_fruit.str.extract(r"^(2526_[A-O])"))
    open_boxes = {f"2526_{letter}" for letter in "ABCDEFGHIJKLMNO"} - test_boxes
    assert test_boxes == {"2526_F", "2526_J", "2526_M"}
    assert folds["repeat"].n_unique() == 20
    for (repeat,), part in folds.group_by("repeat"):
        assert sorted(part["box"]) == sorted(open_boxes), f"repeat {repeat}"
        assert part["fold"].n_unique() == 4, f"repeat {repeat}"


def test_resnet_boxes_have_one_role_and_predictions_come_from_held_out_boxes(cfg):
    plans = sorted(cfg.path("results_dir").glob("*_resnet18_*/fold_plan.csv"))
    assert plans, "no ResNet fold plan found"
    for path in plans:
        plan = pl.read_csv(path)
        assert not plan.select("outer_fold", "box").is_duplicated().any(), path
        held_out = plan.filter(pl.col("role") == "test")
        assert held_out["box"].is_unique().all(), path
        predictions = path.with_name("oof_predictions.parquet")
        if predictions.exists():
            pairs = pl.read_parquet(predictions).select("outer_fold", "box").unique()
            wrong = pairs.join(held_out, on=["outer_fold", "box"], how="anti")
            assert wrong.is_empty(), f"{path.parent.name}: {wrong}"


def test_cross_validation_refuses_a_box_in_two_folds():
    folds = pl.DataFrame({"repeat": [1] * 3, "fold": [1, 2, 2], "box": ["A", "A", "B"]})
    with pytest.raises(ValueError, match="more than one fold"):
        cross_validated_predictions(
            np.eye(4), np.array([0, 1, 0, 1]), np.array(list("AABB")), folds, False, 1
        )


# 2. Hugo's 528 encoder-training fruit --------------------------------------------------------------


def test_open_fruit_leaves_out_hugo_training_fruit(cfg, hugo_training):
    assert not set(open_fruit(cfg)["fruit_id"]) & hugo_training


def test_only_named_notebooks_ask_for_hugo_training_fruit():
    code = [*NOTEBOOKS, *(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]
    asking = {
        path.name
        for path in code
        if re.search(r"include_hugo_training\s*=\s*True", path.read_text("utf-8"))
    }
    assert asking == MAY_USE_HUGO_TRAINING


def test_no_result_contains_hugo_training_fruit(result_fruit, hugo_training):
    assert offenders(result_fruit, hugo_training) == {}


# 3. Sealed test fruit ------------------------------------------------------------------------------


def test_no_sealed_fruit_in_open_tables(cfg, sealed):
    derived = cfg.path("derived_dir")
    tables = {
        name: set(pl.read_parquet(derived / name, columns=["fruit_id"])["fruit_id"])
        for name in OPEN_RUN_TABLES
    }
    tables["open_fruit"] = set(open_fruit(cfg)["fruit_id"])
    assert offenders(tables, sealed) == {}


def test_no_result_contains_sealed_fruit(result_fruit, sealed):
    assert offenders(result_fruit, sealed) == {}


def test_load_features_refuses_a_real_sealed_fruit(cfg, sealed):
    # The CT run at 32³ holds every fruit, the sealed ones included.
    with pytest.raises(ValueError, match="not available"):
        load_features(cfg, "ct_32", [min(sealed)])


def test_no_notebook_loads_the_sealed_set():
    """The same pattern as the hook that blocks such an edit; 04 encoded the sealed volumes."""
    spec = importlib.util.spec_from_file_location(
        "guard_data", ROOT / ".claude" / "hooks" / "guard_data.py"
    )
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    loading = {
        path.name
        for path in NOTEBOOKS
        if guard.SEALED_LOADING.search(path.read_text("utf-8"))
    }
    assert loading <= guard.SEALED_EXCEPTIONS
