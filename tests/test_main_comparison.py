import numpy as np
import polars as pl
import pytest

from pearlatent import runs
from pearlatent.main_comparison import compare_with_resnet, resnet_scores


class _Config:
    def __init__(self, root):
        self.root = root

    def path(self, key):
        assert key == "results_dir"
        return self.root


@pytest.fixture
def table():
    return pl.DataFrame(
        {
            "fruit_id": ["a", "b", "c", "d"],
            "box": ["A", "A", "B", "B"],
            "defective": [0, 3, 1, 2],
        }
    )


def _save(root, table, probability):
    (root / "run").mkdir()
    table.with_columns(
        probability=pl.Series(probability, dtype=pl.Float32)
    ).reverse().write_parquet(root / "run" / "oof_predictions.parquet")


def test_resnet_scores_follow_the_fruit_order_of_the_table(
    tmp_path, table, monkeypatch
):
    monkeypatch.setattr(runs, "RESNET_RUN_DIRS", {"x": "run"})
    _save(tmp_path, table, [0.1, 0.9, 0.2, 0.8])
    out = resnet_scores(_Config(tmp_path), table)
    assert out["fruit_id"].to_list() == table["fruit_id"].to_list()
    assert np.allclose(out["x"], [0.1, 0.9, 0.2, 0.8])


def test_resnet_scores_refuse_other_fruit_or_labels(tmp_path, table, monkeypatch):
    monkeypatch.setattr(runs, "RESNET_RUN_DIRS", {"x": "run"})
    _save(tmp_path, table, [0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError, match="same fruit"):
        resnet_scores(_Config(tmp_path), table.head(3))
    with pytest.raises(ValueError, match="labels"):
        resnet_scores(_Config(tmp_path), table.with_columns(defective=pl.lit(0)))


def test_comparison_is_latent_minus_resnet(table):
    good, bad = np.array([0.0, 1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0, 0.0])
    out = compare_with_resnet(good, table, table.select("fruit_id", x=pl.Series(bad)))
    assert out["AUC ResNet-18"].item() == 0.0
    assert out["difference"].item() == 1.0
