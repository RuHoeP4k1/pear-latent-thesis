import polars as pl
import pytest

from pearlatent.labels import correct_labels


def _labels():
    return pl.DataFrame(
        {"fruit_id": ["2526_A01", "2526_E21"], "browning": [2, 3], "cavity": [1, 3]},
        schema_overrides={"browning": pl.Int8, "cavity": pl.Int8},
    )


def test_only_the_named_fruit_changes():
    out = correct_labels(_labels(), {"2526_E21": {"browning": 0, "cavity": 0}})
    assert out.rows() == [("2526_A01", 2, 1), ("2526_E21", 0, 0)]
    assert out.schema == _labels().schema


def test_an_unknown_fruit_raises():
    with pytest.raises(ValueError, match="2526_Z99"):
        correct_labels(_labels(), {"2526_Z99": {"browning": 0}})
