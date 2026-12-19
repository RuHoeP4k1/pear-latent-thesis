"""Tests for the file table and the stray-voxel measure of the generated pears."""

import numpy as np
import polars as pl

from pearlatent.synthetic_run import generated_labels, generated_volumes, stray_voxels


def test_generated_volumes_sorted_by_number_and_ignores_other_files(tmp_path):
    for name in ["10.nii", "2.nii", "0.nii", "notes.txt", "x.nii", "1.nii.part"]:
        (tmp_path / name).write_bytes(b"")
    table = generated_volumes(tmp_path)
    assert table["fruit_id"].to_list() == ["syn_0", "syn_2", "syn_10"]
    assert not any(table["decode"].to_list())


def test_stray_voxels_counts_pieces_outside_the_fruit():
    scaled = np.zeros((10, 10, 10), np.float32)
    scaled[3:7, 3:7, 3:7] = 1.0  # the fruit
    scaled[0, 0, 0:2] = 1.0  # stray piece of 2 voxels
    scaled[9, 9, 9] = 1.0  # stray piece of 1 voxel
    fruit = np.zeros_like(scaled, dtype=bool)
    fruit[3:7, 3:7, 3:7] = True
    out = stray_voxels(scaled, fruit, threshold=0.1)
    assert out == {"stray_voxels": 3, "stray_pieces": 2, "stray_largest": 2}


def test_stray_voxels_clean_volume_is_zero():
    scaled = np.zeros((6, 6, 6), np.float32)
    scaled[2:4, 2:4, 2:4] = 1.0
    out = stray_voxels(scaled, scaled > 0.1, threshold=0.1)
    assert out == {"stray_voxels": 0, "stray_pieces": 0, "stray_largest": 0}


def test_generated_labels_flags_above_threshold_and_keeps_every_pear():
    stray = pl.DataFrame(
        {
            "fruit_id": ["syn_0", "syn_1", "syn_2", "2425_A01"],
            "group": ["generated", "generated", "generated", "real_2425"],
            "stray_voxels": [0, 300, 301, 5000],
        }
    )
    out = generated_labels(stray)
    assert out["fruit_id"].to_list() == ["syn_0", "syn_1", "syn_2"]
    assert out["noisy"].to_list() == [False, False, True]
