"""Tests for the pure helpers of pearlatent.resnet_preflight."""

import pytest

from pearlatent.resnet_preflight import estimate_run_hours, memory_status


def test_memory_status_thresholds():
    # 24 GB card: 10 GB is fine, 22 GB is above 85 %, 25 GB does not fit.
    assert memory_status(10, 24) == "PASS"
    assert memory_status(22, 24) == "WARN"
    assert memory_status(25, 24) == "FAIL"


def test_estimate_run_hours_worked_example():
    # 185 train fruit / 16 = 12 steps; 50 validation / 16 = 4 steps at 1/3 cost.
    # 1 s per step: (12 + 4/3) s per epoch, x 100 epochs x 4 folds = 5333 s = 1.48 h.
    hours = estimate_run_hours(1.0, 185, 50, 16, 100, 4)
    assert hours == pytest.approx((12 + 4 / 3) * 400 / 3600)


def test_estimate_run_hours_scales_with_step_time():
    assert estimate_run_hours(2.0, 185, 50, 16, 100, 4) == pytest.approx(
        2 * estimate_run_hours(1.0, 185, 50, 16, 100, 4)
    )
