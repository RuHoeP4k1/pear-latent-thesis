import pytest

from pearlatent.resnet_final import final_roles, final_run

BOXES = [f"2526_{letter}" for letter in "ABCDEGHIKLNO"]


class _Config:
    def __init__(self, root):
        self.root = root

    def path(self, key):
        assert key == "results_dir"
        return self.root


def test_two_validation_boxes_and_ten_training_boxes_whatever_the_order():
    roles = final_roles(BOXES, 2, 369)
    assert sorted(roles["box"]) == BOXES
    assert roles["role"].value_counts().sort("role")["count"].to_list() == [10, 2]
    assert roles.equals(final_roles(BOXES[::-1] * 3, 2, 369))


def test_final_run_must_be_one_finished_run(tmp_path):
    cfg = _Config(tmp_path)
    with pytest.raises(SystemExit, match="found 0"):
        final_run(cfg)
    for name in ("1_resnet18_final", "2_resnet18_final", "3_resnet18_final_smoke"):
        (tmp_path / name).mkdir()
    (tmp_path / "3_resnet18_final_smoke" / "best.pth").touch()
    (tmp_path / "1_resnet18_final" / "best.pth").touch()
    assert final_run(cfg).name == "1_resnet18_final"
    (tmp_path / "2_resnet18_final" / "best.pth").touch()
    with pytest.raises(SystemExit, match="found 2"):
        final_run(cfg)


def test_the_sealed_test_stops_before_reading_sealed_fruit_without_the_network(
    tmp_path, monkeypatch
):
    from pearlatent import sealed_test

    def forbidden(cfg):
        raise AssertionError("sealed labels read")

    monkeypatch.setattr(sealed_test, "sealed_fruit_with_labels", forbidden)
    with pytest.raises(SystemExit, match="found 0"):
        sealed_test.real_test(_Config(tmp_path))


def test_med3d_with_epo_is_a_check_beside_the_approved_row():
    from pearlatent.sealed_test import CHECK_ROWS, FINAL_ROWS

    lv, scaled, epo = FINAL_ROWS["med3d"]
    assert not epo
    assert CHECK_ROWS == {"med3d_epo": (lv, scaled, True)}
