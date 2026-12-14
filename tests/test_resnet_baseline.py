from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pearlatent.resnet_baseline import check_fold_plan, fold_plan, safe_auc

BOXES = [f"2526_{c}" for c in "ABCDEGHIKLNO"]  # the 12 open boxes


def _folds() -> pl.DataFrame:
    """12 boxes in 4 outer folds of 3, as one repeat of outer_folds.csv."""
    return pl.DataFrame({"box": BOXES, "outer_fold": [1 + i // 3 for i in range(12)]})


def test_every_box_tested_once_with_three_roles():
    plan = fold_plan(_folds(), n_validation_boxes=2, seed=369)
    check_fold_plan(plan)
    per_fold = plan.group_by("outer_fold", "role").len().sort("outer_fold", "role")
    # Per fold: 3 test, 2 validation, 7 training boxes.
    assert set(zip(per_fold["role"], per_fold["len"], strict=True)) == {
        ("test", 3),
        ("validation", 2),
        ("train", 7),
    }
    tested = plan.filter(pl.col("role") == "test")["box"].sort().to_list()
    assert tested == sorted(BOXES)


def test_validation_boxes_never_test_boxes_of_same_fold():
    plan = fold_plan(_folds(), seed=369)
    for fold in range(1, 5):
        one = plan.filter(pl.col("outer_fold") == fold)
        validation = set(one.filter(pl.col("role") == "validation")["box"])
        test = set(_folds().filter(pl.col("outer_fold") == fold)["box"])
        assert not validation & test


def test_plan_does_not_depend_on_row_order():
    shuffled = _folds().sample(fraction=1.0, shuffle=True, seed=1)
    a = fold_plan(_folds(), seed=369).sort("outer_fold", "box")
    b = fold_plan(shuffled, seed=369).sort("outer_fold", "box")
    assert a.equals(b)


def test_check_fold_plan_rejects_a_box_tested_twice():
    plan = fold_plan(_folds(), seed=369)
    broken = plan.with_columns(
        role=pl.when((pl.col("outer_fold") == 2) & (pl.col("box") == "2526_A"))
        .then(pl.lit("test"))
        .otherwise(pl.col("role"))
    )
    with pytest.raises(ValueError):
        check_fold_plan(broken)


def test_safe_auc_one_class_is_nan():
    assert np.isnan(safe_auc(np.array([1, 1]), np.array([0.2, 0.9])))
    assert safe_auc(np.array([0, 1]), np.array([0.2, 0.9])) == 1.0


def _hugo_repo() -> Path:
    try:
        from pearlatent.config import load_config

        repo = load_config().path("hugo_repo")
    except Exception as err:
        pytest.skip(f"no config: {err}")
    if not (Path(repo) / "train_clf_3d.py").exists():
        pytest.skip(f"Hugo's clone not found at {repo}")
    return Path(repo)


def test_train_one_fold_on_small_random_volumes(tmp_path):
    """Hugo's ResNet3D trains and predicts on 16³ volumes; the log has one row per epoch."""
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import import_hugo_resnet, run_epoch, train_one_fold

    ResNet3D = import_hugo_resnet(_hugo_repo())
    torch.manual_seed(0)

    class Tiny:
        def __init__(self, n):
            self.x = torch.rand(n, 1, 16, 16, 16)
            self.y = torch.tensor([i % 2 for i in range(n)])

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return self.x[i], self.y[i]

    settings = {
        "base_channels": 4,
        "dropout": 0.0,
        "epochs": 3,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "early_stop_patience": 5,
        "min_epochs": 1,
        "amp": False,
    }
    log = tmp_path / "log.csv"
    model, best_epoch = train_one_fold(
        ResNet3D, {"train": Tiny(8), "validation": Tiny(4)}, settings, "cpu", 0, log
    )
    assert 2 <= best_epoch <= 3  # best is chosen only after min_epochs
    assert pl.read_csv(log).height == 3
    loader = torch.utils.data.DataLoader(Tiny(6), batch_size=4)
    out = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), "cpu")
    assert out["probability"].shape == (6,)
    assert ((out["probability"] >= 0) & (out["probability"] <= 1)).all()


def _synthetic_oof(seed: int = 0) -> pl.DataFrame:
    """12 boxes of 20 fruit, grades 0 to 3, a probability that rises with the grade."""
    rng = np.random.default_rng(seed)
    box = np.repeat(BOXES, 20)
    grade = rng.integers(0, 4, box.size)
    log_odds = 1.5 * (grade - 1.5) + rng.normal(0, 1, box.size)
    return pl.DataFrame(
        {
            "fruit_id": [f"f{i}" for i in range(box.size)],
            "box": box,
            "defective": grade,
            "cause": np.where(grade == 0, "none", "browning only"),
            "probability": 1 / (1 + np.exp(-log_odds)),
        }
    )


def test_score_on_scale_log_odds_is_finite_at_0_and_1():
    from pearlatent.resnet_baseline import score_on_scale

    out = score_on_scale(np.array([0.0, 0.5, 1.0]), "log_odds")
    assert np.isfinite(out).all()
    assert out[1] == 0.0


def test_ordinal_step_gives_grade_probabilities_that_follow_the_grade():
    from pearlatent.ordinal import grade_summary
    from pearlatent.resnet_baseline import ordinal_step

    oof = _synthetic_oof()
    plan = fold_plan(_folds(), seed=369)
    for scale in ("probability", "log_odds"):
        out = ordinal_step(oof, plan, scale)
        p = out.select([f"p_grade_{k}" for k in range(4)]).to_numpy()
        assert np.allclose(p.sum(axis=1), 1.0)
        summary = grade_summary(out["defective"].to_numpy(), p)
        # The score was built to rise with the grade, so agreement must be clearly positive.
        assert summary["weighted_kappa"] > 0.5


def test_cumulative_head_probabilities_are_ordered_even_with_extreme_gaps():
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import cumulative_head

    head = cumulative_head(8)
    with torch.no_grad():
        head.gaps.copy_(torch.tensor([-20.0, 5.0]))  # a near-zero gap must stay >= 0
    p = torch.sigmoid(head(torch.randn(50, 8))).detach().numpy()
    assert p.shape == (50, 3)
    assert (np.diff(p, axis=1) <= 0).all()  # P(>=1) >= P(>=2) >= P(>=3)


def test_cumulative_loss_targets_per_grade():
    """A grade 2 fruit has targets (1, 1, 0): large logits (+, +, -) give a loss near 0."""
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import cumulative_loss

    good = torch.tensor([[10.0, 10.0, -10.0]])
    bad = torch.tensor([[-10.0, -10.0, 10.0]])
    grade = torch.tensor([2])
    assert cumulative_loss(good, grade).item() < 1e-3
    assert cumulative_loss(bad, grade).item() > 5


def test_grade_probabilities_sum_to_one():
    from pearlatent.resnet_baseline import grade_probabilities

    at_least = np.array([[0.9, 0.6, 0.2], [0.1, 0.05, 0.0]])
    p = grade_probabilities(at_least)
    assert np.allclose(p, [[0.1, 0.3, 0.4, 0.2], [0.9, 0.05, 0.05, 0.0]])
    assert np.allclose(p.sum(axis=1), 1.0)


def test_train_one_fold_grades_target(tmp_path):
    """Run 2: Hugo's network with the cumulative head trains on grades 0 to 3."""
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import (
        import_hugo_resnet,
        prediction_table,
        run_epoch,
        train_one_fold,
    )

    ResNet3D = import_hugo_resnet(_hugo_repo())
    torch.manual_seed(0)

    class Tiny:
        def __init__(self, n):
            self.x = torch.rand(n, 1, 16, 16, 16)
            self.y = torch.tensor([i % 4 for i in range(n)])

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return self.x[i], self.y[i]

    settings = {
        "base_channels": 4,
        "dropout": 0.0,
        "epochs": 2,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "early_stop_patience": 5,
        "min_epochs": 0,
        "amp": False,
    }
    model, _ = train_one_fold(
        ResNet3D,
        {"train": Tiny(8), "validation": Tiny(8)},
        settings,
        "cpu",
        0,
        tmp_path / "log.csv",
        target="grades",
    )
    from pearlatent.resnet_baseline import cumulative_loss

    loader = torch.utils.data.DataLoader(Tiny(6), batch_size=4)
    out = run_epoch(model, loader, cumulative_loss, "cpu", None, False, "grades")
    assert out["probability"].shape == (6, 3)
    rows = pl.DataFrame(
        {"fruit_id": [f"f{i}" for i in range(6)], "file_stem": ["x"] * 6}
    )
    table = prediction_table(rows, out["probability"], "grades")
    p = table.select([f"p_grade_{k}" for k in range(4)]).to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0) and (p >= -1e-7).all()
    assert table["probability"].to_list() == table["p_at_least_2"].to_list()


def test_run_epoch_routes_training_through_the_gradient_scaler():
    """With a scaler, the backward pass and the update go through it (scale, step, update)."""
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import run_epoch

    calls = []

    class RecordingScaler:
        """Stands in for torch.amp.GradScaler, which needs a GPU; records what is called."""

        def scale(self, loss):
            calls.append("scale")
            return loss

        def step(self, optimizer):
            calls.append("step")
            optimizer.step()

        def update(self):
            calls.append("update")

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(8, 2))
    data = torch.utils.data.TensorDataset(
        torch.rand(6, 1, 2, 2, 2), torch.tensor([0, 1] * 3)
    )
    loader = torch.utils.data.DataLoader(data, batch_size=3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    before = model[1].weight.detach().clone()
    run_epoch(
        model,
        loader,
        torch.nn.CrossEntropyLoss(),
        "cpu",
        optimizer,
        False,
        "binary",
        RecordingScaler(),
    )
    assert calls == ["scale", "step", "update"] * 2  # 6 volumes in batches of 3
    assert not torch.equal(before, model[1].weight)  # the weights were updated


def test_disabled_gradient_scaler_changes_nothing():
    """Float32 runs: a disabled GradScaler gives the same weights as a plain backward pass."""
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import run_epoch

    def train(scaler):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(8, 2))
        data = torch.utils.data.TensorDataset(
            torch.rand(6, 1, 2, 2, 2), torch.tensor([0, 1] * 3)
        )
        loader = torch.utils.data.DataLoader(data, batch_size=3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        run_epoch(
            model,
            loader,
            torch.nn.CrossEntropyLoss(),
            "cpu",
            optimizer,
            False,
            "binary",
            scaler,
        )
        return model[1].weight.detach()

    disabled = torch.amp.GradScaler("cuda", enabled=False)
    assert torch.equal(train(None), train(disabled))


def _scaled_identity(monkeypatch, matrix):
    import pearlatent.resnet_baseline as baseline

    torch = pytest.importorskip("torch")
    full = torch.cat([matrix, torch.zeros(3, 1)], dim=1)[None]
    monkeypatch.setattr(baseline, "random_affine", lambda n, d, s: full.repeat(n, 1, 1))
    return baseline.augment_batch


def test_augment_flips_never_turn_the_stem_around(monkeypatch):
    """Coordinate 0 is the stem (third array axis); coordinates 1 and 2 are the other two."""
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import random_affine

    torch.manual_seed(0)
    flips = random_affine(200, 0.0, 0.0)[
        :, :, :3
    ]  # no rotation, no scaling: only flips
    diagonal = torch.diagonal(flips, dim1=1, dim2=2)
    assert (diagonal[:, 0] == 1).all()
    assert set(diagonal[:, 1].tolist()) == set(diagonal[:, 2].tolist()) == {-1.0, 1.0}

    x = torch.rand(2, 1, 8, 8, 8)
    augment = _scaled_identity(monkeypatch, torch.diag(torch.tensor([1.0, -1.0, 1.0])))
    torch.testing.assert_close(augment(x), x.flip(3))  # second array axis, not the stem


def test_augment_rotation_is_a_rotation_within_the_ranges():
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import random_affine

    torch.manual_seed(0)
    m = random_affine(500, 20.0, 0.1)[:, :, :3]
    size = 1 / torch.linalg.det(m).abs() ** (1 / 3)
    assert 0.9 <= size.min() < 0.92 and 1.08 < size.max() <= 1.1
    unit = m * size[:, None, None]
    torch.testing.assert_close(
        unit @ unit.transpose(1, 2), torch.eye(3).repeat(500, 1, 1), atol=1e-5, rtol=0
    )


def test_train_one_fold_with_augmentation_and_recomputed_averages(tmp_path):
    """The kept network predicts with the recomputed averages: its saved loss is reproduced."""
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import import_hugo_resnet, run_epoch, train_one_fold

    ResNet3D = import_hugo_resnet(_hugo_repo())
    torch.manual_seed(0)
    data = {
        role: [(torch.rand(1, 16, 16, 16), torch.tensor(i % 2)) for i in range(n)]
        for role, n in (("train", 10), ("validation", 6))
    }
    settings = {
        "base_channels": 4,
        "dropout": 0.2,
        "epochs": 4,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "early_stop_patience": 9,
        "min_epochs": 0,
        "amp": False,
        "augment": True,
        "recompute_bn": True,
    }
    log = tmp_path / "log.csv"
    model, best = train_one_fold(ResNet3D, data, settings, "cpu", 0, log)
    loader = torch.utils.data.DataLoader(data["validation"], batch_size=4)
    again = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), "cpu")
    saved = pl.read_csv(log).filter(pl.col("epoch") == best)["validation_loss"][0]
    assert again["loss"] == pytest.approx(saved, rel=1e-5)


def _grades_called(threshold_lr: float) -> set:
    """Train only the grade head on a feature that rises clearly with the grade.

    Same settings and number of updates as a fold of run 2 (about 12 per epoch, 50 epochs).
    """
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import (
        cumulative_head,
        cumulative_loss,
        grade_probabilities,
        make_optimizer,
    )

    torch.manual_seed(0)
    grade = torch.arange(184) % 4
    x = 10.0 * grade[:, None] + torch.randn(184, 1)
    model = torch.nn.Module()
    model.fc = cumulative_head(1)
    with torch.no_grad():
        model.fc.score.weight.fill_(0.2)  # scores about 0, 2, 4, 6
    settings = {"lr": 1e-4, "weight_decay": 1e-4, "threshold_lr": threshold_lr}
    optimizer = make_optimizer(model, settings, "grades")
    for _ in range(50):
        for part in torch.randperm(184).split(16):
            optimizer.zero_grad()
            cumulative_loss(model.fc(x[part]), grade[part]).backward()
            optimizer.step()
    p = grade_probabilities(torch.sigmoid(model.fc(x)).detach().numpy())
    return set(p.argmax(axis=1).tolist())


def test_all_grades_can_be_called_when_the_thresholds_can_move():
    """The first run 2 could only call grade 0 and 3, even for perfectly separated grades."""
    assert _grades_called(0.0) == {0, 3}
    assert _grades_called(1e-2) == {0, 1, 2, 3}


def test_threshold_learning_rate_leaves_every_other_parameter_alone():
    torch = pytest.importorskip("torch")
    from pearlatent.resnet_baseline import cumulative_head, make_optimizer

    model = torch.nn.Sequential()
    model.body = torch.nn.Linear(4, 4)
    model.fc = cumulative_head(4)
    settings = {"lr": 1e-4, "weight_decay": 1e-4, "threshold_lr": 1e-2}
    network, thresholds = make_optimizer(model, settings, "grades").param_groups
    assert (network["lr"], network["weight_decay"]) == (1e-4, 1e-4)
    assert (thresholds["lr"], thresholds["weight_decay"]) == (1e-2, 0.0)
    assert len(network["params"]) == 3 and len(thresholds["params"]) == 2
    assert len(make_optimizer(model, settings, "binary").param_groups) == 1
