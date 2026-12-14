"""ResNet-18 baseline trained from scratch on the 128³ CT, binary_23 (charter, Methods).

The one network trained from scratch in this thesis (Hugo, 13 October 2026). It shows what
supervised training on the same fruit reaches, beside the PLS-DA rows on frozen features.

Architecture: `ResNet3D` of Hugo's `train_clf_3d.py` (basic blocks 2-2-2-2, the ResNet-18
layout), imported from his clone at the pinned commit, not copied (no licence file). Training
settings are his defaults unless a comment below says otherwise.

Design (charter, Methods; `docs/cv_explained.md` section 5):

1. Fruit: the open 2526 fruit, faulty volumes dropped (315 on 27 November 2026). The sealed test
   boxes F, J, M are not in the encoding manifest, so they cannot enter here.
2. Outer folds: one partition only, repeat 1 of `derived/outer_folds_20/outer_folds.csv` (4 folds
   of 3 boxes), the same partition the PLS-DA rows use in repeat 1.
3. Inside each outer fold: `N_VALIDATION_BOXES` of the 9 training boxes are the validation group
   for early stopping, drawn with `SEED`. The model is not refitted on all 9 boxes afterwards
   (the number of epochs found on one validation group would not transfer to more data).
4. Output: for every fruit, the probability of binary_23 = 1 from the model of the fold in which
   its box was held out (out-of-fold), for the paired comparison with the PLS-DA rows.
5. Grades: the ordinal step of notebook 12 (`pearlatent.ordinal`) on that out-of-fold score,
   as for the PLS-DA rows (Ruben, 27 November 2026), on the probability and on its log-odds.
   Rerun on a copied run folder: `--ordinal-for results/<run>`.
6. Run 2 (`--target grades`, Ruben, 27 November 2026): the same network, folds, validation
   boxes and settings, trained on the `defective` grade 0 to 3. Hugo's last layer `fc` is
   replaced by a cumulative head (`cumulative_head`): one score per fruit and three ordered
   thresholds, giving P(grade >= 1), P(>= 2), P(>= 3). Loss: mean binary cross-entropy over
   the three thresholds. Question: can the network grade at all? Reported with the same grade
   metrics as the ordinal step, and the binary_23 AUC from P(>= 2) beside run 1.

Input: each volume min-max scaled to [0, 1], as Hugo's `utils/volumes.py` (`scale_minmax`).
No augmentation by default (Hugo's is off by default too; ours: `--augment`) and no pseudo-labels
(his `--unlabeled_dir` is optional; we have no unlabeled fruit in this design).

Run: `uv run python -m pearlatent.resnet_baseline` (full run, GPU). Smoke run on a laptop:
`uv run python -m pearlatent.resnet_baseline --folds 1 --epochs 1 --max-fruit-per-box 3`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from pearlatent.encoding import PINNED_COMMIT, hugo_commit
from pearlatent.splits import assert_no_group_leakage

# The seed of this project (test-box draw, Hugo's VAE split); fixes the validation boxes,
# the weight initialisation and the batch order.
SEED = 369
# 2 of the 9 training boxes (about 50 fruit) for early stopping, 7 (about 185) for training.
# A choice: 3 boxes (one whole other outer fold) would leave only about 157 for training;
# 1 box (about 26 fruit) gives a validation loss too noisy to stop on.
N_VALIDATION_BOXES = 2
FOLD_REPEAT = 1  # the one partition the ResNet gets (docs/cv_explained.md section 5)

TEST_BATCH_SIZE = 4

# Ranges of Hugo's `--augment`, used only with our `--augment` (see `augment_batch`).
AUGMENT_DEGREES = 20.0
AUGMENT_SCALE = 0.1

# Hugo's defaults in train_clf_3d.py (183112f).
HUGO_DEFAULTS = {
    "base_channels": 16,  # Hugo's default; chosen by Ruben, 27 November 2026 (charter)
    "dropout": 0.2,
    "epochs": 100,
    "batch_size": 16,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "early_stop_patience": 20,
    # Hugo starts watching the validation loss only after epoch 10 (`pseudo_start_epoch`,
    # also without pseudo-labels). Kept, so the best model is never one of the first 10 epochs.
    "min_epochs": 10,
}


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------


def read_outer_folds(path: Path, repeat: int = FOLD_REPEAT) -> pl.DataFrame:
    """Columns `box`, `outer_fold` for one repeat of the outer-fold file."""
    folds = pl.read_csv(path).filter(pl.col("repeat") == repeat)
    if folds.height == 0:
        raise ValueError(f"repeat {repeat} not in {path}")
    return folds.select("box", pl.col("fold").alias("outer_fold"))


def fold_plan(
    boxes_and_folds: pl.DataFrame,
    n_validation_boxes: int = N_VALIDATION_BOXES,
    seed: int = SEED,
) -> pl.DataFrame:
    """Which boxes train, validate and test in each outer fold.

    In: one row per box with `box` and `outer_fold`. Out: one row per (outer_fold, box) with
    `role` = "test" (the boxes of that fold), "validation" (`n_validation_boxes` drawn from the
    other boxes) or "train" (the rest). The draw is per fold from one generator seeded with
    `seed`, over the sorted box names, so it does not depend on row order.
    """
    rng = np.random.default_rng(seed)
    all_boxes = sorted(boxes_and_folds["box"].to_list())
    rows = []
    for fold in sorted(boxes_and_folds["outer_fold"].unique().to_list()):
        test = set(
            boxes_and_folds.filter(pl.col("outer_fold") == fold)["box"].to_list()
        )
        rest = [b for b in all_boxes if b not in test]
        validation = set(
            rng.choice(rest, size=n_validation_boxes, replace=False).tolist()
        )
        for box in all_boxes:
            role = (
                "test"
                if box in test
                else "validation"
                if box in validation
                else "train"
            )
            rows.append({"outer_fold": fold, "box": box, "role": role})
    return pl.DataFrame(rows)


def check_fold_plan(plan: pl.DataFrame) -> None:
    """Raise unless every box is tested exactly once and the three roles never share a box."""
    tested = plan.filter(pl.col("role") == "test")["box"]
    if tested.n_unique() != plan["box"].n_unique() or tested.len() != tested.n_unique():
        raise ValueError("every box must be in the test role exactly once")
    for fold in plan["outer_fold"].unique().to_list():
        one = plan.filter(pl.col("outer_fold") == fold)
        # Within one fold each box has one role: the repository's leakage check, box by role.
        assert_no_group_leakage(one, group_col="box", split_col="role")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def resnet_fruit(cfg, max_fruit_per_box: int = 0) -> pl.DataFrame:
    """The fruit table for the baseline: open 2526 fruit without faulty volumes, with `binary_23`.

    `max_fruit_per_box` > 0 keeps the first fruit of each box (by `fruit_id`), only for a smoke
    run. Prints how many fruit go in and come out of every filter.
    """
    from pearlatent.fruit_table import drop_faulty_volumes, open_fruit

    fruit = open_fruit(cfg)
    print(f"open fruit: {fruit.height}")
    fruit = fruit.filter(pl.col("season") == "2526")
    print(f"2526 only: {fruit.height}")
    fruit = drop_faulty_volumes(fruit, cfg.path("derived_dir") / "volume_decisions.csv")
    print(f"without faulty volumes: {fruit.height}")
    fruit = fruit.with_columns(
        binary_23=(pl.col("defective") >= 2).cast(pl.Int64)
    ).sort("fruit_id")
    if max_fruit_per_box > 0:
        fruit = (
            fruit.group_by("box", maintain_order=True)
            .head(max_fruit_per_box)
            .sort("fruit_id")
        )
        print(f"smoke run, at most {max_fruit_per_box} per box: {fruit.height}")
    return fruit.select(
        "fruit_id",
        "box",
        "file_stem",
        "browning",
        "cavity",
        "defective",
        "cause",
        "binary_23",
    )


class VolumeDataset:
    """(volume, label) pairs for a torch DataLoader: volume (1, 128, 128, 128) float32 in [0, 1].

    Loads each NIfTI file from disk when asked (8 MB per volume as float32), so memory stays
    small; on the workstation the operating system's file cache makes later epochs fast.
    """

    def __init__(self, paths: list[Path], labels: list[int]):
        if len(paths) != len(labels):
            raise ValueError("one label per volume")
        self.paths = list(paths)
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        import nibabel as nib
        import torch

        from pearlatent.pooling import scale_minmax

        volume = scale_minmax(np.asarray(nib.load(self.paths[index]).dataobj))
        x = torch.from_numpy(np.ascontiguousarray(volume))[None]  # add the channel axis
        return x, torch.tensor(self.labels[index], dtype=torch.long)


class InMemory:
    """All (volume, label) pairs of a dataset read once and kept in memory.

    With `--recompute-bn` every epoch passes over the training fruit twice, so reading from
    disk each time would dominate the run time. About 8 MB per fruit, 2 GB for one fold.
    """

    def __init__(self, dataset):
        self.items = [dataset[i] for i in range(len(dataset))]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]


# ---------------------------------------------------------------------------
# Model and training
# ---------------------------------------------------------------------------


def import_hugo_resnet(repo: str | Path):
    """Hugo's `ResNet3D` class from `train_clf_3d.py`, from a clone at the pinned commit."""
    repo = Path(repo)
    commit = hugo_commit(repo)
    if not commit.startswith(PINNED_COMMIT):
        raise RuntimeError(
            f"{repo} is at commit {commit[:7]}, expected {PINNED_COMMIT}"
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from train_clf_3d import ResNet3D

    return ResNet3D


TARGETS = ("binary", "grades")
# Run 1 (target "binary"): binary_23, Hugo's 2-class output. Run 2 (target "grades"): the
# `defective` grade 0 to 3 with a cumulative head (Ruben, 27 November 2026).
LABEL_COLUMN = {"binary": "binary_23", "grades": "defective"}


def cumulative_head(in_features: int):
    """The last layer of run 2: one score per fruit and three ordered thresholds.

    Output: 3 log-odds per fruit, for grade >= 1, >= 2 and >= 3:
    log-odds_k = score - threshold_k. The same score for all three, so a fruit with a higher
    score is more likely above every threshold (the network form of the cumulative logit
    model of notebook 12). The thresholds are stored as the first one plus two positive gaps
    (softplus), so threshold_1 < threshold_2 < threshold_3 always holds and
    P(>= 1) >= P(>= 2) >= P(>= 3): the grade probabilities can never be negative.
    Start values: thresholds 0, 0.69, 1.39 (softplus(0) = 0.69); training moves them.
    """
    import torch

    class CumulativeHead(torch.nn.Module):
        def __init__(self, n: int):
            super().__init__()
            # No bias: the thresholds take its place (as "no constant" in notebook 12).
            self.score = torch.nn.Linear(n, 1, bias=False)
            self.first = torch.nn.Parameter(torch.zeros(1))
            self.gaps = torch.nn.Parameter(torch.zeros(2))

        def thresholds(self):
            steps = torch.nn.functional.softplus(self.gaps)
            return torch.cat([self.first, self.first + torch.cumsum(steps, dim=0)])

        def forward(self, x):
            return self.score(x) - self.thresholds()  # (fruit, 1) - (3,) -> (fruit, 3)

    return CumulativeHead(in_features)


def cumulative_loss(logits, grade):
    """Mean binary cross-entropy over the three thresholds.

    In: logits (fruit, 3) from `cumulative_head`, grade (fruit,) 0 to 3. The target of
    threshold k is 1 when grade >= k (k = 1, 2, 3): a grade 2 fruit has targets (1, 1, 0).
    """
    import torch

    ks = torch.arange(1, 4, device=grade.device)
    targets = (grade[:, None] >= ks).float()
    return torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), targets)


def build_model(ResNet3D, settings: dict, target: str):
    """Hugo's ResNet3D; for target "grades" its last layer `fc` is replaced by the cumulative head.

    Hugo's network is not changed otherwise: its forward pass ends in `self.fc(x)`, so a new
    `fc` is all that run 2 needs.
    """
    model = ResNet3D(
        output_size=2,
        base_channels=settings["base_channels"],
        dropout=settings["dropout"],
    )
    if target == "grades":
        model.fc = cumulative_head(model.fc.in_features)
    return model


def make_optimizer(model, settings: dict, target: str):
    """Hugo's AdamW; run 2 can give the three grade thresholds their own learning rate.

    Why (14 December 2026): at the rate of the network (1e-4) the thresholds moved by about 0.01
    in a whole run and stayed 0.69 to 0.71 apart. With equal gaps below about 1.1 the middle
    grades are never the most probable grade, so no fruit could be called grade 1 or 2.
    `settings["threshold_lr"]` (0 = as the rest, the first run 2) sets their rate, without
    weight decay, which would pull them towards their start. The cosine schedule lowers both
    rates in the same way. The network is the first group, so the logged rate stays its own.
    """
    import torch

    threshold_lr = settings.get("threshold_lr", 0.0)
    if target != "grades" or not threshold_lr:
        return torch.optim.AdamW(
            model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
        )
    thresholds = [model.fc.first, model.fc.gaps]
    ids = {id(p) for p in thresholds}
    network = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW(
        [
            {"params": network},
            {"params": thresholds, "lr": threshold_lr, "weight_decay": 0.0},
        ],
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )


def criterion_for(target: str):
    """Cross-entropy on 2 classes for run 1 (Hugo's loss); the cumulative loss for run 2."""
    import torch

    return torch.nn.CrossEntropyLoss() if target == "binary" else cumulative_loss


def output_probabilities(logits, target: str):
    """Run 1: P(binary_23 = 1), shape (fruit,). Run 2: P(>= 1), P(>= 2), P(>= 3), (fruit, 3)."""
    import torch

    logits = logits.float()
    if target == "binary":
        return torch.softmax(logits, dim=1)[:, 1]
    return torch.sigmoid(logits)


def binary23_view(probability: np.ndarray, label: np.ndarray, target: str):
    """The binary_23 score and label of either run, for the AUC: run 2 uses P(>= 2)."""
    if target == "binary":
        return probability, label
    return probability[:, 1], (label >= 2).astype(int)


def grade_probabilities(at_least: np.ndarray) -> np.ndarray:
    """P(grade = 0..3) from P(>= 1), P(>= 2), P(>= 3): differences of neighbouring columns."""
    n = at_least.shape[0]
    padded = np.column_stack([np.ones(n), at_least, np.zeros(n)])
    return padded[:, :-1] - padded[:, 1:]


def random_affine(n: int, degrees: float, scale: float):
    """n random 3 x 4 matrices for `augment_batch`: flips, rotation and scaling.

    Drawn per fruit: an angle in [-degrees, degrees] about each of the three axes, one scale
    in [1 - scale, 1 + scale] for all directions, and a flip with probability 1/2 along each of
    the two axes perpendicular to the stem (never along the stem).
    """
    import torch

    angle = (2 * torch.rand(n, 3) - 1) * np.deg2rad(degrees)
    size = 1 + (2 * torch.rand(n) - 1) * scale
    cos, sin = torch.cos(angle), torch.sin(angle)
    rotation = torch.eye(3).repeat(n, 1, 1)
    for axis, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        one = torch.eye(3).repeat(n, 1, 1)
        one[:, i, i] = one[:, j, j] = cos[:, axis]
        one[:, i, j], one[:, j, i] = -sin[:, axis], sin[:, axis]
        rotation = rotation @ one
    # PyTorch orders these coordinates (third, second, first array axis). The stem is the third
    # array axis, so coordinate 0 is the stem: its sign stays +1.
    flip = torch.ones(n, 3)
    flip[:, 1:] = torch.where(torch.rand(n, 2) < 0.5, -1.0, 1.0)
    # The matrix says where each output voxel is read in the input: dividing by the size
    # makes a fruit with size 1.1 look 10 % larger.
    matrix = flip[:, :, None] * rotation / size[:, None, None]
    return torch.cat([matrix, torch.zeros(n, 3, 1)], dim=2)


def augment_batch(x):
    """A randomly flipped, rotated and scaled version of every volume in the batch.

    In and out: (fruit, 1, D, H, W). The ranges are those of Hugo's `--augment` (torchio,
    train_clf_3d.py at 183112f): rotation up to 20 degrees, size 0.9 to 1.1, flips along the
    two axes perpendicular to the stem. His random intensity change (gamma) is left out:
    browning is itself a small density shift (Ruben, 14 December 2026). Computed with PyTorch
    on the GPU instead of torchio, which works per volume on the processor. Linear interpolation;
    outside the volume is 0, the minimum after scaling to [0, 1].
    """
    import torch

    matrix = random_affine(len(x), AUGMENT_DEGREES, AUGMENT_SCALE).to(x.device)
    out = torch.empty_like(x)
    # One fruit at a time: the sampling grid holds 3 coordinates per voxel, 0.4 GB for 16 fruit
    # at once and 0.025 GB for one. The GPU has 8 GB and training needs most of it.
    for i in range(len(x)):
        one = x[i : i + 1]
        grid = torch.nn.functional.affine_grid(
            matrix[i : i + 1], one.shape, align_corners=False
        )
        out[i : i + 1] = torch.nn.functional.grid_sample(
            one, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
    return out


def recompute_batchnorm(model, loader, device: str, amp: bool):
    """A copy of `model` whose batch normalisation averages come from one pass over `loader`.

    The weights are the same; `model` itself is not touched. momentum = None makes PyTorch
    store the plain mean over the batches instead of a mean that favours the last ones.
    Use a shuffled loader: batches of one box would give the wrong spread.
    """
    import torch

    fresh = copy.deepcopy(model)
    for module in fresh.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None
    fresh.train()  # only in training mode are the averages updated
    with torch.no_grad():  # no gradients, so no weight changes
        for x, _ in loader:
            with torch.autocast("cuda", enabled=amp and device == "cuda"):
                fresh(x.to(device))
    return fresh.eval()


def run_epoch(
    model,
    loader,
    criterion,
    device: str,
    optimizer=None,
    amp: bool = False,
    target: str = "binary",
    scaler=None,
    augment=None,
) -> dict:
    """One pass over `loader`; trains when `optimizer` is given, otherwise only evaluates.

    `scaler` is a `torch.amp.GradScaler`, needed when training with mixed precision: in
    float16 a small gradient can round to zero (underflow), so the scaler multiplies the loss
    by a large factor before the backward pass and divides the gradients by it again before
    the update; it lowers the factor when gradients overflow and skips that step. A disabled
    scaler (float32, or no GPU) changes nothing. None means a plain backward pass.

    `augment` (a function on a batch, for example `augment_batch`) is applied only when training.

    Out: mean loss over the volumes, the output probabilities (`output_probabilities`) and the
    label of every volume in loader order (the loader of an evaluation pass must not shuffle).
    """
    import torch

    training = optimizer is not None
    model.train(training)
    use_amp = amp and device == "cuda"
    total_loss, n = 0.0, 0
    probabilities, labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training and augment is not None:
            x = augment(x)
        with torch.set_grad_enabled(training):
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)  # skips the step if a gradient is inf or NaN
                    scaler.update()
        total_loss += loss.item() * len(y)
        n += len(y)
        probabilities.append(
            output_probabilities(logits, target).detach().cpu().numpy()
        )
        labels.append(y.cpu().numpy())
    return {
        "loss": total_loss / max(n, 1),
        "probability": np.concatenate(probabilities) if probabilities else np.array([]),
        "label": np.concatenate(labels) if labels else np.array([]),
    }


def safe_auc(label: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC, or NaN when only one class is present (possible in a smoke run)."""
    from sklearn.metrics import roc_auc_score

    if len(np.unique(label)) < 2:
        return float("nan")
    return float(roc_auc_score(label, score))


def train_one_fold(
    ResNet3D,
    data: dict[str, VolumeDataset],
    settings: dict,
    device: str,
    num_workers: int,
    log_path: Path,
    target: str = "binary",
) -> tuple[object, int]:
    """Train on `data["train"]`, stop on the loss of `data["validation"]`; return the best model.

    Best model = lowest validation loss after `min_epochs`; training stops after
    `early_stop_patience` epochs without a lower validation loss (Hugo's rule). Every epoch is
    written to `log_path` (CSV); the validation AUC there is on binary_23 for both runs.

    Two optional settings, both off in run 1 (Ruben, 14 December 2026):
    `augment`: `augment_batch` on the training batches.
    `recompute_bn`: after every epoch the batch normalisation averages are computed afresh over
    the training fruit without augmentation (as the validation and test fruit are), and that
    copy is validated and kept. Cause and check: docs/methods_resnet.md section 11a.
    Out: the model with the best weights loaded, and its epoch.
    """
    import torch
    from torch.utils.data import DataLoader

    model = build_model(ResNet3D, settings, target).to(device)
    criterion = criterion_for(target)
    optimizer = make_optimizer(model, settings, target)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["epochs"]
    )
    # Gradient scaler for --amp (added 9 December 2026: float32 at batch 16 needs 8.2 GB on
    # the 8 GB workstation GPU). Hugo's train_clf_3d.py at 183112f uses the same
    # torch.amp.GradScaler with his --amp; he creates it anew every epoch, here it is made
    # once per fold so its scale factor carries over between epochs (the PyTorch recipe).
    # Disabled, it passes the loss through unchanged, so float32 runs are not affected.
    scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"] and device == "cuda")

    pin = device == "cuda"
    train_loader = DataLoader(
        data["train"],
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    validation_loader = DataLoader(
        data["validation"],
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    # Full batches only, so each counts equally in the recomputed averages.
    average_loader = DataLoader(
        data["train"],
        batch_size=settings["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    augment = augment_batch if settings.get("augment") else None

    best_loss, best_epoch, best_state, waited = np.inf, 0, None, 0
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "validation_loss", "validation_auc", "lr"]
        )
    for epoch in range(1, settings["epochs"] + 1):
        start = time.perf_counter()
        train = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            settings["amp"],
            target,
            scaler,
            augment,
        )
        # The network that is validated and may be kept; training goes on with `model`.
        candidate = model
        if settings.get("recompute_bn"):
            candidate = recompute_batchnorm(
                model, average_loader, device, settings["amp"]
            )
        validation = run_epoch(
            candidate,
            validation_loader,
            criterion,
            device,
            None,
            settings["amp"],
            target,
        )
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        score, label = binary23_view(
            validation["probability"], validation["label"], target
        )
        auc = safe_auc(label, score)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train["loss"], validation["loss"], auc, lr])
        print(
            f"  epoch {epoch}: train loss {train['loss']:.4f}, validation loss "
            f"{validation['loss']:.4f}, validation AUC {auc:.3f}, "
            f"{time.perf_counter() - start:.0f} s",
            flush=True,
        )

        if epoch <= settings["min_epochs"]:
            continue
        if validation["loss"] < best_loss:
            best_loss, best_epoch, waited = validation["loss"], epoch, 0
            best_state = copy.deepcopy(candidate.state_dict())
        else:
            waited += 1
            if waited >= settings["early_stop_patience"]:
                print(f"  early stop at epoch {epoch}; best epoch {best_epoch}")
                break
    if best_state is None:
        # The run ended before `min_epochs` (a smoke run): keep the last epoch.
        return candidate, epoch
    model.load_state_dict(best_state)
    return model, best_epoch


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Ordinal step on the out-of-fold score (as notebook 12 for the PLS-DA rows)
# ---------------------------------------------------------------------------

GRADES = (0, 1, 2, 3)
# The ordinal model gets the score on two scales, to compare before one is chosen (Ruben):
# "probability" as saved, and "log_odds" = log(p / (1 - p)). The PLS-DA prediction that
# notebook 12 uses is roughly linear in the grade; a network probability is squeezed towards 0
# and 1, and the cumulative logit model is linear in its score, so log-odds may fit better.
SCORE_SCALES = ("probability", "log_odds")
# Probabilities are clipped to [EPS, 1 - EPS] before the log-odds, so 0 or 1 gives no infinity.
EPS = 1e-6


def score_on_scale(probability: np.ndarray, scale: str) -> np.ndarray:
    """The out-of-fold probability as the ordinal model's score: as it is, or its log-odds."""
    p = np.asarray(probability, dtype=float)
    if scale == "probability":
        return p
    if scale == "log_odds":
        p = np.clip(p, EPS, 1 - EPS)
        return np.log(p / (1 - p))
    raise ValueError(f"unknown scale {scale}")


def ordinal_step(oof: pl.DataFrame, plan: pl.DataFrame, scale: str) -> pl.DataFrame:
    """Grade probabilities from the ResNet's out-of-fold score, by the method of notebook 12.

    In: the out-of-fold table (`fruit_id`, `box`, `defective`, `probability`), the fold plan
    (`outer_fold`, `box`, `role`) and the score scale. For every outer fold the cumulative
    logit model (`pearlatent.ordinal`) is fitted on the out-of-fold scores of the other three
    folds and predicts this fold. One partition, so there is no average over repeats.
    Out: `oof` with `scale`, `p_grade_0` .. `p_grade_3`, `assigned` and `expected_grade`.

    Same limit as notebook 12: the score of a training fruit comes from a network fitted
    partly on the held-out boxes; the ordinal step has four parameters, so the effect is small.
    """
    from pearlatent.ordinal import cross_validated_ordinal

    folds = plan.filter(pl.col("role") == "test").select(
        pl.lit(FOLD_REPEAT).alias("repeat"), pl.col("outer_fold").alias("fold"), "box"
    )
    p = cross_validated_ordinal(
        score_on_scale(oof["probability"].to_numpy(), scale),
        oof["defective"].to_numpy(),
        oof["box"].to_numpy(),
        folds,
        GRADES,
    )
    return oof.with_columns(
        scale=pl.lit(scale),
        **{f"p_grade_{k}": pl.Series(p[:, i]) for i, k in enumerate(GRADES)},
        assigned=pl.Series(np.array(GRADES)[p.argmax(axis=1)]),
        expected_grade=pl.Series(p @ np.array(GRADES, dtype=float)),
    )


def ordinal_for_run(run_dir: Path) -> pl.DataFrame:
    """The ordinal step on both scales for a finished run folder; writes two files there.

    `ordinal_predictions.parquet`: one row per fruit and scale. `ordinal_summary.csv`: the grade
    metrics of notebook 12 (`pearlatent.ordinal.grade_summary`) per scale, all fruit and split by
    cause (charter rule 5). Out: the summary table.
    """
    run_dir = Path(run_dir)
    oof = pl.read_parquet(run_dir / "oof_predictions.parquet")
    plan = pl.read_csv(run_dir / "fold_plan.csv")
    tables = [ordinal_step(oof, plan, scale) for scale in SCORE_SCALES]
    predictions = pl.concat(tables)
    predictions.write_parquet(run_dir / "ordinal_predictions.parquet")

    summary = pl.concat(
        [
            summary_by_cause(table).with_columns(scale=pl.lit(table["scale"][0]))
            for table in tables
        ]
    ).select("scale", pl.exclude("scale"))
    summary.write_csv(run_dir / "ordinal_summary.csv")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        print(summary.filter(pl.col("cause") == "all"))
    return summary


def summary_by_cause(table: pl.DataFrame) -> pl.DataFrame:
    """Grade metrics (`pearlatent.ordinal.grade_summary`) for all fruit and per cause.

    In: one row per fruit with `defective`, `cause` and `p_grade_0` .. `p_grade_3`. Grade 0
    fruit have cause "none"; each defect cause is reported with the grade 0 fruit beside it
    (charter rule 5). Out: one row per group ("all", "browning only", "cavity only", "both").
    """
    from pearlatent.ordinal import grade_summary

    groups = [("all", table)] + [
        (c, table.filter(pl.col("cause").is_in(["none", c])))
        for c in ("browning only", "cavity only", "both")
    ]
    rows = []
    for name, part in groups:
        probabilities = part.select([f"p_grade_{k}" for k in GRADES]).to_numpy()
        # A group may lack a grade (cavity only has almost no grade 3): recall is then NaN.
        with np.errstate(invalid="ignore", divide="ignore"):
            row = grade_summary(part["defective"].to_numpy(), probabilities, GRADES)
        rows.append({"cause": name, **row})
    return pl.DataFrame(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ordinal-for",
        type=str,
        default="",
        help="only run the ordinal step on this finished run folder",
    )
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default="binary",
        help="binary: run 1 on binary_23; grades: run 2 on the defective grade, cumulative head",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default="",
        help="outer folds to run, e.g. '1' or '1,3'; empty = all",
    )
    parser.add_argument(
        "--max-fruit-per-box", type=int, default=0, help="smoke run only; 0 = all fruit"
    )
    parser.add_argument(
        "--num-workers", type=int, default=None, help="default: num_workers in config"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="default: device in config"
    )
    parser.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
    parser.add_argument(
        "--augment", action="store_true", help="flip, rotate, scale the training fruit"
    )
    parser.add_argument(
        "--recompute-bn",
        action="store_true",
        help="recompute the batch normalisation averages after every epoch",
    )
    parser.add_argument(
        "--threshold-lr",
        type=float,
        default=0.0,
        help="run 2: learning rate of the three grade thresholds; 0 = as the network",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="start weights, batch order, augmentation; the validation boxes stay those of 369",
    )
    for name, value in HUGO_DEFAULTS.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=type(value), default=value
        )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch

    from pearlatent.config import load_config
    from pearlatent.device import (
        GPU_MEMORY_FRACTION,
        get_device,
        limit_gpu_memory,
        seed_everything,
    )
    from pearlatent.runs import new_run_dir, write_run_record

    args = parse_args(argv)
    if args.threshold_lr and args.target != "grades":
        raise SystemExit("--threshold-lr only applies to --target grades")
    if args.ordinal_for:
        ordinal_for_run(Path(args.ordinal_for))
        return
    settings = {name: getattr(args, name) for name in HUGO_DEFAULTS} | {
        "amp": args.amp,
        "augment": args.augment,
        "recompute_bn": args.recompute_bn,
        "threshold_lr": args.threshold_lr,
    }
    cfg = load_config()
    device = get_device(args.device or cfg.compute("device", "auto"))
    limit_gpu_memory(device)
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(cfg.compute("num_workers", 0))
    )
    ResNet3D = import_hugo_resnet(cfg.path("hugo_repo"))

    fruit = resnet_fruit(cfg, args.max_fruit_per_box)
    plan = fold_plan(
        read_outer_folds(cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv")
    )
    check_fold_plan(plan)
    missing = set(fruit["box"].unique().to_list()) - set(plan["box"].to_list())
    if missing:
        raise ValueError(f"boxes without an outer fold: {sorted(missing)}")
    folds = (
        [int(k) for k in args.folds.split(",")]
        if args.folds
        else sorted(plan["outer_fold"].unique().to_list())
    )

    target = args.target
    run_name = {"binary": "resnet18_binary23", "grades": "resnet18_grades"}[target]
    run_name += "_bn" if args.recompute_bn else ""
    run_name += "_aug" if args.augment else ""
    run_name += "_thresholds" if args.threshold_lr else ""
    run_name += f"_seed{args.seed}" if args.seed != SEED else ""
    run_name += "_smoke" if args.max_fruit_per_box else ""
    run_dir = new_run_dir(cfg.path("results_dir"), run_name)
    write_run_record(
        run_dir,
        {
            "seed": args.seed,
            "validation_box_seed": SEED,
            "augment_ranges": {"degrees": AUGMENT_DEGREES, "scale": AUGMENT_SCALE}
            if args.augment
            else None,
            "fold_repeat": FOLD_REPEAT,
            "n_validation_boxes": N_VALIDATION_BOXES,
            "folds": folds,
            "max_fruit_per_box": args.max_fruit_per_box,
            "fruit": fruit.height,
            "device": device,
            "gpu_memory_fraction": GPU_MEMORY_FRACTION if device == "cuda" else None,
            "num_workers": num_workers,
            "hugo_commit": PINNED_COMMIT,
            "target": target,
            "label": LABEL_COLUMN[target],
            "architecture": "train_clf_3d.ResNet3D, blocks 2-2-2-2, "
            + (
                "output 2, cross-entropy"
                if target == "binary"
                else "fc replaced by a cumulative head (3 ordered thresholds), "
                "mean binary cross-entropy over the thresholds"
            ),
            **settings,
        },
        root=cfg.root,
    )
    plan.write_csv(run_dir / "fold_plan.csv")
    print(f"device {device}; run folder {run_dir}")

    def dataset(rows: pl.DataFrame) -> VolumeDataset:
        paths = [cfg.path("ct_dir_2526") / f"{stem}.nii" for stem in rows["file_stem"]]
        return VolumeDataset(paths, rows[LABEL_COLUMN[target]].to_list())

    predictions = []
    for fold in folds:
        roles = plan.filter(pl.col("outer_fold") == fold).select("box", "role")
        part = fruit.join(roles, on="box", how="inner", validate="m:1")
        assert_no_group_leakage(part, group_col="box", split_col="role")
        counts = {
            r: part.filter(pl.col("role") == r).height
            for r in ("train", "validation", "test")
        }
        print(
            f"outer fold {fold}: {counts} fruit; test boxes "
            f"{sorted(part.filter(pl.col('role') == 'test')['box'].unique().to_list())}"
        )
        # Same seed in every fold, so a fold's result does not depend on which folds ran before.
        seed_everything(args.seed)
        data = {
            r: dataset(part.filter(pl.col("role") == r))
            for r in ("train", "validation")
        }
        workers = num_workers
        if args.recompute_bn:
            print("  reading the training and validation fruit into memory", flush=True)
            data = {role: InMemory(one) for role, one in data.items()}
            workers = 0  # nothing left to read from disk
        model, best_epoch = train_one_fold(
            ResNet3D,
            data,
            settings,
            device,
            workers,
            run_dir / f"log_fold{fold}.csv",
            target,
        )
        torch.save(model.state_dict(), run_dir / f"best_fold{fold}.pth")

        test_rows = part.filter(pl.col("role") == "test")
        loader = torch.utils.data.DataLoader(
            dataset(test_rows),
            # Small batches: this pass is in float32, which needs twice the memory of training's
            # mixed precision. The prediction of a fruit does not depend on its batch.
            batch_size=TEST_BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
        )
        test = run_epoch(
            model, loader, criterion_for(target), device, None, False, target
        )
        predictions.append(
            prediction_table(test_rows, test["probability"], target).with_columns(
                outer_fold=pl.lit(fold), best_epoch=pl.lit(best_epoch)
            )
        )
        score, label = binary23_view(test["probability"], test["label"], target)
        print(
            f"outer fold {fold}: best epoch {best_epoch}, test AUC (binary_23) "
            f"{safe_auc(label, score):.3f} on {test_rows.height} fruit"
        )

    out = pl.concat(predictions)
    out.write_parquet(run_dir / "oof_predictions.parquet")
    print(
        f"out-of-fold predictions for {out.height} fruit; pooled AUC (binary_23) "
        f"{safe_auc(out['binary_23'].to_numpy(), out['probability'].to_numpy()):.3f}"
    )
    all_folds = sorted(folds) == sorted(plan["outer_fold"].unique().to_list())
    if target == "binary" and all_folds:
        ordinal_for_run(run_dir)
    elif target == "binary":
        print("ordinal step skipped: it needs the out-of-fold score of every fold")
    else:
        # Run 2 gives grade probabilities itself; the same metrics as the ordinal step.
        summary = summary_by_cause(out)
        summary.write_csv(run_dir / "grade_summary.csv")
        for fold in folds:
            state = torch.load(run_dir / f"best_fold{fold}.pth", map_location="cpu")
            gaps = torch.nn.functional.softplus(state["fc.gaps"]).tolist()
            print(
                f"fold {fold}: gaps between the thresholds {gaps[0]:.2f}, {gaps[1]:.2f}"
            )
        with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=3):
            print(summary.filter(pl.col("cause") == "all"))
    print(f"wrote {run_dir}")


def prediction_table(
    rows: pl.DataFrame, probability: np.ndarray, target: str
) -> pl.DataFrame:
    """The held-out fruit with their predictions, one row per fruit.

    Run 1: `probability` = P(binary_23 = 1). Run 2: `p_at_least_1` .. `p_at_least_3`,
    `p_grade_0` .. `p_grade_3`, the most probable grade `assigned`, the probability-weighted
    `expected_grade`, and `probability` = P(>= 2), so the binary_23 AUC is read the same way
    in both runs.
    """
    rows = rows.drop("file_stem")
    if target == "binary":
        return rows.with_columns(probability=pl.Series(probability))
    grades = grade_probabilities(probability)
    return rows.with_columns(
        **{f"p_at_least_{k}": pl.Series(probability[:, k - 1]) for k in (1, 2, 3)},
        **{f"p_grade_{k}": pl.Series(grades[:, k]) for k in GRADES},
        assigned=pl.Series(np.array(GRADES)[grades.argmax(axis=1)]),
        expected_grade=pl.Series(grades @ np.array(GRADES, dtype=float)),
        probability=pl.Series(probability[:, 1]),
    )


if __name__ == "__main__":
    main()
