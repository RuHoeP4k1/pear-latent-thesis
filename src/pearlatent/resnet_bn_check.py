"""Diagnostic for run 1 of the ResNet-18: do the stored batch normalisation averages cause the
spikes in the validation loss? (14 December 2026)

Background. Batch normalisation rescales every channel. During training it uses the mean and
variance of the current batch of 16 fruit. For validation it uses stored averages, updated a
little (10 %) with every training batch, so they follow the last batches most. If they do not
fit the current weights, all validation predictions can be off although the weights are fine.

What this does. It trains one fold with the settings and seed of run 1. After every epoch it
measures the validation loss twice, with the same weights:

- "stored": with the stored averages, as run 1 did;
- "recomputed": on a copy of the network whose averages are computed afresh over the training
  fruit (the plain mean over the batches, no weight update).

How to read it (fixed before the run). A spike is an epoch after epoch 10 with a stored loss
above 1.5. A spike is "removed" when the recomputed loss of that epoch is below 1.0.

- Most spikes removed: the stored averages are the cause; recomputing them is the fix.
- Most spikes stay: the weights themselves got worse; look at the size of the updates.

It changes nothing in run 1 or run 2. The test boxes of the fold are not loaded. There is no
early stopping: it runs a fixed number of epochs, by default the 46 that fold 2 ran in run 1.
GPU arithmetic is not bitwise repeatable, so the spikes need not fall on the same epochs.

Run: `uv run --no-sync python -m pearlatent.resnet_bn_check --amp`
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import polars as pl

from pearlatent.resnet_baseline import (
    HUGO_DEFAULTS,
    SEED,
    VolumeDataset,
    build_model,
    check_fold_plan,
    criterion_for,
    fold_plan,
    import_hugo_resnet,
    read_outer_folds,
    resnet_fruit,
    run_epoch,
    safe_auc,
)
from pearlatent.splits import assert_no_group_leakage

FIRST_EPOCH = 11  # run 1 could not keep an earlier epoch (`min_epochs` = 10)
SPIKE_LOSS = 1.5  # stored loss above this = spike (the grey bands in the plot of run 1)
REMOVED_LOSS = 1.0  # recomputed loss below this = the spike is gone


class InMemory:
    """All (volume, label) pairs of a dataset read once and kept in memory.

    Every epoch here passes over the fruit more often than run 1, so reading from disk each
    time would dominate the run time. About 8 MB per fruit, 2 GB for one fold.
    """

    def __init__(self, dataset):
        self.items = [dataset[i] for i in range(len(dataset))]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]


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


def rng_state() -> tuple:
    """The state of PyTorch's random generators (processor and GPU)."""
    import torch

    gpu = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return torch.get_rng_state(), gpu


def restore_rng(state: tuple) -> None:
    import torch

    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])


def train_and_measure(
    ResNet3D, data: dict, settings: dict, device: str, run_epochs: int, on_epoch=None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Train as `resnet_baseline.train_one_fold`, measuring the validation loss both ways.

    In: `data` with "train" and "validation" datasets, the settings of run 1, the number of
    epochs to run. The learning rate schedule still covers `settings["epochs"]` (100), as in
    run 1. `on_epoch` gets every finished row. Out: one row per epoch, and one row per epoch
    and validation fruit (`row` = position in the validation set) with both probabilities.
    """
    import torch
    from torch.utils.data import DataLoader

    amp = settings["amp"]
    model = build_model(ResNet3D, settings, "binary").to(device)
    criterion = criterion_for("binary")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["epochs"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")
    size = settings["batch_size"]
    train_loader = DataLoader(data["train"], batch_size=size, shuffle=True)
    validation_loader = DataLoader(data["validation"], batch_size=size, shuffle=False)
    # drop_last: every batch has 16 fruit, so each counts equally in the plain mean.
    average_loader = DataLoader(
        data["train"], batch_size=size, shuffle=True, drop_last=True
    )

    rows, fruit_rows = [], []
    for epoch in range(1, run_epochs + 1):
        start = time.perf_counter()
        train = run_epoch(
            model, train_loader, criterion, device, optimizer, amp, "binary", scaler
        )
        stored = run_epoch(
            model, validation_loader, criterion, device, None, amp, "binary"
        )
        scheduler.step()

        # The extra measurement draws random numbers (batch order). Put the generators back
        # afterwards, so the training sees the same random numbers as without it.
        state = rng_state()
        fresh = recompute_batchnorm(model, average_loader, device, amp)
        recomputed = run_epoch(
            fresh, validation_loader, criterion, device, None, amp, "binary"
        )
        restore_rng(state)

        row = {"epoch": epoch, "train_loss": train["loss"]}
        for name, result in (("stored", stored), ("recomputed", recomputed)):
            row[f"loss_{name}"] = result["loss"]
            row[f"auc_{name}"] = safe_auc(result["label"], result["probability"])
            # The mean probability shows a shift of all fruit up or down.
            row[f"mean_probability_{name}"] = float(result["probability"].mean())
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
        fruit_rows.append(
            pl.DataFrame(
                {
                    "epoch": np.full(len(stored["label"]), epoch),
                    "row": np.arange(len(stored["label"])),
                    "binary_23": stored["label"],
                    "probability_stored": stored["probability"],
                    "probability_recomputed": recomputed["probability"],
                }
            )
        )
        if on_epoch is not None:
            on_epoch(row)
    return pl.DataFrame(rows), pl.concat(fruit_rows)


def verdict(epochs: pl.DataFrame) -> dict:
    """Count the spikes and how many the recomputed averages remove (rule in the docstring)."""
    late = epochs.filter(pl.col("epoch") >= FIRST_EPOCH)
    spikes = late.filter(pl.col("loss_stored") > SPIKE_LOSS)
    return {
        "epochs_looked_at": late.height,
        "spikes_stored": spikes.height,
        "spikes_removed": spikes.filter(
            pl.col("loss_recomputed") < REMOVED_LOSS
        ).height,
        # Spikes that appear only with recomputed averages would speak against the fix.
        "spikes_recomputed": late.filter(pl.col("loss_recomputed") > SPIKE_LOSS).height,
        "median_loss_stored": late["loss_stored"].median(),
        "median_loss_recomputed": late["loss_recomputed"].median(),
        "lowest_loss_stored": late["loss_stored"].min(),
        "lowest_loss_recomputed": late["loss_recomputed"].min(),
    }


def main(argv: list[str] | None = None) -> None:
    from pearlatent.config import load_config
    from pearlatent.device import get_device, seed_everything
    from pearlatent.runs import new_run_dir, write_run_record

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--run-epochs", type=int, default=46)
    parser.add_argument("--max-fruit-per-box", type=int, default=0, help="smoke run")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--amp", action="store_true", help="mixed precision, as run 1")
    args = parser.parse_args(argv)

    settings = dict(HUGO_DEFAULTS) | {"amp": args.amp}
    cfg = load_config()
    device = get_device(args.device or cfg.compute("device", "auto"))
    ResNet3D = import_hugo_resnet(cfg.path("hugo_repo"))

    fruit = resnet_fruit(cfg, args.max_fruit_per_box)
    plan = fold_plan(
        read_outer_folds(cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv")
    )
    check_fold_plan(plan)
    roles = plan.filter(pl.col("outer_fold") == args.fold).select("box", "role")
    part = fruit.join(roles, on="box", how="inner", validate="m:1")
    assert_no_group_leakage(part, group_col="box", split_col="role")

    name = "resnet18_bn_check" + ("_smoke" if args.max_fruit_per_box else "")
    run_dir = new_run_dir(cfg.path("results_dir"), name)
    write_run_record(
        run_dir,
        {
            "seed": SEED,
            "fold": args.fold,
            "run_epochs": args.run_epochs,
            "max_fruit_per_box": args.max_fruit_per_box,
            "device": device,
            "spike_loss": SPIKE_LOSS,
            "removed_loss": REMOVED_LOSS,
            **settings,
        },
        root=cfg.root,
    )

    data, validation_rows = {}, None
    for role in ("train", "validation"):  # the test boxes are not loaded
        rows = part.filter(pl.col("role") == role)
        print(
            f"fold {args.fold} {role}: {rows.height} fruit, boxes "
            f"{sorted(rows['box'].unique().to_list())}; reading into memory",
            flush=True,
        )
        paths = [cfg.path("ct_dir_2526") / f"{stem}.nii" for stem in rows["file_stem"]]
        data[role] = InMemory(VolumeDataset(paths, rows["binary_23"].to_list()))
        if role == "validation":
            validation_rows = rows.select("fruit_id", "box").with_row_index("row")

    def show(row: dict) -> None:
        print(
            f"epoch {row['epoch']:>2}: train {row['train_loss']:.3f} | validation loss "
            f"stored {row['loss_stored']:.3f}, recomputed {row['loss_recomputed']:.3f} | "
            f"AUC stored {row['auc_stored']:.3f}, recomputed {row['auc_recomputed']:.3f} | "
            f"{row['seconds']:.0f} s",
            flush=True,
        )

    # Seeded right before the network is built, as in run 1.
    seed_everything(SEED)
    epochs, per_fruit = train_and_measure(
        ResNet3D, data, settings, device, args.run_epochs, show
    )
    epochs.write_csv(run_dir / "epochs.csv")
    per_fruit.with_columns(pl.col("row").cast(pl.UInt32)).join(
        validation_rows.with_columns(pl.col("row").cast(pl.UInt32)), on="row"
    ).write_parquet(run_dir / "validation_predictions.parquet")
    if args.run_epochs >= FIRST_EPOCH:
        print("\nSummary, epoch 11 and later")
        for key, value in verdict(epochs).items():
            print(
                f"  {key}: {value:.3f}"
                if isinstance(value, float)
                else f"  {key}: {value}"
            )
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
