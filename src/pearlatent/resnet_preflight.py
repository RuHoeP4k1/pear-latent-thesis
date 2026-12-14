"""Check, in a few minutes, that the ResNet-18 run will not fail or hang on a new machine.

Run this first on the lab workstation, before `pearlatent.resnet_baseline`:

    uv run python -m pearlatent.resnet_preflight

What it checks, in order (each prints PASS, WARN or FAIL with the numbers behind it):

1. Paths: the CT folder, Hugo's clone at the pinned commit, the outer folds, the volume
   decisions, and that the results folder is writable with enough free disk.
2. Volumes: every one of the (about 315) volume files exists; a few load as 128 x 128 x 128.
3. Device: PyTorch and CUDA versions, GPU name, total and free GPU memory, and the
   `nvidia-smi` table (shows other users' processes on the GPU).
4. Data loader: two real batches through a DataLoader with the configured `num_workers` and a
   timeout. A loader that hangs (a common failure with worker processes) fails here after
   `LOADER_TIMEOUT_S` seconds instead of freezing the full run.
5. Training step: a few forward + backward passes at the real batch size (16) on real volumes,
   for both targets (run 1 `binary`, run 2 `grades`), in float32 and, on CUDA, with mixed
   precision. Prints peak GPU memory and seconds per step, and from that an estimate of the
   hours for a full run.

A watchdog (`faulthandler.dump_traceback_later`) stops the whole check if it is stuck for
`WATCHDOG_S` seconds, and prints where it was stuck.

Nothing is trained or saved: no run folder, no weights. Output is the printed report only.
"""

from __future__ import annotations

import argparse
import faulthandler
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Seconds a DataLoader may wait for one batch before it is called hung. One volume is about
# 8 MB; even a slow network disk reads a batch of 16 in well under a minute.
LOADER_TIMEOUT_S = 120
# Seconds the whole check may be stuck before the watchdog stops it (model build, a GPU step).
WATCHDOG_S = 900
# Free disk needed in the results folder. Weights of one fold at base_channels 16 are a few
# MB; 1 GB leaves room for logs and both runs many times over.
MIN_FREE_DISK_GB = 1.0
# Peak GPU memory above this share of the total is a WARN: other users or memory
# fragmentation can push it over during the run.
MEMORY_WARN_SHARE = 0.85
# Volumes actually loaded in check 2 (all are checked for existence).
N_VOLUMES_LOADED = 3
# Training steps timed in check 5; the first is not timed (CUDA warms up, cuDNN picks kernels).
N_TIMED_STEPS = 3


@dataclass
class Check:
    name: str
    status: str  # "PASS", "WARN" or "FAIL"
    detail: str


def report(check: Check) -> Check:
    """Print one check result and return it unchanged."""
    print(f"[{check.status}] {check.name}: {check.detail}", flush=True)
    return check


# ---------------------------------------------------------------------------
# Pure helpers (tested in tests/test_resnet_preflight.py)
# ---------------------------------------------------------------------------


def memory_status(
    peak_gb: float, total_gb: float, warn_share: float = MEMORY_WARN_SHARE
) -> str:
    """PASS when the peak memory is below `warn_share` of the total, WARN up to the total,
    FAIL above it."""
    if peak_gb > total_gb:
        return "FAIL"
    if peak_gb > warn_share * total_gb:
        return "WARN"
    return "PASS"


def estimate_run_hours(
    seconds_per_train_step: float,
    n_train: int,
    n_validation: int,
    batch_size: int,
    epochs: int,
    folds: int,
) -> float:
    """Upper bound on the hours of one full run (one target), from the time of one step.

    In: seconds per training step (forward + backward of one batch), fruit per role in one
    fold, and the settings. Assumption: an evaluation step (forward only) costs about one
    third of a training step, a common rule of thumb for convolutional networks. Upper bound,
    because early stopping usually ends a fold before `epochs`.
    """
    train_steps = int(np.ceil(n_train / batch_size))
    validation_steps = int(np.ceil(n_validation / batch_size))
    seconds_per_epoch = seconds_per_train_step * (train_steps + validation_steps / 3)
    return seconds_per_epoch * epochs * folds / 3600


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_paths(cfg) -> list[Check]:
    """Check 1: every input the run reads exists, and the results folder takes a file."""
    from pearlatent.encoding import PINNED_COMMIT, hugo_commit

    checks = []
    for key in ("ct_dir_2526", "hugo_repo", "derived_dir", "results_dir"):
        path = cfg.path(key)
        ok = path.exists()
        checks.append(report(Check(f"path {key}", "PASS" if ok else "FAIL", str(path))))

    repo = cfg.path("hugo_repo")
    if repo.exists():
        commit = hugo_commit(repo)
        ok = commit.startswith(PINNED_COMMIT)
        checks.append(
            report(
                Check(
                    "Hugo's clone at pinned commit",
                    "PASS" if ok else "FAIL",
                    f"{commit[:7]} (expected {PINNED_COMMIT})",
                )
            )
        )

    for name in ("outer_folds_20/outer_folds.csv", "volume_decisions.csv"):
        path = cfg.path("derived_dir") / name
        checks.append(
            report(
                Check(f"file {name}", "PASS" if path.exists() else "FAIL", str(path))
            )
        )

    results = cfg.path("results_dir")
    if results.exists():
        probe = results / ".preflight_write_test"
        try:
            probe.write_text("ok")
            probe.unlink()
            free_gb = shutil.disk_usage(results).free / 1024**3
            status = "PASS" if free_gb >= MIN_FREE_DISK_GB else "FAIL"
            checks.append(
                report(
                    Check("results folder writable", status, f"{free_gb:.1f} GB free")
                )
            )
        except OSError as error:
            checks.append(report(Check("results folder writable", "FAIL", str(error))))
    return checks


def check_volumes(fruit, ct_dir: Path) -> list[Check]:
    """Check 2: every volume file exists; the first `N_VOLUMES_LOADED` load as 128³ in [0, 1]."""
    import nibabel as nib

    from pearlatent.pooling import scale_minmax

    paths = [ct_dir / f"{stem}.nii" for stem in fruit["file_stem"]]
    missing = [p.name for p in paths if not p.exists()]
    checks = [
        report(
            Check(
                "volume files exist",
                "FAIL" if missing else "PASS",
                f"{len(paths) - len(missing)} of {len(paths)} found"
                + (f"; missing e.g. {missing[:5]}" if missing else ""),
            )
        )
    ]
    for path in [p for p in paths if p.exists()][:N_VOLUMES_LOADED]:
        start = time.perf_counter()
        volume = scale_minmax(np.asarray(nib.load(path).dataobj))
        seconds = time.perf_counter() - start
        ok = volume.shape == (128, 128, 128)
        checks.append(
            report(
                Check(
                    f"load {path.name}",
                    "PASS" if ok else "FAIL",
                    f"shape {volume.shape}, range {volume.min():.2f} to {volume.max():.2f}, "
                    f"{seconds:.2f} s",
                )
            )
        )
    return checks


def check_device(device: str) -> list[Check]:
    """Check 3: what PyTorch sees, and who else is on the GPU."""
    import torch

    from pearlatent.device import describe_device

    info = describe_device(device)
    checks = [
        report(
            Check(
                "device",
                "PASS",
                f"{info.device} ({info.name}); torch {info.torch_version}, "
                f"CUDA in wheel {info.cuda_version}",
            )
        )
    ]
    if device == "cuda":
        free, total = (b / 1024**3 for b in torch.cuda.mem_get_info())
        # Another user holding memory shows here as free well below total.
        status = "PASS" if free > 0.9 * total else "WARN"
        checks.append(
            report(Check("GPU memory free", status, f"{free:.1f} of {total:.1f} GB"))
        )
    elif shutil.which("nvidia-smi"):
        # A GPU exists but PyTorch does not use it: the CUDA wheel does not match the driver
        # (docs/workflow.md section 4).
        checks.append(
            report(
                Check(
                    "CUDA available", "FAIL", "nvidia-smi exists but torch sees no GPU"
                )
            )
        )
    if shutil.which("nvidia-smi"):
        table = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=30
        )
        print(table.stdout, flush=True)
    return checks


def check_loader(dataset, batch_size: int, num_workers: int, device: str):
    """Check 4: two batches through a DataLoader with worker processes and a timeout.

    Out: the check result and the first batch (reused in check 5, so that the training step
    runs on real volumes).
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device == "cuda",
        # `timeout` only works with worker processes; with 0 workers loading runs in this
        # process, and the watchdog covers a hang there.
        timeout=LOADER_TIMEOUT_S if num_workers > 0 else 0,
    )
    start = time.perf_counter()
    try:
        batches = []
        for batch in loader:
            batches.append(batch)
            if len(batches) == 2:
                break
    except RuntimeError as error:
        return report(Check("data loader", "FAIL", str(error).splitlines()[0])), None
    seconds = time.perf_counter() - start
    x, _ = batches[0]
    return (
        report(
            Check(
                "data loader",
                "PASS",
                f"2 batches of {batch_size} in {seconds:.1f} s with {num_workers} workers; "
                f"batch shape {tuple(x.shape)}",
            )
        ),
        batches[0],
    )


def check_training_step(
    ResNet3D, settings: dict, device: str, batch, target: str, amp: bool, augment=None
):
    """Check 5: forward + backward at the real batch size; peak memory and seconds per step.

    Out: the check result and the seconds per step (None on failure). The model and optimizer
    are thrown away afterwards; nothing is saved. `augment`: a function on the batch, applied in
    every step as in training (`resnet_baseline.augment_batch`).
    """
    import torch

    from pearlatent.resnet_baseline import build_model, criterion_for

    label = f"training step, target {target}, " + (
        "mixed precision" if amp else "float32"
    )
    label += ", augmented" if augment is not None else ""
    x, y = batch
    if target == "grades":
        # The first batch holds binary labels; any grades 0 to 3 do for timing and memory.
        y = torch.arange(len(y)) % 4
    x, y = x.to(device), y.to(device)

    model = build_model(ResNet3D, settings, target).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    criterion = criterion_for(target)
    # The same gradient scaler as resnet_baseline.train_one_fold, so time and memory match.
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def step():
        with torch.autocast("cuda", enabled=amp and device == "cuda"):
            loss = criterion(model(x if augment is None else augment(x)), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()  # GPU work is asynchronous; wait before reading the clock
        return float(loss.detach())

    try:
        step()  # warm-up, not timed
        start = time.perf_counter()
        losses = [step() for _ in range(N_TIMED_STEPS)]
        seconds = (time.perf_counter() - start) / N_TIMED_STEPS
    except torch.OutOfMemoryError:
        return report(
            Check(label, "FAIL", "CUDA out of memory at the real batch size")
        ), None

    finite = all(np.isfinite(losses))
    detail = f"{seconds:.2f} s per step, loss {losses[-1]:.3f}"
    status = "PASS" if finite else "FAIL"
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        memory = memory_status(peak, total)
        status = (
            "FAIL"
            if "FAIL" in (status, memory)
            else memory
            if status == "PASS"
            else status
        )
        # Reserved = what PyTorch holds on the GPU, including free blocks it keeps for reuse;
        # this plus the desktop programs has to fit in the GPU.
        reserved = torch.cuda.max_memory_reserved() / 1024**3
        detail += (
            f", peak memory {peak:.1f} (reserved {reserved:.1f}) of {total:.1f} GB"
        )
    if not finite:
        detail += " (loss not finite)"
    return report(Check(label, status, detail)), seconds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    from pearlatent.config import load_config
    from pearlatent.device import get_device, limit_gpu_memory, seed_everything
    from pearlatent.resnet_baseline import (
        HUGO_DEFAULTS,
        N_VALIDATION_BOXES,
        SEED,
        VolumeDataset,
        fold_plan,
        import_hugo_resnet,
        read_outer_folds,
        resnet_fruit,
    )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--device", type=str, default=None, help="default: device in config"
    )
    parser.add_argument(
        "--num-workers", type=int, default=None, help="default: num_workers in config"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="only time the mixed-precision step without and with augmentation (1 minute)",
    )
    args = parser.parse_args(argv)

    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    cfg = load_config()
    device = get_device(args.device or cfg.compute("device", "auto"))
    limit_gpu_memory(device)  # as in the training run
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(cfg.compute("num_workers", 0))
    )
    seed_everything(SEED)
    settings = dict(HUGO_DEFAULTS)

    print("== 1. paths ==")
    checks = check_paths(cfg)
    if any(c.status == "FAIL" for c in checks):
        print("Stopped: fix the paths in config/local.toml first.")
        return 1

    print("== 2. volumes ==")
    fruit = resnet_fruit(cfg)
    checks += check_volumes(fruit, cfg.path("ct_dir_2526"))

    print("== 3. device ==")
    checks += check_device(device)

    print("== 4. data loader ==")
    dataset = VolumeDataset(
        [cfg.path("ct_dir_2526") / f"{s}.nii" for s in fruit["file_stem"]],
        fruit["binary_23"].to_list(),
    )
    loader_check, batch = check_loader(
        dataset, settings["batch_size"], num_workers, device
    )
    checks.append(loader_check)

    if args.augment and batch is not None:
        from pearlatent.resnet_baseline import augment_batch

        print("== 5. training step without and with augmentation ==")
        ResNet3D = import_hugo_resnet(cfg.path("hugo_repo"))
        for augment in (None, augment_batch):
            check, _ = check_training_step(
                ResNet3D, settings, device, batch, "binary", True, augment
            )
            checks.append(check)
        faulthandler.cancel_dump_traceback_later()
        return int(any(c.status == "FAIL" for c in checks))

    print("== 5. training step ==")
    hours = {}
    if batch is not None:
        ResNet3D = import_hugo_resnet(cfg.path("hugo_repo"))
        plan = fold_plan(
            read_outer_folds(
                cfg.path("derived_dir") / "outer_folds_20" / "outer_folds.csv"
            )
        )
        n_folds = plan["outer_fold"].n_unique()
        # Fruit per role in an average fold: 3 of 12 boxes test, N_VALIDATION_BOXES validate.
        n_boxes = plan["box"].n_unique()
        per_box = fruit.height / n_boxes
        n_validation = round(N_VALIDATION_BOXES * per_box)
        n_train = round((n_boxes - n_boxes // n_folds - N_VALIDATION_BOXES) * per_box)
        modes = [False, True] if device == "cuda" else [False]
        for target in ("binary", "grades"):
            for amp in modes:
                check, seconds = check_training_step(
                    ResNet3D, settings, device, batch, target, amp
                )
                checks.append(check)
                if seconds is not None:
                    hours[(target, amp)] = estimate_run_hours(
                        seconds,
                        n_train,
                        n_validation,
                        settings["batch_size"],
                        settings["epochs"],
                        n_folds,
                    )
        print(
            f"time estimate: {n_folds} folds, about {n_train} train and {n_validation} "
            f"validation fruit per fold, at most {settings['epochs']} epochs"
        )
        for (target, amp), h in hours.items():
            mode = "mixed precision" if amp else "float32"
            print(
                f"  target {target}, {mode}: at most {h:.1f} hours (early stopping: less)"
            )

    faulthandler.cancel_dump_traceback_later()
    counts = {s: sum(c.status == s for c in checks) for s in ("PASS", "WARN", "FAIL")}
    print(
        f"== summary: {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL =="
    )
    for c in checks:
        if c.status != "PASS":
            print(f"  [{c.status}] {c.name}: {c.detail}")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
