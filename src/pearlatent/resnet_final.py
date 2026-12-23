"""The one ResNet-18 of the sealed test: training on the open boxes, and its predictions.

Protocol (`docs/sealed_test_protocol.md`, sections 2 and 6): one network on the 12 open 2526 boxes, 2 of them
kept apart for early stopping. Recipe and seed: the second recipe with seed 369 (`docs/methods_resnet.md`,
sections 11b and 11e), the same settings as run `RESNET_RUN_DIRS["second recipe, seed 369"]`; they are read
from that run's `run.json`, not typed again. The validation boxes are drawn with seed 369 from the 12 boxes.

**Training** (this command, on the lab workstation) reads open fruit only and does not need the sealed volumes:

    uv run python -m pearlatent.resnet_final --smoke     # 3 fruit per box, 1 epoch
    uv run python -m pearlatent.resnet_final

It writes `results/<run_id>_resnet18_final/`: `best.pth`, `log.csv`, `roles.csv` (the role of every box) and
`run.json`. There is no test score: no open box is left to test on.

**Prediction** (`predict`) is called by `pearlatent.sealed_test`, on the Mac. **Cut-off** (`resnet_cutoff`):
Youden on the out-of-fold probabilities of the cross-validation run, as for the PLS-DA rows. Those come from
networks trained on 7 boxes, this one is trained on 10.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ROW = "resnet18"
CV_RUN = "second recipe, seed 369"
RUN_NAME = "resnet18_final"
N_FRUIT = 305  # the open 2526 fruit since the second cut check


def final_roles(boxes: list[str], n_validation_boxes: int, seed: int) -> pl.DataFrame:
    """One row per box with `role` "train" or "validation" (`n_validation_boxes` drawn with `seed`).

    The draw is over the sorted names, so it does not depend on the order of `boxes`.
    """
    names = sorted(set(boxes))
    drawn = set(
        np.random.default_rng(seed)
        .choice(names, size=n_validation_boxes, replace=False)
        .tolist()
    )
    return pl.DataFrame(
        {
            "box": names,
            "role": ["validation" if b in drawn else "train" for b in names],
        }
    )


def cv_settings(cfg) -> dict:
    """The parameters of the cross-validation run whose recipe is used."""
    from pearlatent.runs import RESNET_RUN_DIRS

    run = cfg.path("results_dir") / RESNET_RUN_DIRS[CV_RUN]
    return json.loads((run / "run.json").read_text(encoding="utf-8"))["params"]


def resnet_cutoff(cfg) -> float:
    """Youden cut-off from the out-of-fold probabilities of the cross-validation run."""
    from pearlatent.plsda import youden_cutoff
    from pearlatent.runs import RESNET_RUN_DIRS

    saved = pl.read_parquet(
        cfg.path("results_dir") / RESNET_RUN_DIRS[CV_RUN] / "oof_predictions.parquet"
    )
    return youden_cutoff(
        saved["probability"].cast(pl.Float64).to_numpy(), saved["binary_23"].to_numpy()
    )


def final_run(cfg) -> Path:
    """The finished final run. Raises when there is none, or more than one to choose from."""
    runs = [
        p
        for p in sorted(cfg.path("results_dir").glob(f"*_{RUN_NAME}"))
        if (p / "best.pth").exists()
    ]
    if len(runs) != 1:
        raise SystemExit(
            f"expected one finished {RUN_NAME} run in results/, found {len(runs)}"
        )
    return runs[0]


def predict(cfg, weights: Path, fruit: pl.DataFrame) -> np.ndarray:
    """P(not consumable) of every fruit from one saved network, on the CPU, in the order of `fruit`.

    In: the weights file; a table with `season` and `file_stem`. No label is read.
    """
    import torch

    from pearlatent.resnet_baseline import (
        TEST_BATCH_SIZE,
        VolumeDataset,
        build_model,
        import_hugo_resnet,
        output_probabilities,
    )

    model = build_model(
        import_hugo_resnet(cfg.path("hugo_repo")), cv_settings(cfg), "binary"
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    paths = [
        cfg.path(f"ct_dir_{season}") / f"{stem}.nii"
        for season, stem in fruit.select("season", "file_stem").iter_rows()
    ]
    # The dataset wants a label per volume; it is not used here.
    loader = torch.utils.data.DataLoader(
        VolumeDataset(paths, [0] * len(paths)),
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
    )
    with torch.inference_mode():
        parts = [output_probabilities(model(x), "binary").numpy() for x, _ in loader]
    return np.concatenate(parts).astype(float)


def main(argv: list[str] | None = None) -> None:
    """Train the final network once and save it."""
    import torch

    from pearlatent.config import load_config
    from pearlatent.device import get_device, limit_gpu_memory, seed_everything
    from pearlatent.resnet_baseline import (
        HUGO_DEFAULTS,
        InMemory,
        VolumeDataset,
        import_hugo_resnet,
        resnet_fruit,
        train_one_fold,
    )
    from pearlatent.runs import RESNET_RUN_DIRS, new_run_dir, write_run_record
    from pearlatent.splits import assert_no_group_leakage

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="3 fruit per box, 1 epoch")
    args = parser.parse_args(argv)

    cfg = load_config()
    source = cv_settings(cfg)
    settings = {
        name: source[name]
        for name in (*HUGO_DEFAULTS, "amp", "augment", "recompute_bn", "threshold_lr")
    }
    seed, box_seed = source["seed"], source["validation_box_seed"]
    device = get_device(cfg.compute("device", "auto"))
    if not args.smoke:
        if device != "cuda":
            raise SystemExit(
                "the full run needs the GPU: the recipe uses mixed precision"
            )
        # A start that crashed has no weights and does not block a new one.
        done = sorted(cfg.path("results_dir").glob(f"*_{RUN_NAME}/best.pth"))
        if done:
            raise SystemExit(f"a final run exists already: {done[-1].parent.name}")
    limit_gpu_memory(device)

    fruit = resnet_fruit(cfg, 3 if args.smoke else 0)
    if not args.smoke and fruit.height != N_FRUIT:
        raise ValueError(f"{fruit.height} fruit, expected {N_FRUIT}")
    roles = final_roles(fruit["box"].to_list(), source["n_validation_boxes"], box_seed)
    part = fruit.join(roles, on="box", how="inner", validate="m:1")
    assert_no_group_leakage(part, group_col="box", split_col="role")
    print(f"{part.height} fruit in {roles.height} open boxes")
    print(
        part.group_by("role")
        .agg(
            boxes=pl.col("box").unique().sort().str.join(" "),
            fruit=pl.len(),
            not_consumable=pl.col("binary_23").sum(),
        )
        .sort("role")
    )

    if args.smoke:
        settings["epochs"] = 1
    run_dir = new_run_dir(
        cfg.path("results_dir"), RUN_NAME + ("_smoke" if args.smoke else "")
    )
    write_run_record(
        run_dir,
        {
            "what": "the one ResNet-18 of the sealed test (docs/sealed_test_protocol.md)",
            "recipe_from": RESNET_RUN_DIRS[CV_RUN],
            "seed": seed,
            "validation_box_seed": box_seed,
            "validation_boxes": roles.filter(pl.col("role") == "validation")[
                "box"
            ].to_list(),
            "fruit": part.height,
            "device": device,
            "hugo_commit": source["hugo_commit"],
            "smoke": args.smoke,
            **settings,
        },
        root=cfg.root,
    )
    roles.write_csv(run_dir / "roles.csv")
    print(f"device {device}; run folder {run_dir}")

    # The same order of steps as one fold of `resnet_baseline`.
    seed_everything(seed)
    print("reading the fruit into memory", flush=True)
    data = {}
    for role in ("train", "validation"):
        rows = part.filter(pl.col("role") == role)
        paths = [cfg.path("ct_dir_2526") / f"{s}.nii" for s in rows["file_stem"]]
        data[role] = InMemory(VolumeDataset(paths, rows["binary_23"].to_list()))
    model, best_epoch = train_one_fold(
        import_hugo_resnet(cfg.path("hugo_repo")),
        data,
        settings,
        device,
        0,
        run_dir / "log.csv",
    )
    torch.save(model.state_dict(), run_dir / "best.pth")
    print(f"kept epoch {best_epoch}; wrote {run_dir}")


if __name__ == "__main__":
    main()
