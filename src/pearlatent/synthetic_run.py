"""Hugo's 6,000 generated pears: file checks, Med3D features and encoding (18 December 2026).

What the generated pears are: `docs/methods_counterfactuals.md` section 17 (Hugo, mail of
16 December 2026): a diffusion model on the latent of his VAE, unconditional, no seed, no grade;
decoded with `checkpoint.pth`, not with `best.pth` (the state we encode with). Downloaded from
ManGO (`/set/home/MeBioS_Postharvest/Pear/Conference/synthetic_data`) to `synthetic_dir` in
`config/local.toml`: `0.nii` to `5999.nii`, uint16, 128³, the same storage as the real volumes.

Two stages, run in this order by `main`:

1. `check_and_med3d`: reads every generated pear once and writes
   - `features.npy` (n, 512): Med3D features exactly as `pearlatent.med3d_features` makes them for
     the real pears (min-max scaling, z-score inside the fruit, 0 outside, mean of layer4);
   - `stray.parquet`: per volume, the bright voxels that are not part of the fruit (see
     `stray_voxels`), because step 0 showed bright blobs at the volume edge in 2 of 10 pears.
   The same for the 188 `decoded` volumes of the wedge-edit run (real 2526 pears, unchanged
   latent, decoded with `best.pth`): the yardstick for "decoded against scanned". The stray
   measure is also taken on the real open fruit, as the yardstick for that measure.
2. `encode`: the generated pears through our encoder (`best.pth`, CPU, float32, as the real
   pears), with `pearlatent.encode_run.encode_in_chunks` (chunks of 20, resumable). No decoding.

Usage:
    uv run python -m pearlatent.synthetic_run                    # both stages, new run folders
    uv run python -m pearlatent.synthetic_run --resume-encode <run folder name>
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

# The decoded real pears that serve as yardstick (run of 16 December 2026, step `decoded`).
WEDGE_RUN_DIR = "wedge_edits/20261216T101741Z_wedge_edits"
N_GENERATED = 6000
# A generated pear with more stray voxels than this is labelled `noisy` (not excluded);
# evidence in docs/outlier_rule.md section 13 (Ruben, 18 December 2026).
NOISY_THRESHOLD = 300


def generated_volumes(folder: Path) -> pl.DataFrame:
    """Table of the generated pears: `fruit_id` (`syn_<n>`), `file`, `path`, `decode` (False).

    In: the download folder. Out: one row per `<n>.nii`, sorted by n (0, 1, 2, ..., not the
    text order 0, 1, 10, ...). Every other file in the folder is ignored, and the count is printed.
    """
    files = [p for p in Path(folder).glob("*.nii") if p.stem.isdigit()]
    files.sort(key=lambda p: int(p.stem))
    print(f"generated pears found in {folder}: {len(files)}")
    return pl.DataFrame(
        {
            "fruit_id": [f"syn_{p.stem}" for p in files],
            "file": [p.name for p in files],
            "path": [str(p) for p in files],
            "decode": [False] * len(files),
        }
    )


def stray_voxels(scaled: np.ndarray, fruit: np.ndarray, threshold: float) -> dict:
    """Bright voxels outside the fruit: how many, and the size of the largest separate piece.

    In: a min-max scaled volume, its fruit mask (largest connected part above the threshold,
    holes filled: `pearlatent.med3d_features.fruit_mask`) and that threshold. Out: a dict with
    `stray_voxels` (count above the threshold outside the fruit), `stray_pieces` (number of
    separate pieces) and `stray_largest` (voxels in the largest piece). A real scan has a clean
    background, so all three should be near 0 there; the yardstick comes from the real pears.
    """
    from scipy import ndimage

    outside = (scaled > threshold) & ~fruit
    labels, n = ndimage.label(outside)
    largest = int(np.bincount(labels.ravel())[1:].max()) if n else 0
    return {
        "stray_voxels": int(outside.sum()),
        "stray_pieces": int(n),
        "stray_largest": largest,
    }


def generated_labels(stray: pl.DataFrame) -> pl.DataFrame:
    """Label every generated pear: `fruit_id`, `stray_voxels`, `noisy` (more than `NOISY_THRESHOLD`).

    In: the `stray.parquet` table of the check run (all groups). Out: one row per generated pear.
    No pear is dropped; the counts are printed.
    """
    out = stray.filter(pl.col("group") == "generated").select(
        "fruit_id",
        "stray_voxels",
        (pl.col("stray_voxels") > NOISY_THRESHOLD).alias("noisy"),
    )
    print(f"generated pears: {out.height}, noisy: {int(out['noisy'].sum())}")
    return out


def _one_volume(backbone, scaled: np.ndarray) -> tuple[np.ndarray, dict]:
    """Med3D features and the stray measure of one min-max scaled volume."""
    from pearlatent.med3d_features import (
        OBJECT_THRESHOLD,
        fruit_mask,
        normalise_as_medicalnet,
        pooled_features,
    )

    stray = stray_voxels(scaled, fruit_mask(scaled), OBJECT_THRESHOLD)
    return pooled_features(backbone, normalise_as_medicalnet(scaled)), stray


def check_and_med3d(cfg, generated: pl.DataFrame) -> Path:
    """Stage 1: Med3D features and stray measure of generated, decoded-real and real pears."""
    import nibabel as nib
    import torch

    from pearlatent.med3d_features import (
        OBJECT_THRESHOLD,
        WEIGHTS_SHA256,
        _sha256,
        fruit_mask,
        load_backbone,
    )
    from pearlatent.pooling import scale_minmax
    from pearlatent.runs import ENCODING_RUN_DIR, new_run_dir, write_run_record

    weights = cfg.path("med3d_weights")
    if _sha256(weights) != WEIGHTS_SHA256:
        raise ValueError(f"{weights} is not the published Med3D file")
    backbone = load_backbone(weights, cfg.path("med3d_repo"))
    torch.set_grad_enabled(False)
    out_dir = new_run_dir(cfg.path("derived_dir") / "synthetic", "check_med3d")
    start = time.perf_counter()

    # (a) Generated pears: features and stray measure.
    features, rows = np.zeros((generated.height, 512), np.float32), []
    for k, fruit in enumerate(generated.iter_rows(named=True)):
        scaled = scale_minmax(np.asarray(nib.load(fruit["path"]).dataobj))
        features[k], stray = _one_volume(backbone, scaled)
        rows.append({"fruit_id": fruit["fruit_id"], "group": "generated", **stray})
        if (k + 1) % 250 == 0:
            print(
                f"  generated {k + 1}/{generated.height} "
                f"({time.perf_counter() - start:.0f} s)",
                flush=True,
            )
    np.save(out_dir / "features_generated.npy", features)

    # (b) Decoded real pears (yardstick for decoding): the `decoded` rows of the wedge run.
    wedge = cfg.path("derived_dir") / WEDGE_RUN_DIR
    plan = pl.read_parquet(wedge / "plan.parquet").filter(pl.col("step") == "decoded")
    decoded_features = np.zeros((plan.height, 512), np.float32)
    for k, row in enumerate(plan.iter_rows(named=True)):
        with np.load(wedge / "volumes" / f"{row['row']:04d}.npz") as saved:
            # Stored as float16 decoder output; min-max scaled like every other volume.
            scaled = scale_minmax(saved["volume"].astype(np.float32))
        decoded_features[k], stray = _one_volume(backbone, scaled)
        rows.append({"fruit_id": row["fruit_id"], "group": "decoded_real", **stray})
    np.save(out_dir / "features_decoded_real.npy", decoded_features)
    plan.select("row", "fruit_id", "group", "box", "browning").write_parquet(
        out_dir / "manifest_decoded_real.parquet"
    )
    print(f"  decoded real pears: {plan.height}", flush=True)

    # (c) Real open fruit: stray measure only (their Med3D features exist already).
    real = pl.read_parquet(
        cfg.path("derived_dir") / ENCODING_RUN_DIR / "manifest.parquet"
    )
    for fruit in real.iter_rows(named=True):
        path = cfg.path(f"ct_dir_{fruit['season']}") / f"{fruit['file_stem']}.nii"
        scaled = scale_minmax(np.asarray(nib.load(path).dataobj))
        stray = stray_voxels(scaled, fruit_mask(scaled), OBJECT_THRESHOLD)
        rows.append(
            {"fruit_id": fruit["fruit_id"], "group": f"real_{fruit['season']}", **stray}
        )
    print(f"  real open fruit (stray only): {real.height}", flush=True)

    pl.DataFrame(rows).write_parquet(out_dir / "stray.parquet")
    generated.drop("path").write_parquet(out_dir / "manifest_generated.parquet")
    write_run_record(
        out_dir,
        {
            "what": "Med3D features and stray-voxel check of Hugo's generated pears",
            "generated": generated.height,
            "decoded_real": plan.height,
            "decoded_real_source": WEDGE_RUN_DIR,
            "real_for_stray": real.height,
            "stray_threshold": OBJECT_THRESHOLD,
            "med3d": "as pearlatent.med3d_features (weights sha256 checked)",
            "source": "ManGO /set/home/MeBioS_Postharvest/Pear/Conference/synthetic_data",
            "disclaimer": "decoded by Hugo with checkpoint.pth, not best.pth",
        },
        root=cfg.root,
    )
    print(
        f"stage 1 written to {out_dir} ({time.perf_counter() - start:.0f} s)",
        flush=True,
    )
    return out_dir


def encode(cfg, generated: pl.DataFrame, resume: str | None) -> Path:
    """Stage 2: encode the generated pears with `best.pth` (CPU, float32); resumable."""
    from pearlatent.device import describe_device
    from pearlatent.encode_run import assemble, encode_in_chunks
    from pearlatent.encoding import load_vae
    from pearlatent.runs import new_run_dir, write_run_record

    base = cfg.path("derived_dir") / "latents" / "hugo_vae"
    out_dir = base / resume if resume else new_run_dir(base, "synthetic")
    device = describe_device(cfg.compute("device", "auto")).device
    batch_size = int(cfg.compute("encode_batch_size", 4))
    vae, info = load_vae(cfg.path("hugo_repo"), cfg.path("encoder_dir"), device)
    if not (out_dir / "run.json").exists():
        write_run_record(
            out_dir,
            {
                "what": "latents of Hugo's generated pears, our encoder",
                "checkpoint": "best.pth",
                "device": device,
                "batch_size": batch_size,
                "generated": generated.height,
                "vae": info,
                "disclaimer": "volumes decoded by Hugo with checkpoint.pth, encoded here with best.pth",
            },
            root=cfg.root,
        )
    finished = encode_in_chunks(vae, generated, out_dir, device, batch_size)
    if finished:
        assemble(generated, out_dir)
    return out_dir


# Counterfactual pears shown beside the generated ones (Ruben, 18 December 2026): the whole
# pear (360 degrees) edited along the pattern and along the weights w.
WEDGE_STEPS = ("wedge_360", "normal_360")


def wedge_med3d(cfg, steps: tuple[str, ...] = WEDGE_STEPS) -> Path:
    """Med3D features of the decoded counterfactual pears of `steps` (wedge run of 16 December).

    In: the config and the step names. Out: a run folder with `features.npy` (n, 512) and
    `manifest.parquet` (the plan rows, same order). Same input handling as every other Med3D
    feature: min-max scaling, z-score inside the fruit, 0 outside.
    """
    import torch

    from pearlatent.med3d_features import WEIGHTS_SHA256, _sha256, load_backbone
    from pearlatent.pooling import scale_minmax
    from pearlatent.runs import new_run_dir, write_run_record

    weights = cfg.path("med3d_weights")
    if _sha256(weights) != WEIGHTS_SHA256:
        raise ValueError(f"{weights} is not the published Med3D file")
    backbone = load_backbone(weights, cfg.path("med3d_repo"))
    torch.set_grad_enabled(False)
    wedge = cfg.path("derived_dir") / WEDGE_RUN_DIR
    plan = pl.read_parquet(wedge / "plan.parquet").filter(pl.col("step").is_in(steps))
    print(f"wedge volumes of steps {steps}: {plan.height}", flush=True)
    features = np.zeros((plan.height, 512), np.float32)
    for k, row in enumerate(plan.iter_rows(named=True)):
        with np.load(wedge / "volumes" / f"{row['row']:04d}.npz") as saved:
            scaled = scale_minmax(saved["volume"].astype(np.float32))
        features[k], _stray = _one_volume(backbone, scaled)
    out_dir = new_run_dir(cfg.path("derived_dir") / "synthetic", "wedge_med3d")
    np.save(out_dir / "features.npy", features)
    plan.write_parquet(out_dir / "manifest.parquet")
    write_run_record(
        out_dir,
        {
            "what": "Med3D features of decoded counterfactual pears",
            "source": WEDGE_RUN_DIR,
            "steps": list(steps),
            "volumes": plan.height,
        },
        root=cfg.root,
    )
    print(f"written to {out_dir}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    from pearlatent.config import load_config

    parser = argparse.ArgumentParser(
        description="Hugo's generated pears: check, Med3D, encode"
    )
    parser.add_argument(
        "--resume-encode", help="run folder name of an unfinished encoding"
    )
    parser.add_argument(
        "--skip-med3d", action="store_true", help="only the encoding stage"
    )
    parser.add_argument(
        "--wedge-med3d",
        action="store_true",
        help="only Med3D features of the 360-degree counterfactual pears",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.wedge_med3d:
        wedge_med3d(cfg)
        return
    generated = generated_volumes(cfg.path("synthetic_dir"))
    if generated.height != N_GENERATED:
        raise ValueError(
            f"expected {N_GENERATED} generated pears, found {generated.height}"
        )
    if not args.skip_med3d:
        check_and_med3d(cfg, generated)
    encode(cfg, generated, args.resume_encode)


if __name__ == "__main__":
    main()
