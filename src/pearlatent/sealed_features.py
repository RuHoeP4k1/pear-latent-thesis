"""Features of the sealed fruit for the five PLS-DA rows of the sealed test (protocol section 4, step 4).

Written 18 December 2026, after Ruben's cut check of the sealed fruit (`docs/outlier_rule.md`,
section 12). Only features: no label is read and no model is applied here.

All 153 sealed fruit (87 of 2526 boxes F, J, M; 66 of Hugo's 2425 test fruit), the excluded ones
included, because the protocol also reports the test without the cut check (section 5). The same
code paths as for the open fruit:

- `hugo_vae_hr_sd`: the sealed latents of encoding run `20261013T171306Z_hugo_vae` (the same run as
  the open fruit, sealed part) with their 32³ body cells (`masks.npy`), binned by
  `pearlatent.height_radius.height_radius_features`;
- `ct_32_hr_sd`: the CT at 32³ (run `20261005T142026Z`, which holds every volume) on the same body
  cells;
- `ct_128_hr_sd`: the 128³ CT voxels in the same bins (`voxel_height_radius_features`);
- `tissue_features`: the 10 features of `pearlatent.tissue_features`;
- `med3d`: `pearlatent.med3d_features` (published weights, checked by SHA-256), about 0.5 s per fruit.

Written to `derived/sealed/features/<run_id>_sealed_features/`: `manifest.parquet` (fruit order),
one `.npy` per row (fruit, features), `tissue_features.parquet`, `run.json`.

    uv run python -m pearlatent.sealed_features
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import polars as pl

SEALED_ENCODING = "sealed/latents/hugo_vae/20261013T171306Z_hugo_vae"


def main() -> None:
    """Compute and save the features of every sealed fruit."""
    import torch

    from pearlatent.config import load_config
    from pearlatent.feature_sets import load_features
    from pearlatent.height_radius import (
        height_radius_features,
        voxel_height_radius_features,
    )
    from pearlatent.med3d_features import (
        WEIGHTS_SHA256,
        _sha256,
        load_backbone,
        normalise_as_medicalnet,
        pooled_features,
    )
    from pearlatent.pooling import scale_minmax
    from pearlatent.runs import new_run_dir, write_run_record
    from pearlatent.sealed import read_sealed_fruit
    from pearlatent.tissue_features import tissue_features

    cfg = load_config()
    derived = cfg.path("derived_dir")
    encoding = derived / SEALED_ENCODING
    manifest = pl.read_parquet(encoding / "manifest.parquet").sort("row")
    sealed = read_sealed_fruit(derived / "sealed_fruit.csv")
    if sorted(manifest["fruit_id"]) != sorted(sealed["fruit_id"]):
        raise ValueError(
            "the sealed encoding run does not hold exactly the sealed fruit"
        )
    fruit_ids = manifest["fruit_id"].to_list()
    print(
        f"sealed fruit: {len(fruit_ids)} ({manifest['season'].value_counts().sort('season').rows()})"
    )

    # Latent and CT 32³ grids, and the 32³ body cells of the encoder, in manifest order.
    latents = np.load(encoding / "latents.npy").reshape(len(fruit_ids), 32, 32, 32)
    body = np.load(encoding / "masks.npy").astype(bool)
    ct_32 = load_features(cfg, "ct_32", fruit_ids, include_sealed=True).reshape(
        len(fruit_ids), 32, 32, 32
    )
    rows: dict[str, np.ndarray] = {}
    rows["hugo_vae_hr_sd"], filled = height_radius_features(latents, body, with_sd=True)
    print(
        f"hugo_vae_hr_sd: empty bins filled per fruit median {np.median(filled):.0f}, max {filled.max()}"
    )
    rows["ct_32_hr_sd"], filled = height_radius_features(ct_32, body, with_sd=True)
    print(
        f"ct_32_hr_sd: empty bins filled per fruit median {np.median(filled):.0f}, max {filled.max()}"
    )

    # From the 128³ volumes: CT 128³ bins, tissue features and Med3D, one fruit at a time.
    weights = cfg.path("med3d_weights")
    if _sha256(weights) != WEIGHTS_SHA256:
        raise ValueError(f"{weights} is not the published Med3D file")
    backbone = load_backbone(weights, cfg.path("med3d_repo"))
    torch.set_grad_enabled(False)
    ct_128 = np.empty((len(fruit_ids), 320), dtype=np.float32)
    med3d = np.empty((len(fruit_ids), 512), dtype=np.float32)
    tissue = []
    for k, item in enumerate(manifest.iter_rows(named=True)):
        path = cfg.path(f"ct_dir_{item['season']}") / f"{item['file_stem']}.nii"
        scaled = scale_minmax(np.asarray(nib.load(path).dataobj))
        ct_128[k] = voxel_height_radius_features(scaled, body[k])
        tissue.append({"fruit_id": item["fruit_id"], **tissue_features(scaled)})
        med3d[k] = pooled_features(backbone, normalise_as_medicalnet(scaled))
        if (k + 1) % 25 == 0:
            print(f"  {k + 1} of {len(fruit_ids)}", flush=True)
    rows["ct_128_hr_sd"] = ct_128
    rows["med3d"] = med3d

    out_dir = new_run_dir(derived / "sealed" / "features", "sealed_features")
    manifest.select("fruit_id", "season", "box", "storage", "file_stem").write_parquet(
        out_dir / "manifest.parquet"
    )
    for name, array in rows.items():
        np.save(out_dir / f"{name}.npy", np.asarray(array, dtype=np.float32))
    pl.DataFrame(tissue).write_parquet(out_dir / "tissue_features.parquet")
    write_run_record(
        out_dir,
        {
            "what": "features of the sealed fruit, protocol section 4 step 4; no labels read",
            "fruit": len(fruit_ids),
            "sealed_encoding": SEALED_ENCODING,
            "rows": [*rows, "tissue_features"],
            "med3d_weights_sha256": WEIGHTS_SHA256,
        },
        root=cfg.root,
    )
    print(f"-> {out_dir.name}")


if __name__ == "__main__":
    main()
