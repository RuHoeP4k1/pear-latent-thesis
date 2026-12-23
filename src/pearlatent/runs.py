"""Run records: every product in derived/ or results/ is traceable to code and parameters."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

# The runs in use, as folders under `derived_dir` (28 October 2026). After a rerun (for example
# new latents after reprocessing without the stalk), change them here; every notebook and
# module reads them from here.
ENCODING_RUN = "20261013T171306Z_hugo_vae"
ENCODING_RUN_DIR = f"latents/hugo_vae/{ENCODING_RUN}"
RANDOM_INIT_RUN_DIR = "latents/random_init/20261020T120336Z_random_init"
RAW_CT_32_RUN_DIR = "raw_ct_32/20261005T142026Z_raw_ct_32"
DESCRIPTORS_RUN_DIR = "descriptors/20261023T155219Z_descriptors"
# Stretch factor and real size from Hugo's 2526 originals (27 November 2026, `pearlatent.real_size`).
REAL_SIZE_RUN_DIR = "real_size/20261127T125309Z_real_size"
# Which rows follow the stretch or real size; AUC within size thirds (`pearlatent.stretch_check`,
# in results/; methods sections 21 and 22). Rerun on the 305 fruit on 23 December 2026; the run on
# the 315 fruit is 20261127T144545Z_stretch_check.
STRETCH_CHECK_RUN_DIR = "20261223T103248Z_stretch_check"
TISSUE_FEATURES_RUN_DIR = "tissue_features/20261102T151947Z_tissue_features"
MED3D_RUN_DIR = "med3d/20261102T185107Z_med3d_resnet18"
# logvar of the encoder for the open 2526 fruit and Hugo's 66 validation fruit (9 November
# 2026, `pearlatent.logvar_run`; code unchanged since 868af71, saved while notebook 15 was untracked).
LOGVAR_RUN_DIR = "logvar/20261109T171513Z_logvar"
# EPO models of notebook 22 (22 November 2026), in results/: cavity-free browning ≥ 2 at 4 LVs
# (the counterfactual direction `cavity_free_epo`) and binary_23 at 3 LVs (Ruben's choice).
EPO_RUN_DIRS = {
    "cavity_free": "20261122T152905Z_epo_cavity_free",
    "general": "20261122T152916Z_epo_general",
}

# Audit of the modelling choices (14 December 2026, `pearlatent.audit_run`, notebook 26).
AUDIT_RUN_DIR = "20261214T161248Z_audit"

# PLS-DA on binary_23 with EPO on the measured stretch factor, latent rows only, LVs 3 / 2 / 2
# chosen by Ruben (27 November 2026, `pearlatent.epo_stretch_run`; methods section 23), fitted
# again on the 305 fruit of 14 December 2026, 2526_E21 corrected to healthy (section 25).
EPO_STRETCH_RUN_DIRS = {
    "hugo_vae": "20261214T161217Z_plsda_binary23_hugo_vae_epo_stretch",
    "hugo_vae_hr": "20261214T161232Z_plsda_binary23_hugo_vae_hr_epo_stretch",
    "hugo_vae_hr_sd": "20261214T161247Z_plsda_binary23_hugo_vae_hr_sd_epo_stretch",
}

# Med3D with the same EPO, 4 LVs: a check beside the Med3D row, not a replacement (Ruben, 23 December
# 2026; `docs/sealed_test_protocol.md`, section 7).
MED3D_EPO_RUN_DIR = "20261223T105101Z_plsda_binary23_med3d_epo_stretch"

# The PLS-DA runs on binary_23 in use, without EPO (folders under `results_dir`), on the 305 open
# fruit after the second cut check, LVs confirmed by Ruben, Med3D 7 to 4 (14 December 2026,
# `pearlatent.final_rows_run`; `docs/methods_plsda.md`, section 25). The runs on the 315 fruit of
# October are in the git history of this file.
PLSDA_BINARY23_RUN_DIRS = {
    "hugo_vae": "20261214T161141Z_plsda_binary23_hugo_vae",
    "ct_32": "20261214T161142Z_plsda_binary23_ct_32",
    "tissue_features": "20261214T161143Z_plsda_binary23_tissue_features",
    "med3d": "20261214T161144Z_plsda_binary23_med3d",
    "hugo_vae_hr": "20261214T161144Z_plsda_binary23_hugo_vae_hr",
    "ct_32_hr": "20261214T161145Z_plsda_binary23_ct_32_hr",
    "hugo_vae_hr_sd": "20261214T161146Z_plsda_binary23_hugo_vae_hr_sd",
    "ct_32_hr_sd": "20261214T161147Z_plsda_binary23_ct_32_hr_sd",
}

# ResNet-18 trained from scratch, 305 open fruit, one partition (repeat 1 of the outer folds), 14
# December 2026 (`pearlatent.resnet_baseline`; `docs/methods_resnet.md`, section 11e).
RESNET_RUN_DIRS = {
    "second recipe, seed 369": "20261214T164832Z_resnet18_binary23_bn_aug",
    "second recipe, seed 370": "20261214T182543Z_resnet18_binary23_bn_aug_seed370",
    "second recipe, seed 371": "20261214T192048Z_resnet18_binary23_bn_aug_seed371",
    "recomputed averages only": "20261214T205555Z_resnet18_binary23_bn",
    "Hugo's defaults": "20261214T212957Z_resnet18_binary23",
    "trained on the grades": "20261214T173224Z_resnet18_grades_bn_aug_thresholds",
}


def git_state(root: Path | None = None) -> dict:
    """Commit hash and whether the working tree has uncommitted changes."""

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": _git("rev-parse", "HEAD") or None,
        "dirty": bool(_git("status", "--porcelain")),
    }


def new_run_dir(base: Path, name: str) -> Path:
    """Create `base/<UTC timestamp>_<name>/` and return it."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(base) / f"{stamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_run_record(run_dir: Path, params: dict, root: Path | None = None) -> Path:
    """Write run.json with parameters, git state, host and library versions."""
    import numpy as np
    import polars as pl

    try:
        import torch

        torch_info = {"torch": torch.__version__, "cuda": torch.version.cuda}
    except ImportError:
        torch_info = {}

    # The model results depend on these too; read from the installed packages, not imported.
    model_libraries = {
        name: metadata.version(name)
        for name in ("scikit-learn", "scipy", "statsmodels")
    }
    record = {
        "created_utc": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "python": platform.python_version(),
        "git": git_state(root),
        "versions": {
            "numpy": np.__version__,
            "polars": pl.__version__,
            **model_libraries,
            **torch_info,
        },
        "params": params,
    }
    out = Path(run_dir) / "run.json"
    out.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return out


def latest_run_dir(base: Path, name: str) -> Path | None:
    """The newest `base/<timestamp>_<name>/` that contains a run.json, or None."""
    candidates = sorted(
        p
        for p in Path(base).glob(f"*_{name}")
        if p.is_dir() and (p / "run.json").exists()
    )
    return candidates[-1] if candidates else None
