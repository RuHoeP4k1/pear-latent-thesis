"""Compare our N-PLS (`pearlatent.npls`) with Bro's MATLAB code, Solo and TensorLy.

    uv run python -m pearlatent.npls_check export --th5 <folder chemometrics>
    (MATLAB)  npls_compare('<derived>/npls_check')
    uv run --with tensorly python -m pearlatent.npls_check compare --th5 <folder chemometrics>

Three data sets, each centred over the samples before it is written, so every program gets the
same numbers:
- `th5`: the 116 fluorescence calibration samples (201 × 61) of Ruben's chemometrics
  assignment, for which a finished Solo N-PLS model with 4 LVs exists (`solo/NPLS_mode1.mat`);
- `latent_grid`: the 315 open fruit, 32 × 32 × 32;
- `latent_hr`: the same fruit, height-radius means, 20 × 8.

One fit on all samples: this compares programs, not models, so there is no cross-validation.
The files hold pear data: they stay in `derived/`, outside git.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

N_LV = {"th5": 4, "latent_grid": 6, "latent_hr": 6}


def export(folder: Path, th5: Path, cfg) -> None:
    """Write one .mat file per data set: X (samples × ways), y, n_lv."""
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.feature_sets import load_features

    folder.mkdir(parents=True, exist_ok=True)
    fruit = model_fruit(cfg)
    ids, n = fruit["fruit_id"].to_list(), fruit.height
    spectra = loadmat(th5 / "data" / "TH5_data.mat")
    sets = {
        "th5": (spectra["Xcal_raw"], spectra["Ycal"][:, 0]),
        "latent_grid": (
            load_features(cfg, "hugo_vae", ids).reshape(n, 32, 32, 32),
            fruit["binary_23"].to_numpy(),
        ),
        "latent_hr": (
            load_features(cfg, "hugo_vae_hr", ids).reshape(n, 20, 8),
            fruit["binary_23"].to_numpy(),
        ),
    }
    for name, (x, y) in sets.items():
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        savemat(
            folder / f"{name}.mat",
            {"X": x - x.mean(axis=0), "y": (y - y.mean())[:, None], "n_lv": N_LV[name]},
        )
        print(f"{name}: {x.shape}, {N_LV[name]} LVs")


def solo_regression(th5: Path) -> list[np.ndarray]:
    """The regression arrays (one per number of LVs) of the saved Solo model."""
    saved = loadmat(
        th5 / "TH5" / "solo" / "NPLS_mode1.mat",
        squeeze_me=True,
        struct_as_record=False,
    )
    model = next(v for k, v in saved.items() if k.startswith("nplsmodel"))
    return [np.asarray(b, dtype=float) for b in model.content.reg]


def compare(folder: Path, th5: Path) -> None:
    """Print, per data set and number of LVs, how far each program is from ours."""
    from tensorly.regression import CP_PLSR

    from pearlatent.npls import fit_npls

    for name, n_lv in N_LV.items():
        data = loadmat(folder / f"{name}.mat")
        x, y = data["X"], data["y"][:, 0]
        flat = x.reshape(len(y), -1)
        ours = fit_npls(flat, y, x.shape[1:], n_lv)
        fitted = ours.predict_each_h(flat)
        others = {"Bro": loadmat(folder / f"{name}_bro.mat")["fitted"]}
        others["TensorLy"] = np.column_stack(
            [CP_PLSR(h).fit(x, y).predict(x)[:, 0] for h in range(1, n_lv + 1)]
        )
        if name == "th5":
            others["Solo"] = np.column_stack(
                [flat @ b.ravel() for b in solo_regression(th5)]
            )
        print(f"\n{name}: {x.shape}, y SD {y.std():.3f}")
        print("  root mean square error of the fit, 1 to H LVs")
        for program, f in {"ours": fitted, **others}.items():
            rmsec = np.sqrt(((f - y[:, None]) ** 2).mean(axis=0))
            print(f"    {program:9s}" + " ".join(f"{v:9.5f}" for v in rmsec))
        print("  largest difference with our fitted values, in SD of y")
        for program, f in others.items():
            worst = np.abs(f - fitted[:, : f.shape[1]]).max(axis=0) / y.std()
            print(f"    {program:9s}" + " ".join(f"{v:9.1e}" for v in worst))


def main() -> None:
    from pearlatent.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("export", "compare"))
    parser.add_argument("--th5", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config()
    folder = cfg.path("derived_dir") / "npls_check"
    if args.step == "export":
        export(folder, args.th5, cfg)
    else:
        compare(folder, args.th5)


if __name__ == "__main__":
    main()
