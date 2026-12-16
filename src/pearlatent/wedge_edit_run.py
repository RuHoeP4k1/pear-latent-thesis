"""Counterfactual pears with one changed side: prepare, decode, score (14 December 2026).

Method: `docs/methods_counterfactuals.md`. Edits: `pearlatent.wedge_edit`. Three steps, because
only the middle one needs the GPU:

1. `prepare` (Mac, a minute): choose the pears, fit the ring model per outer fold, make the ten
   edited latents of every pear. Reads the fruit list (`derived/volume_decisions.csv`) each time.
2. `decode` (workstation GPU): turn every edited latent into a CT volume with Hugo's decoder and
   encode that volume again. Needs only the run folder of step 1, Hugo's code and the VAE weights.
   Skips volumes that exist, so a stopped run continues with the same command.
3. `score` (Mac): the models judge every volume. Compare every edit with `decoded`, the same pear
   decoded without an edit, so what decoding itself does drops out.

    uv run python -m pearlatent.wedge_edit_run prepare
    uv run python -m pearlatent.wedge_edit_run decode --run derived/wedge_edits/<run> --limit 1
    uv run python -m pearlatent.wedge_edit_run score --run derived/wedge_edits/<run> \\
        --resnet-run results/<run of the second recipe>

A pear is always edited and scored by models that were fitted without its box: the fold of
repeat 1 of `outer_folds.csv` in which that box is held out, the partition the ResNet also has.

Files in `derived/wedge_edits/<run>/`: `plan.parquet` (one row per volume), `latents.npy` (the
latents to decode, same row order), `models.npz`, `run.json`; then `volumes/<row>.npz` and
`decode.json`; then `scores.parquet` (one row per volume and judge) and `ct_change.parquet`.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from dataclasses import fields
from pathlib import Path

import numpy as np
import polars as pl

from pearlatent.wedge_edit import (
    RingModel,
    along_weights_to_score,
    fit_ring_model,
    move_to_score,
    only_in_wedge,
    ring_features,
    shift_to_score,
    wedge,
    worst_and_best_quarter,
    wrong_rings,
)

SEED = 369  # the seed of this project
FOLD_REPEAT = 1
MED3D_N_LV = (
    4  # final Med3D row, channels scaled (Ruben, 14 December 2026, 305 fruit; was 7)
)
# Wedge widths in degrees. 270 added after the pilot (Ruben, 16 December 2026): the independent
# judges crossed mostly only at 360 degrees, so the step between 180 and 360 is where it is decided.
WIDTHS = (90, 180, 270, 360)
# The steps that are decoded, in display order, with the width of the changed wedge in degrees.
# "wedge" = ring means shifted and rings stretched; "shift" = ring means shifted only. Both on every
# pear, because the pilot did not separate them (Ruben, 16 December 2026). The control is 360 degrees
# with the wrong rings (healthy) or the best quarter healed (bad).
HEALTHY_STEPS = {
    "decoded": 0,
    **{f"wedge_{w}": w for w in WIDTHS},
    **{f"shift_{w}": w for w in WIDTHS},
    # Along the weights w, the normal of the boundary, as Atad et al. (2024); section 13 of the methods.
    **{f"normal_{w}": w for w in WIDTHS},
    "control": 360,
}
BAD_STEPS = HEALTHY_STEPS | {"control": 90}
# The pilot of 14 December 2026 (run 20261214T162307Z_wedge_edits) was prepared with the code of
# commit dfb5812: five steps per pear, plus shift_90, shift_360 and strong_90 for the healthy pears.
# strong_90 is dropped: on the images it looks like a cavity, not like browning (Ruben, 16 December 2026).
PILOT_PEARS = ("2526_C23", "2526_N17", "2526_K07", "2526_A03")
JUDGES = ("ring_latent", "med3d", "resnet")


# ---------------------------------------------------------------------------
# 1. Prepare
# ---------------------------------------------------------------------------


def choose_pears(fruit: pl.DataFrame) -> pl.DataFrame:
    """Every healthy pear and every bad pear without cavity, sorted by box and fruit.

    Healthy = defective grade 0. Bad = browning 2 or 3 and no cavity at all: the ring model shifts
    smoothly and cannot fill a hole, so a healed pear with a cavity would still be called bad.
    All of them, no draw (Ruben, 16 December 2026): the cap of 2 per box was set when the decoding
    time was unknown; it is 3 s per volume. Never chosen on a model's score.
    """
    groups = {
        "healthy": pl.col("defective") == 0,
        "bad": (pl.col("browning") >= 2) & (pl.col("cavity") == 0),
    }
    chosen = []
    for box in sorted(fruit["box"].unique()):
        for group, condition in groups.items():
            ids = fruit.filter((pl.col("box") == box) & condition)["fruit_id"].to_list()
            chosen += [{"fruit_id": i, "group": group} for i in sorted(ids)]
    out = pl.DataFrame(chosen)
    print(
        f"choose_pears: {fruit.height} fruit in, {out.height} pears out"
        f" ({dict(out['group'].value_counts().sort('group').iter_rows())})"
    )
    return out


def pear_seed(fruit_id: str) -> int:
    """A fixed seed per pear, so a pear gets the same wedge in the pilot and in the full run."""
    return SEED + zlib.crc32(fruit_id.encode())


def edits_of_one_pear(
    latent: np.ndarray,
    body: np.ndarray,
    model: RingModel,
    group: str,
    fruit_id: str,
) -> list[dict]:
    """The fourteen latents of one pear, each with its step name, wedge width and wedge centre.

    Healthy pear: browned towards the mean score of grade 3; the wedges lie at a random angle.
    Bad pear: healed towards the mean score of grade 0; the wedges are centred on the worst
    quarter, the control heals the best quarter. The shift version uses the same centre as the
    stretch version, so the two differ only in how the rings are moved, not where.
    """
    seed = pear_seed(fruit_id)
    if group == "healthy":
        target = model.score_bad
        full = move_to_score(latent, body, model, target)
        centre = float(np.random.default_rng(seed).uniform(0, 360))
        control, control_centre = (
            wrong_rings(latent, body, model, model.score_bad, seed),
            centre,
        )
        steps = HEALTHY_STEPS
    elif group == "bad":
        target = model.score_healthy
        full = move_to_score(latent, body, model, target)
        centre, control_centre = worst_and_best_quarter(latent, full, body, model)
        control = only_in_wedge(latent, full, wedge(body, control_centre, 90))
        steps = BAD_STEPS
    else:
        raise ValueError(f"group must be 'healthy' or 'bad', not {group!r}")
    # Only the ring means moved, towards the same target score as the full edit.
    shifted = shift_to_score(latent, body, model, target)
    # Along w instead of the pattern, to the same target score (Ruben, 16 December 2026).
    normal = along_weights_to_score(latent, body, model, target)
    edited = {"decoded": np.asarray(latent, dtype=float), "control": control}
    for width in WIDTHS:
        selected = wedge(body, centre, width)
        edited[f"wedge_{width}"] = only_in_wedge(latent, full, selected)
        edited[f"shift_{width}"] = only_in_wedge(latent, shifted, selected)
        edited[f"normal_{width}"] = only_in_wedge(latent, normal, selected)
    out = [
        {
            "step": step,
            "width": width,
            "centre": control_centre if step == "control" else centre,
            "latent": edited[step].astype(np.float32),
        }
        for step, width in steps.items()
    ]
    return out


def open_model_fruit(cfg) -> pl.DataFrame:
    """The open, not faulty 2526 fruit with their outer fold; stops if a sealed fruit is in it."""
    from pearlatent.epo_stretch_run import model_fruit
    from pearlatent.resnet_baseline import read_outer_folds
    from pearlatent.sealed import read_sealed_fruit

    derived = cfg.path("derived_dir")
    fruit = model_fruit(cfg)
    sealed = set(read_sealed_fruit(derived / "sealed_fruit.csv")["fruit_id"])
    if sealed & set(fruit["fruit_id"]):
        raise AssertionError("sealed fruit in the fruit table")
    folds = read_outer_folds(
        derived / "outer_folds_20" / "outer_folds.csv", FOLD_REPEAT
    )
    out = fruit.join(folds, on="box", how="left", maintain_order="left")
    if out["outer_fold"].null_count():
        raise ValueError("a box without an outer fold")
    return out


def assert_held_out(fruit: pl.DataFrame, train: np.ndarray) -> None:
    """No box on both sides of a fit (rulebook, rule 3)."""
    from pearlatent.splits import assert_no_group_leakage

    side = fruit.select("box").with_columns(train=pl.Series(train))
    assert_no_group_leakage(side, "box", "train")


def fold_ring_models(cfg, fruit: pl.DataFrame) -> tuple[dict[int, RingModel], float]:
    """One ring model per outer fold, and the Youden cut-off of their out-of-fold scores."""
    from pearlatent.feature_sets import load_features
    from pearlatent.plsda import youden_cutoff

    x = load_features(cfg, "hugo_vae_hr_sd", fruit["fruit_id"].to_list()).astype(float)
    y, grade = fruit["binary_23"].to_numpy(), fruit["defective"].to_numpy()
    stretch = fruit["stretch_factor"].to_numpy()
    volume = fruit["body_volume_cm3"].to_numpy()
    fold = fruit["outer_fold"].to_numpy()
    models, oof = {}, np.empty(len(y))
    for f in np.unique(fold):
        train = fold != f
        assert_held_out(fruit, train)
        models[int(f)] = fit_ring_model(
            x[train], y[train], grade[train], stretch[train], volume[train]
        )
        oof[~train] = models[int(f)].score(x[~train])
    return models, youden_cutoff(oof, y)


FINAL = 0  # key of the final ring model (all open boxes) beside the fold models 1 to 4


def final_ring_model(cfg, fruit: pl.DataFrame) -> RingModel:
    """The final ring model: 2 LVs, one fit on all open boxes (design A), which makes every edit.

    Editing needs no held-out box; judging does, so the fold models of `fold_ring_models` stay the
    judges (Ruben, 16 December 2026; `docs/methods_counterfactuals.md` section 3).
    """
    from pearlatent.feature_sets import load_features

    x = load_features(cfg, "hugo_vae_hr_sd", fruit["fruit_id"].to_list()).astype(float)
    print(
        f"final ring model: fitted on {fruit.height} fruit, {fruit['box'].n_unique()} boxes"
    )
    return fit_ring_model(
        x,
        fruit["binary_23"].to_numpy(),
        fruit["defective"].to_numpy(),
        fruit["stretch_factor"].to_numpy(),
        fruit["body_volume_cm3"].to_numpy(),
    )


def save_models(path: Path, models: dict[int, RingModel]) -> None:
    np.savez(
        path,
        **{
            f"{f.name}_{k}": getattr(m, f.name)
            for k, m in models.items()
            for f in fields(m)
        },
    )


def load_models(path: Path) -> dict[int, RingModel]:
    with np.load(path) as saved:
        folds = sorted(
            int(k.rsplit("_", 1)[1]) for k in saved if k.startswith("weights_")
        )
        out = {}
        for k in folds:
            values = {f.name: saved[f"{f.name}_{k}"] for f in fields(RingModel)}
            out[k] = RingModel(
                **{n: float(v) if v.ndim == 0 else v for n, v in values.items()}
            )
    return out


def prepare(cfg, fruit_ids: list[str]) -> Path:
    from pearlatent.runs import ENCODING_RUN_DIR, new_run_dir, write_run_record

    fruit = open_model_fruit(cfg)
    models, cutoff = fold_ring_models(cfg, fruit)
    models[FINAL] = final_ring_model(cfg, fruit)
    if fruit_ids:
        chosen = fruit.filter(pl.col("fruit_id").is_in(fruit_ids)).select(
            "fruit_id",
            group=pl.when(pl.col("defective") == 0)
            .then(pl.lit("healthy"))
            .when((pl.col("browning") >= 2) & (pl.col("cavity") == 0))
            .then(pl.lit("bad")),
        )
        missing = set(fruit_ids) - set(chosen["fruit_id"])
        if missing or chosen["group"].null_count():
            raise ValueError(
                f"not open and usable: {sorted(missing)}; neither healthy nor bad without"
                f" cavity: {chosen.filter(pl.col('group').is_null())['fruit_id'].to_list()}"
            )
    else:
        chosen = choose_pears(fruit)
    print(f"pears chosen: {dict(chosen['group'].value_counts().iter_rows())}")

    run = cfg.path("derived_dir") / ENCODING_RUN_DIR
    mu = np.load(run / "latents.npy", mmap_mode="r")
    masks = np.load(run / "masks.npy", mmap_mode="r")
    info = fruit.select("fruit_id", "box", "browning", "outer_fold", "position")
    rows, latents = [], []
    for pear in chosen.join(info, on="fruit_id", maintain_order="left").iter_rows(
        named=True
    ):
        latent = np.array(mu[pear["position"]], dtype=float).reshape(32, 32, 32)
        body = np.array(masks[pear["position"]], dtype=bool)
        # Every pear is edited by the final model; the fold models judge (score step).
        model = models[FINAL]
        for edit in edits_of_one_pear(
            latent, body, model, pear["group"], pear["fruit_id"]
        ):
            edited = edit.pop("latent")
            latents.append(edited)
            change = (edited - latent)[body]
            rows.append(
                {
                    "row": len(rows),
                    **pear,
                    **edit,
                    # Score before decoding, and the size of the edit in SDs of the pear's cells.
                    "score_latent": model.score_latent(edited, body),
                    "change_in_sd": float(
                        np.sqrt((change**2).mean()) / latent[body].std()
                    ),
                }
            )
    plan = pl.DataFrame(rows)
    out = new_run_dir(cfg.path("derived_dir") / "wedge_edits", "wedge_edits")
    plan.write_parquet(out / "plan.parquet")
    np.save(out / "latents.npy", np.stack(latents))
    save_models(out / "models.npz", models)
    write_run_record(
        out,
        {
            "what": "latents of counterfactual pears with one changed side",
            "n_model_fruit": fruit.height,
            "model_fruit": dict(fruit.select("fruit_id", "defective").iter_rows()),
            "n_pears": chosen.height,
            "n_volumes": plan.height,
            "fruit_asked": fruit_ids or None,
            "cutoff_ring_latent": cutoff,
            "edit_model": "final ring model, all open boxes, 2 LVs (models.npz key 0)",
            "judge_models": "fold models 1 to 4, repeat 1 of outer_folds.csv",
            "fold_repeat": FOLD_REPEAT,
            "seed": SEED,
            "encoding_run": ENCODING_RUN_DIR,
        },
        root=cfg.root,
    )
    summary = plan.group_by("group", "step", maintain_order=True).agg(
        pl.len().alias("n"),
        pl.col("score_latent").mean().round(3),
        pl.col("change_in_sd").median().round(3),
    )
    print(f"ring model cut-off {cutoff:.3f}; latent scores before decoding:\n{summary}")
    print(f"{plan.height} volumes to decode; wrote {out}")
    return out


# ---------------------------------------------------------------------------
# 2. Decode
# ---------------------------------------------------------------------------


def volume_file(run: Path, row: int) -> Path:
    return run / "volumes" / f"{row:04d}.npz"


def decode_rows(run: Path, vae, device: str, limit: int = 0, amp: bool = False) -> int:
    """Decode and re-encode the rows that have no volume yet; returns how many were made.

    Volumes are saved as float16 (4 MB each), after re-encoding the float32 volume. Each file is
    written under another name first, so a stop never leaves half a file that looks finished.
    """
    import torch

    from pearlatent.counterfactual_run import reencode

    latents = np.load(run / "latents.npy", mmap_mode="r")
    (run / "volumes").mkdir(exist_ok=True)
    todo = [k for k in range(len(latents)) if not volume_file(run, k).exists()]
    print(f"{len(latents)} volumes, {len(latents) - len(todo)} already decoded")
    todo = todo[:limit] if limit else todo
    use_amp = amp and device == "cuda"
    for n, k in enumerate(todo, start=1):
        start = time.perf_counter()
        z = torch.from_numpy(np.array(latents[k], dtype=np.float32))[None, None]
        with torch.inference_mode(), torch.autocast("cuda", enabled=use_amp):
            volume = vae.decode(z.to(device)).float().cpu().numpy()[0, 0]
            if device == "cuda":
                torch.cuda.empty_cache()  # the encoder needs the memory of the decoder
            mu_back = reencode(vae, volume, device)
        if not (np.isfinite(volume).all() and np.isfinite(mu_back).all()):
            raise ValueError(f"volume {k} holds values that are not finite")
        final = volume_file(run, k)
        part = final.with_suffix(".part.npz")
        np.savez_compressed(part, volume=volume.astype(np.float16), mu_back=mu_back)
        part.replace(final)
        seconds = time.perf_counter() - start
        memory = ""
        if device == "cuda":
            memory = f", highest GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
        left = (len(todo) - n) * seconds / 60
        print(
            f"  {n} of {len(todo)} (row {k}): {seconds:.0f} s{memory}, about {left:.0f} min left",
            flush=True,
        )
    return len(todo)


def decode(cfg, run: Path, limit: int, amp: bool) -> None:
    from pearlatent.device import describe_device, get_device, limit_gpu_memory
    from pearlatent.encoding import load_vae
    from pearlatent.runs import git_state

    device = get_device(cfg.compute("device", "auto"))
    print(describe_device(device))
    limit_gpu_memory(device)
    vae, info = load_vae(cfg.path("hugo_repo"), cfg.path("encoder_dir"), device)
    # One line per start: a run may be continued later or on another machine.
    record = {
        "device": str(describe_device(device)),
        "amp": amp,
        "limit": limit,
        "git": git_state(cfg.root),
        **info,
    }
    log = run / "decode.json"
    starts = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    if any(s["amp"] != amp for s in starts):
        raise ValueError("this run was started with another --amp setting; do not mix")
    log.write_text(
        json.dumps([*starts, record], indent=2, default=str), encoding="utf-8"
    )
    decode_rows(run, vae, device, limit, amp)


# ---------------------------------------------------------------------------
# 3. Score
# ---------------------------------------------------------------------------


def ct_change(
    plain: np.ndarray, edited: np.ndarray, body: np.ndarray, centre: float, width: float
) -> dict:
    """Mean CT change of the body voxels inside the wedge and in the quarter opposite to it.

    Both volumes come from the decoder, unscaled. The opposite quarter lies outside every wedge
    up to 180 degrees (None for 360). A change there means that the edit spread in decoding.
    """
    difference = np.asarray(edited, dtype=float) - np.asarray(plain, dtype=float)
    factor = plain.shape[0] // body.shape[0]

    def mean_over(cells: np.ndarray, values: np.ndarray) -> float:
        voxels = cells.repeat(factor, 0).repeat(factor, 1).repeat(factor, 2)
        return float(values[voxels].mean())

    inside = wedge(body, centre, width)
    out = {
        "signed_inside": mean_over(inside, difference),
        "absolute_inside": mean_over(inside, np.abs(difference)),
        "absolute_opposite": None,
        # Every volume is min-max scaled before it is judged. When the edit lowers the brightest
        # voxel, that scaling undoes part of a change that is the same everywhere.
        "max_decoded": float(np.max(plain)),
        "max_edited": float(np.max(edited)),
    }
    if width <= 180:
        opposite = wedge(body, (centre + 180) % 360, 90)
        out["absolute_opposite"] = mean_over(opposite, np.abs(difference))
    return out


def med3d_judge(cfg, fruit: pl.DataFrame):
    """(score function of a scaled volume and fold, out-of-fold scores of the real CT, cut-off)."""
    from sklearn.cross_decomposition import PLSRegression

    from pearlatent.feature_sets import load_features
    from pearlatent.med3d_features import (
        load_backbone,
        normalise_as_medicalnet,
        pooled_features,
    )
    from pearlatent.plsda import youden_cutoff

    x = load_features(cfg, "med3d", fruit["fruit_id"].to_list()).astype(float)
    y, fold = fruit["binary_23"].to_numpy(), fruit["outer_fold"].to_numpy()
    models, oof = {}, np.empty(len(y))
    for f in np.unique(fold):
        train = fold != f
        assert_held_out(fruit, train)
        models[int(f)] = PLSRegression(n_components=MED3D_N_LV, scale=True).fit(
            x[train], y[train].astype(float)
        )
        oof[~train] = models[int(f)].predict(x[~train]).ravel()
    backbone = load_backbone(cfg.path("med3d_weights"), cfg.path("med3d_repo"))

    def score(scaled: np.ndarray, fold: int) -> float:
        features = pooled_features(backbone, normalise_as_medicalnet(scaled))
        return float(models[fold].predict(features[None].astype(float)).ravel()[0])

    return score, dict(zip(fruit["fruit_id"], oof, strict=True)), youden_cutoff(oof, y)


def resnet_judge(cfg, fruit: pl.DataFrame, resnet_run: Path, pears: set[str]):
    """The same three things for the four fold networks of a finished ResNet-18 run.

    `pears`: the edited pears, which that run must hold.
    """
    import torch

    from pearlatent.plsda import youden_cutoff
    from pearlatent.resnet_baseline import (
        HUGO_DEFAULTS,
        build_model,
        import_hugo_resnet,
        output_probabilities,
    )

    record = json.loads((resnet_run / "run.json").read_text(encoding="utf-8"))["params"]
    settings = {k: record.get(k, v) for k, v in HUGO_DEFAULTS.items()}
    # The network must have held out the same boxes as our fold of the same number.
    roles = pl.read_csv(resnet_run / "fold_plan.csv").filter(pl.col("role") == "test")
    theirs = set(roles.select("box", "outer_fold").iter_rows())
    ours = set(fruit.select("box", "outer_fold").unique().iter_rows())
    if theirs != ours:
        raise ValueError("the ResNet run has other test boxes per fold than this run")
    ResNet3D = import_hugo_resnet(cfg.path("hugo_repo"))
    networks = {}
    for f in sorted(fruit["outer_fold"].unique()):
        network = build_model(ResNet3D, settings, "binary")
        weights = resnet_run / f"best_fold{f}.pth"
        network.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        networks[int(f)] = network.eval()
    real = pl.read_parquet(resnet_run / "oof_predictions.parquet")
    known = set(real["fruit_id"])
    if pears - known:
        raise ValueError(f"the ResNet run does not hold {sorted(pears - known)}")
    if known != set(fruit["fruit_id"]):
        print(
            f"WARNING: the ResNet was trained on {len(known)} fruit, the other models on"
            f" {fruit.height}: not the same fruit list"
        )

    def score(scaled: np.ndarray, fold: int) -> float:
        x = torch.from_numpy(np.ascontiguousarray(scaled, dtype=np.float32))[None, None]
        with torch.inference_mode():
            return float(output_probabilities(networks[fold](x), "binary")[0])

    cutoff = youden_cutoff(real["probability"].to_numpy(), real["binary_23"].to_numpy())
    return score, dict(zip(real["fruit_id"], real["probability"], strict=True)), cutoff


def score(cfg, run: Path, resnet_run: Path | None) -> pl.DataFrame:
    """Judge every decoded volume; also the real CT of every pear, as step "real_ct"."""
    from pearlatent.feature_sets import load_features
    from pearlatent.pooling import scale_minmax
    from pearlatent.runs import ENCODING_RUN_DIR

    plan = pl.read_parquet(run / "plan.parquet")
    if not any(volume_file(run, k).exists() for k in plan["row"]):
        raise ValueError(f"no decoded volumes in {run}: run the decode step first")
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))["params"]
    if record["encoding_run"] != ENCODING_RUN_DIR:
        raise ValueError("this run was prepared with another encoding run")
    fruit = open_model_fruit(cfg)
    # Pears added, removed, or with another grade than when the models were fitted.
    now = set(fruit.select("fruit_id", "defective").iter_rows())
    changed = {pear for pear, _ in set(record["model_fruit"].items()) ^ now}
    if changed:
        raise ValueError(
            f"the fruit list or a grade changed since this run was prepared ({sorted(changed)}):"
            " prepare and decode again"
        )
    models = load_models(run / "models.npz")
    masks = np.load(
        cfg.path("derived_dir") / ENCODING_RUN_DIR / "masks.npy", mmap_mode="r"
    )
    judges = {"med3d": med3d_judge(cfg, fruit)}
    if resnet_run is not None:
        judges["resnet"] = resnet_judge(cfg, fruit, resnet_run, set(plan["fruit_id"]))
    else:
        print("no --resnet-run: the ResNet does not judge")

    x = load_features(cfg, "hugo_vae_hr_sd", fruit["fruit_id"].to_list()).astype(float)
    real_latent = {
        i: float(models[f].score(row))
        for i, f, row in zip(fruit["fruit_id"], fruit["outer_fold"], x, strict=True)
    }
    rows, changes, skipped = [], [], 0
    plain: dict[str, np.ndarray] = {}
    for item in plan.iter_rows(named=True):
        file = volume_file(run, item["row"])
        if not file.exists():
            skipped += 1
            continue
        with np.load(file) as saved:
            volume, mu_back = saved["volume"].astype(np.float32), saved["mu_back"]
        body = np.array(masks[item["position"]], dtype=bool)
        fold, fruit_id = item["outer_fold"], item["fruit_id"]
        key = {
            k: item[k] for k in ("fruit_id", "box", "group", "browning", "outer_fold")
        }
        step = {k: item[k] for k in ("step", "width")}
        scaled = scale_minmax(volume)
        # The own model reads the decoded pear on the cells of the original pear.
        values = {"ring_latent": models[fold].score(ring_features(mu_back, body))}
        values |= {name: judge[0](scaled, fold) for name, judge in judges.items()}
        rows += [
            {**key, **step, "judge": j, "score": float(v)} for j, v in values.items()
        ]
        if item["step"] == "decoded":
            plain[fruit_id] = volume
            real = {"ring_latent": real_latent[fruit_id]}
            real |= {name: float(judge[1][fruit_id]) for name, judge in judges.items()}
            rows += [
                {**key, "step": "real_ct", "width": 0, "judge": j, "score": v}
                for j, v in real.items()
            ]
        elif fruit_id in plain:
            change = ct_change(
                plain[fruit_id], volume, body, item["centre"], item["width"]
            )
            changes.append({**key, **step, **change})
        print(f"  scored row {item['row']} of {plan.height}", flush=True)
    cutoffs = {"ring_latent": record["cutoff_ring_latent"]}
    cutoffs |= {name: judge[2] for name, judge in judges.items()}
    table = pl.DataFrame(rows).with_columns(
        cutoff=pl.col("judge").replace_strict(cutoffs, return_dtype=pl.Float64)
    )
    table.write_parquet(run / "scores.parquet")
    if changes:
        pl.DataFrame(changes, infer_schema_length=None).write_parquet(
            run / "ct_change.parquet"
        )
    (run / "score.json").write_text(
        json.dumps({"resnet_run": str(resnet_run), "cutoffs": cutoffs}, indent=2),
        encoding="utf-8",
    )
    print(f"{plan.height} volumes planned, {skipped} not decoded yet; wrote {run}")
    return table


# ---------------------------------------------------------------------------
# Summary for the notebook
# ---------------------------------------------------------------------------


def against_decoded(scores: pl.DataFrame) -> pl.DataFrame:
    """Every edit beside the same pear decoded without an edit, per judge.

    Adds `start` (score of `decoded`), `change` (score - start), `started_right` (the judge put
    the unedited pear on the right side of its cut-off) and `flipped` (now on the other side).
    """
    start = scores.filter(pl.col("step") == "decoded").select(
        "fruit_id", "judge", start="score"
    )
    healthy = pl.col("group") == "healthy"
    return (
        scores.filter(~pl.col("step").is_in(["decoded", "real_ct"]))
        .join(start, on=["fruit_id", "judge"], how="inner", validate="m:1")
        .with_columns(
            change=pl.col("score") - pl.col("start"),
            started_right=pl.when(healthy)
            .then(pl.col("start") < pl.col("cutoff"))
            .otherwise(pl.col("start") >= pl.col("cutoff")),
            flipped=pl.when(healthy)
            .then(pl.col("score") >= pl.col("cutoff"))
            .otherwise(pl.col("score") < pl.col("cutoff")),
        )
    )


def summarise(scores: pl.DataFrame) -> pl.DataFrame:
    """Mean score change and share flipped per group, judge and step, with box-bootstrap intervals.

    The share flipped counts only pears that started on the right side (`n_started_right`).
    With fewer than 3 boxes no interval is given.
    """
    from pearlatent.nuisance import box_bootstrap

    rows = []
    table = against_decoded(scores)
    for (group, judge, step), part in table.group_by(
        ["group", "judge", "step"], maintain_order=True
    ):
        right = part.filter(pl.col("started_right"))
        row = {
            "group": group,
            "judge": judge,
            "step": step,
            "width": part["width"][0],
            "n": part.height,
            "n_started_right": right.height,
            "mean_change": float(part["change"].mean()),
            "share_flipped": float(right["flipped"].mean()) if right.height else None,
        }
        for name, data, column in (
            ("change", part, "change"),
            ("flipped", right, "flipped"),
        ):
            low, high = None, None
            if data["box"].n_unique() >= 3:
                low, high = box_bootstrap(lambda t, c=column: float(t[c].mean()), data)
            row |= {f"{name}_low": low, f"{name}_high": high}
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def main(argv: list[str] | None = None) -> None:
    from pearlatent.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prepare")
    one.add_argument(
        "--fruit", nargs="*", default=[], help="only these pears (default: all usable)"
    )
    two = commands.add_parser("decode")
    two.add_argument("--run", type=Path, required=True)
    two.add_argument(
        "--limit", type=int, default=0, help="stop after this many volumes"
    )
    two.add_argument("--amp", action="store_true", help="only if float32 does not fit")
    three = commands.add_parser("score")
    three.add_argument("--run", type=Path, required=True)
    three.add_argument("--resnet-run", type=Path)
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.command == "prepare":
        prepare(cfg, args.fruit)
    elif args.command == "decode":
        decode(cfg, args.run, args.limit, args.amp)
    else:
        score(cfg, args.run, args.resnet_run)


if __name__ == "__main__":
    main()
