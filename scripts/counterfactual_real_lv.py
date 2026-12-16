"""Animation on real pears: the counterfactual in the plane of the model's 2 LVs, both ways (local only).

Run: uv run --no-sync python scripts/counterfactual_real_lv.py derived/wedge_edits/<run>

What goes in: the open 2526 fruit (305 after faulty volumes), their ring features (mean and SD,
20 heights x 8 radii), the final ring model (stretch EPO, PLS 2 LVs, all 12 open boxes, as in
`pearlatent.wedge_edit_run.final_ring_model`) and a prepared run (its `latents.npy` and `plan.parquet`).
What comes out, in derived/figures/counterfactual_real/ (ignored by git: real data stay on university and
own machines, rule 7):
  - counterfactual_real.gif, frame_1.png to frame_5.png
  - positions.csv: LV coordinates, scores and distances of the example pears before and after both edits

Why the LV plane: on 16 December 2026 both directions lay almost wholly in the plane spanned by the 2 PLS
components of the final model (w 100 %, pattern 99.5 % of their length), so a drawing in that plane shows
the real geometry. Edited pears are placed from their real edited latents (`wedge_360` = along the pattern,
`normal_360` = along w), not from a straight line.

Example pears, never chosen on a score: healthy, browned to the mean score of grade 3: the two healthy pilot
pears (2526_A03, 2526_K07) and two healthy pears from two other boxes; bad without cavity, healed to the mean
score of grade 0: the two bad pilot pears (2526_C23, 2526_N17) and two from two other boxes. Extra pears drawn
with seed 369.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from sklearn.cross_decomposition import PLSRegression

from pearlatent.config import load_config
from pearlatent.epo import fit_stretch_direction, remove_directions
from pearlatent.feature_sets import load_features
from pearlatent.runs import ENCODING_RUN_DIR
from pearlatent.wedge_edit import ring_features
from pearlatent.wedge_edit_run import FINAL, choose_pears, load_models, open_model_fruit

SEED = 369
PILOT = {"healthy": ("2526_A03", "2526_K07"), "bad": ("2526_C23", "2526_N17")}
GRADE_COLOURS = ("#2a78d6", "#8fb8e8", "#f0b27a", "#d9822b")  # grade 0 to 3, blue to orange
INK, GREY, W_COLOUR, PATTERN_COLOUR = "#3b3a37", "#c9c7c0", "#6f6e6b", "#1f9d6b"


def fit_lv_plane(x: np.ndarray, fruit: pl.DataFrame) -> dict:
    """Refit the final ring model's PLS to get its LV coordinates (same steps as `fit_ring_model`).

    Out: the EPO direction, the PLS model, the LV scores T of every fruit, and q such that
    score = mean(y) + T q. Checked against the run's saved final model in `main`.
    """
    grade = fruit["defective"].to_numpy()
    y = fruit["binary_23"].to_numpy().astype(float)
    direction = fit_stretch_direction(
        x, grade == 0, fruit["stretch_factor"].to_numpy(), fruit["body_volume_cm3"].to_numpy()
    )
    corrected = remove_directions(x, direction)
    pls = PLSRegression(n_components=2, scale=False).fit(corrected, y)
    return {
        "direction": direction,
        "pls": pls,
        "t": (corrected - pls._x_mean) @ pls.x_rotations_,
        "q": np.asarray(pls.y_loadings_).ravel(),
        "y_mean": float(y.mean()),
    }


def to_lv(features: np.ndarray, plane: dict) -> np.ndarray:
    """LV coordinates of ring features (one row or many)."""
    corrected = remove_directions(np.atleast_2d(features), plane["direction"])
    return (corrected - plane["pls"]._x_mean) @ plane["pls"].x_rotations_


def choose_examples(fruit: pl.DataFrame) -> dict[str, list[str]]:
    """Per group the two pilot pears plus two pears of the same group from two other boxes, seed 369."""
    usable = choose_pears(fruit).join(fruit.select("fruit_id", "box"), on="fruit_id")
    rng = np.random.default_rng(SEED)
    out = {}
    for group, pilot in PILOT.items():
        pool = usable.filter(pl.col("group") == group)
        used = set(pool.filter(pl.col("fruit_id").is_in(pilot))["box"])
        others = pool.filter(~pl.col("box").is_in(list(used)))
        boxes = rng.permutation(sorted(others["box"].unique()))[:2]
        extra = [
            str(rng.choice(sorted(others.filter(pl.col("box") == b)["fruit_id"].to_list())))
            for b in boxes
        ]
        out[group] = [*pilot, *extra]
    return out


def mahalanobis_to(points: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Distance of each point to the mean of `cloud`, in SDs of that cloud (2 LVs)."""
    d = points - cloud.mean(0)
    inverse = np.linalg.inv(np.cov(cloud.T))
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inverse, d))


def score_line(plane: dict, level: float, span: float = 80.0) -> np.ndarray:
    """End points of the line in the LV plane where the model score equals `level`."""
    q = plane["q"]
    foot = (level - plane["y_mean"]) * q / (q @ q)
    along = np.array([-q[1], q[0]]) / np.linalg.norm(q)
    return np.array([foot - span * along, foot + span * along])


def draw(ax, plane, grade, ex, step, t, jitter, levels) -> None:
    """Step 0 points, 1 grades, 2 boundary and both targets, 3 healthy browned, 4 bad healed too."""
    ax.clear()
    ax.set_xlim(-55, 35)
    ax.set_ylim(-30, 40)
    ax.set_aspect("equal")
    ax.set_xlabel("LV 1", color=INK)
    ax.set_ylabel("LV 2", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    points = plane["t"] + (jitter if step == 0 else 0)
    colours = GREY if step == 0 else [GRADE_COLOURS[g] for g in grade]
    ax.scatter(points[:, 0], points[:, 1], s=16, c=colours, alpha=0.3 if step >= 3 else 0.8,
               linewidths=0)
    handles = []
    if step >= 1:
        handles += [Line2D([], [], ls="", marker="o", color=c, label=f"grade {g}")
                    for g, c in enumerate(GRADE_COLOURS)]
    if step >= 2:
        for level, colour, style, width in ((levels["cutoff"], INK, "-", 2),
                                            (levels["bad"], GRADE_COLOURS[3], "--", 1.5),
                                            (levels["healthy"], GRADE_COLOURS[0], "--", 1.5)):
            line = score_line(plane, level)
            ax.plot(line[:, 0], line[:, 1], color=colour, lw=width, ls=style)
    if step >= 3:
        handles += [Line2D([], [], color=W_COLOUR, lw=2, label="along w"),
                    Line2D([], [], color=PATTERN_COLOUR, lw=2, label="along the pattern")]
        groups = ["healthy"] if step == 3 else ["healthy", "bad"]
        for row in ex.filter(pl.col("group").is_in(groups)).iter_rows(named=True):
            moving = (step == 3 and row["group"] == "healthy") or (step == 4 and row["group"] == "bad")
            progress = min(t * 1.2, 1) if moving else 1.0
            start = np.array([row["lv1_start"], row["lv2_start"]])
            own = GRADE_COLOURS[0] if row["group"] == "healthy" else GRADE_COLOURS[3]
            other = GRADE_COLOURS[3] if row["group"] == "healthy" else GRADE_COLOURS[0]
            for key, colour, fill in (("w", W_COLOUR, "white"), ("pattern", PATTERN_COLOUR, other)):
                end = np.array([row[f"lv1_{key}"], row[f"lv2_{key}"]])
                here = start + progress * (end - start)
                ax.plot([start[0], here[0]], [start[1], here[1]], color=colour, lw=1.6)
                ax.scatter(*here, s=60, color=fill, edgecolor=colour, linewidths=2, zorder=6)
            ax.scatter(*start, s=60, color=own, edgecolor=INK, linewidths=1.2, zorder=5)
    if handles:
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)


def main(run: Path) -> None:
    cfg = load_config()
    fruit = open_model_fruit(cfg)
    x = load_features(cfg, "hugo_vae_hr_sd", fruit["fruit_id"].to_list()).astype(float)
    plane = fit_lv_plane(x, fruit)
    final = load_models(run / "models.npz")[FINAL]
    # The refit must be the run's final model: same scores on every fruit.
    if not np.allclose(final.score(x), plane["t"] @ plane["q"] + plane["y_mean"], atol=1e-6):
        raise AssertionError("refitted LV plane does not reproduce the run's final model")
    grade = fruit["defective"].to_numpy()
    record = json.loads((run / "run.json").read_text())["params"]
    levels = {"cutoff": record["cutoff_ring_latent"], "bad": final.score_bad,
              "healthy": final.score_healthy}

    examples = choose_examples(fruit)
    print(f"{fruit.height} pears; examples {examples}")
    plan = pl.read_parquet(run / "plan.parquet")
    latents = np.load(run / "latents.npy", mmap_mode="r")
    masks = np.load(cfg.path("derived_dir") / ENCODING_RUN_DIR / "masks.npy", mmap_mode="r")
    rows = []
    for group, ids in examples.items():
        for fid in ids:
            part = plan.filter(pl.col("fruit_id") == fid)
            body = np.array(masks[part["position"][0]], dtype=bool)
            out = {"fruit_id": fid, "group": group}
            for name, step in (("start", "decoded"), ("pattern", "wedge_360"), ("w", "normal_360")):
                k = part.filter(pl.col("step") == step)["row"][0]
                lv = to_lv(ring_features(np.asarray(latents[k], dtype=float), body), plane)[0]
                out |= {f"lv1_{name}": float(lv[0]), f"lv2_{name}": float(lv[1]),
                        f"score_{name}": float(lv @ plane["q"] + plane["y_mean"])}
            rows.append(out)
    ex = pl.DataFrame(rows)
    # Distance to the cloud the pear is moved to: grade 3 when browned, grade 0 when healed.
    for key in ("start", "w", "pattern"):
        dist = np.empty(ex.height)
        for group, target_grade in (("healthy", 3), ("bad", 0)):
            sel = (ex["group"] == group).to_numpy()
            pts = ex.filter(pl.col("group") == group).select(f"lv1_{key}", f"lv2_{key}").to_numpy()
            dist[sel] = mahalanobis_to(pts, plane["t"][grade == target_grade])
        ex = ex.with_columns(pl.Series(f"distance_to_target_{key}", dist))
    with pl.Config(tbl_cols=12, float_precision=2):
        print(ex.select("fruit_id", "group", *[c for c in ex.columns if c.startswith(("score_", "distance"))]))

    out_dir = cfg.path("derived_dir") / "figures" / "counterfactual_real"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()  # earlier version had 7 frames
    ex.write_csv(out_dir / "positions.csv")
    fig, ax = plt.subplots(figsize=(9, 7), dpi=110, layout="constrained")
    jitter_rng = np.random.default_rng(SEED + 1)
    per_step = [20, 15, 15, 35, 45]
    frames = [(s, k / max(n - 1, 1)) for s, n in enumerate(per_step) for k in range(n)]

    def update(i):
        s, t = frames[i]
        jitter = jitter_rng.normal(0, 0.5, plane["t"].shape) if s == 0 else 0
        draw(ax, plane, grade, ex, s, t, jitter, levels)

    FuncAnimation(fig, update, frames=len(frames)).save(
        out_dir / "counterfactual_real.gif", writer=PillowWriter(fps=10)
    )
    for s in range(len(per_step)):
        draw(ax, plane, grade, ex, s, 1.0, 0, levels)
        fig.savefig(out_dir / f"frame_{s + 1}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
