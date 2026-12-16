"""Animation for slides: how a counterfactual moves one pear across the decision boundary (mock data).

Run: uv run --no-sync python scripts/counterfactual_animation.py

What goes in: nothing; the data are made up (two groups in two features, seed 369).
What comes out, in reports/figures/counterfactual_animation/:
  - counterfactual.gif: the whole story, about 30 s
  - frame_1.png to frame_7.png: one still per step, for slides without animation
  - mock_data.json: the same points, boundary and arrows, read by the HTML slide deck

Why mock data: the point is a geometric one that real 320-feature ring data cannot show on a flat
slide. With correlated features, the shortest way across the boundary (along the weights w, at right
angles to the boundary) and the way bad pears actually differ (the pattern a, Haufe et al. 2014) are
different directions. Both reach the same score, but only the pattern lands among real bad pears.

The model here is linear discriminant analysis, written out with NumPy so every step is visible.
For two groups with the same spread its pattern points exactly along the difference of the group
means; in the real ring model (PLS, 2 components, after EPO) that holds only approximately.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

SEED = 369  # the seed of this project
N_PER_GROUP = 70  # points per group: enough for two visible clouds, few enough to see single pears
OUT = Path(__file__).resolve().parents[1] / "reports" / "figures" / "counterfactual_animation"

HEALTHY, BAD, INK, GREY = "#2a78d6", "#d9822b", "#3b3a37", "#b5b4ae"
W_COLOUR, PATTERN_COLOUR = "#8a8987", "#1f9d6b"


def make_groups(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two clouds with the same tilted, stretched spread; returns (points, group 0/1).

    The long axis lies at 20 degrees: the two features vary together, as rings that all follow pear
    size. The means differ along the first feature only. Without the tilt, w and the pattern would
    point the same way and there would be nothing to show. Tilt, spread and distance were chosen
    (16 December 2026) so the pear moved along w lands clearly outside the bad cloud (Mahalanobis
    distance about 2) while the clouds still overlap.
    """
    angle = np.deg2rad(20)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    spread = rotation @ np.diag([1.2**2, 0.3**2]) @ rotation.T
    means = {0: np.array([-1.2, 0.0]), 1: np.array([1.2, 0.0])}
    points, group = [], []
    for g, mean in means.items():
        points.append(rng.multivariate_normal(mean, spread, N_PER_GROUP))
        group += [g] * N_PER_GROUP
    return np.vstack(points), np.array(group)


def fit_model(x: np.ndarray, group: np.ndarray) -> dict:
    """Linear discriminant: weights w, a score scaled to 0 (healthy mean) and 1 (bad mean), pattern a.

    w = pooled within-group covariance inverse times the difference of the group means.
    Pattern a = covariance of every feature with the score, divided by the variance of the score,
    so one step along a raises the score by exactly 1 (as in `pearlatent.wedge_edit`).
    """
    m0, m1 = x[group == 0].mean(0), x[group == 1].mean(0)
    pooled = (np.cov(x[group == 0].T) + np.cov(x[group == 1].T)) / 2
    w = np.linalg.solve(pooled, m1 - m0)
    raw = x @ w
    # Scale so that the mean score of the healthy group is 0 and of the bad group 1.
    low, high = raw[group == 0].mean(), raw[group == 1].mean()
    w = w / (high - low)
    b = -low / (high - low)
    score = x @ w + b
    centred = x - x.mean(0)
    pattern = centred.T @ (score - score.mean()) / ((score - score.mean()) ** 2).sum()
    boundary = 0.5  # halfway between the two mean scores
    return {"w": w, "b": b, "pattern": pattern, "score": score, "boundary": boundary,
            "means": (m0, m1), "pooled": pooled}


def choose_pear(x: np.ndarray, group: np.ndarray, model: dict) -> int:
    """A healthy pear near the middle of its group, so the example is not an odd one out."""
    healthy = np.flatnonzero(group == 0)
    centre = model["means"][0]
    return int(healthy[np.argmin(np.linalg.norm(x[healthy] - centre, axis=1))])


def routes(x0: np.ndarray, model: dict, target: float) -> dict:
    """Where the pear lands when moved to the target score along w and along the pattern."""
    start = x0 @ model["w"] + model["b"]
    along_w = x0 + (target - start) * model["w"] / (model["w"] @ model["w"])
    along_pattern = x0 + (target - start) * model["pattern"]
    return {"start": x0, "along_w": along_w, "along_pattern": along_pattern}


def distance_to_bad(point: np.ndarray, model: dict) -> float:
    """Mahalanobis distance to the bad-group mean: about 1 = a typical bad pear, 3 = none look like it."""
    d = point - model["means"][1]
    return float(np.sqrt(d @ np.linalg.solve(model["pooled"], d)))


def score_line(model: dict, level: float, span: float = 6.0) -> np.ndarray:
    """Two end points of the line where the score equals `level`."""
    w, b = model["w"], model["b"]
    foot = (level - b) * w / (w @ w)
    along = np.array([-w[1], w[0]]) / np.linalg.norm(w)
    return np.array([foot - span * along, foot + span * along])


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

CAPTIONS = [
    "Every pear is one point (two of its ring features)",
    "Healthy and bad pears overlap, and the features vary together",
    "The model: a boundary, and the weights w at right angles to it",
    "Target: the mean score of the bad pears (dashed)",
    "One healthy pear, two ways to reach that score",
    "Same score - but only the pattern lands among real bad pears",
    "Our counterfactual: along the pattern, as far as the mean bad score",
]


def draw_frame(ax, x, group, model, way, step: int, t: float, jitter: np.ndarray) -> None:
    """Draw step `step` (0 to 6) at progress t (0 to 1) of its movement."""
    ax.clear()
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("ring feature 1", color=INK)
    ax.set_ylabel("ring feature 2", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    shown = x + jitter if step == 0 else x
    if step == 0:
        colours = GREY
    elif step == 1:
        mix = t
        colours = [_blend(GREY, HEALTHY if g == 0 else BAD, mix) for g in group]
    else:
        colours = [HEALTHY if g == 0 else BAD for g in group]
    dim = 0.35 if step >= 4 else 0.8
    ax.scatter(shown[:, 0], shown[:, 1], s=18, c=colours, alpha=dim, linewidths=0)
    if step >= 1:
        ax.text(-4.0, 2.25, "healthy", color=HEALTHY, fontsize=11, weight="bold")
        ax.text(-4.0, 1.9, "bad", color=BAD, fontsize=11, weight="bold")

    if step >= 2:
        line = score_line(model, model["boundary"])
        ax.plot(line[:, 0], line[:, 1], color=INK, lw=2)
        # The w arrow sits on the boundary away from the pear's routes (upper part of the line).
        unit = model["w"] / np.linalg.norm(model["w"])
        foot = line[0] + 0.78 * (line[1] - line[0])
        if foot[1] < 0:
            foot = line[0] + 0.22 * (line[1] - line[0])
        ax.annotate("", xy=foot + 1.2 * unit, xytext=foot,
                    arrowprops={"arrowstyle": "-|>", "color": W_COLOUR, "lw": 2})
        ax.text(*(foot + 1.3 * unit + np.array([0.08, 0.05])), "w", color=W_COLOUR,
                fontsize=12, weight="bold")
    if step >= 3:
        line = score_line(model, 1.0)
        ax.plot(line[:, 0], line[:, 1], color=BAD, lw=1.5, ls="--")

    if step >= 4:
        start = way["start"]
        ax.scatter(*start, s=110, color=HEALTHY, edgecolor=INK, linewidths=1.5, zorder=5)
        for key, colour, name in (("along_w", W_COLOUR, "along w"),
                                  ("along_pattern", PATTERN_COLOUR, "along the pattern")):
            if step == 6 and key == "along_w":
                continue
            end = way[key]
            ax.annotate("", xy=end, xytext=start,
                        arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 2,
                                    "ls": "-" if step >= 5 else ":"})
            ax.text(*(end + np.array([0.12, 0.12])), name, color=colour, fontsize=10,
                    weight="bold")
    if step >= 5:
        for key, colour in (("along_w", W_COLOUR), ("along_pattern", PATTERN_COLOUR)):
            if step == 6 and key == "along_w":
                continue
            end = way[key]
            here = way["start"] + min(t * 1.2, 1) * (end - way["start"])
            ax.scatter(*here, s=110, color=BAD if key == "along_pattern" else "white",
                       edgecolor=colour, linewidths=2.2, zorder=6)
    ax.set_title(CAPTIONS[step], fontsize=12, color=INK, loc="left")


def _blend(a: str, b: str, t: float) -> tuple:
    ca = np.array([int(a[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    cb = np.array([int(b[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple((1 - t) * ca + t * cb)


def main() -> None:
    rng = np.random.default_rng(SEED)
    x, group = make_groups(rng)
    model = fit_model(x, group)
    pear = choose_pear(x, group, model)
    way = routes(x[pear], model, target=1.0)
    angle = np.degrees(np.arccos(
        model["w"] @ model["pattern"] / np.linalg.norm(model["w"]) / np.linalg.norm(model["pattern"])
    ))
    diff = model["means"][1] - model["means"][0]
    # clip: rounding can put the cosine of two parallel vectors just above 1
    angle_mean = np.degrees(np.arccos(np.clip(
        diff @ model["pattern"] / np.linalg.norm(diff) / np.linalg.norm(model["pattern"]), -1, 1
    )))
    print(f"{2 * N_PER_GROUP} mock pears ({N_PER_GROUP} per group), seed {SEED}")
    print(f"angle between w and the pattern: {angle:.0f} degrees")
    print(f"angle between the pattern and the difference of the group means: {angle_mean:.1f} degrees")
    for key in ("start", "along_w", "along_pattern"):
        point = way[key]
        print(f"{key:14s} score {point @ model['w'] + model['b']:.2f},"
              f" distance to the bad mean {distance_to_bad(point, model):.2f} (Mahalanobis)")

    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=110, layout="constrained")
    jitter_rng = np.random.default_rng(SEED + 1)
    # Frames per step: still steps 12 (1.2 s at 10 frames per second), moving ones longer.
    per_step = [30, 20, 25, 25, 30, 40, 40]
    plan = [(s, k / max(n - 1, 1)) for s, n in enumerate(per_step) for k in range(n)]

    def update(i):
        step, t = plan[i]
        jitter = jitter_rng.normal(0, 0.06, x.shape) if step == 0 else 0
        draw_frame(ax, x, group, model, way, step, t, jitter)

    FuncAnimation(fig, update, frames=len(plan)).save(
        OUT / "counterfactual.gif", writer=PillowWriter(fps=10)
    )
    for step in range(7):
        draw_frame(ax, x, group, model, way, step, 1.0, 0)
        fig.savefig(OUT / f"frame_{step + 1}.png", dpi=200)
    plt.close(fig)

    data = {
        "what": "mock data for the counterfactual slide deck; scripts/counterfactual_animation.py",
        "seed": SEED,
        "points": [[round(float(a), 3), round(float(b), 3), int(g)] for (a, b), g in zip(x, group, strict=True)],
        "w": model["w"].tolist(), "b": float(model["b"]), "pattern": model["pattern"].tolist(),
        "boundary": model["boundary"], "target": 1.0, "pear": pear,
        "routes": {k: v.tolist() for k, v in way.items()},
        "distance_to_bad": {k: distance_to_bad(v, model) for k, v in way.items()},
        "angle_w_pattern": float(angle),
    }
    (OUT / "mock_data.json").write_text(json.dumps(data, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
