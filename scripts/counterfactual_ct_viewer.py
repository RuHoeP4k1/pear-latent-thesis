"""Viewer of several decoded pears and their counterfactuals: cross-section and longitudinal cut (local only).

Run: uv run --no-sync python scripts/counterfactual_ct_gifs.py derived/wedge_edits/<run> [steps ...]
     default steps: wedge_90 wedge_360 (pattern direction, one side and the whole pear)

What goes in: a decoded run (`plan.parquet`, `volumes/<row>.npz`); the pilot pears 2526_A03 and 2526_K07
(healthy, browned) and 2526_C23 and 2526_N17 (bad, healed), when all asked steps are decoded.
What comes out, in derived/figures/counterfactual_ct/<run>/ (ignored by git, rule 7): unedited.png, one PNG per
step, and viewer.html: one file with those images inside and a button per state (arrow keys also switch), so
the states can be compared by clicking back and forth (Ruben, 16 December 2026: preferred over a GIF).

Layout: one column per pear. Top: the cross-section at the height where the widest edit changes the pear most.
Bottom: the longitudinal cut along the stem-calyx axis (third array axis, calyx at the bottom) through the
centre of the wedge, so at 90 degrees the edited side is the right half of the cut.
"""

import base64
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.ndimage import map_coordinates

from pearlatent.config import load_config
from pearlatent.wedge_edit_run import volume_file

DEFAULT_STEPS = ("wedge_90", "wedge_360")
PEARS = ("2526_A03", "2526_K07", "2526_C23", "2526_N17")
BODY_LEVEL = 0.2  # grey value above which a voxel counts as fruit, to find the axis of the cut


def load(run: Path, row: int) -> np.ndarray:
    with np.load(volume_file(run, row)) as saved:
        return saved["volume"].astype(np.float32)


def longitudinal_cut(volume: np.ndarray, centre_deg: float) -> np.ndarray:
    """Plane through the stem-calyx axis at angle `centre_deg` (0 = first array axis, as in `cell_angle`).

    In: one volume (128, 128, 128). Out: (height, 128) image; the side the angle points to is on the right.
    The axis passes through the mean position of the fruit voxels in the plane of the first two axes.
    """
    cx, cy, _ = np.argwhere(volume > BODY_LEVEL).mean(axis=0)
    angle = np.radians(centre_deg)
    s, h = np.meshgrid(np.arange(-64, 64), np.arange(volume.shape[2]), indexing="xy")
    coords = np.stack([cx + s * np.cos(angle), cy + s * np.sin(angle), h])
    return map_coordinates(volume, coords, order=1, mode="constant")


def views(volume: np.ndarray, z: int, centre: float) -> tuple[np.ndarray, np.ndarray]:
    """Cross-section at height z and the longitudinal cut through the wedge centre."""
    return volume[:, :, z].T, longitudinal_cut(volume, centre)


def write_viewer(out_dir: Path, states: list[tuple[str, str]]) -> None:
    """One HTML file with the PNGs inside (base64) and a button per state; left and right arrow keys switch."""
    images = {
        name: base64.b64encode((out_dir / f"{name}.png").read_bytes()).decode() for name, _ in states
    }
    buttons = "".join(f'<button data-i="{i}">{label}</button>' for i, (_, label) in enumerate(states))
    sources = ",".join(f'"data:image/png;base64,{images[name]}"' for name, _ in states)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Counterfactual pears</title>
<style>body{{font-family:-apple-system,sans-serif;margin:16px;background:#fff;color:#3b3a37}}
button{{font-size:16px;padding:6px 16px;margin-right:6px;border:1px solid #3b3a37;background:#fff;cursor:pointer}}
button.on{{background:#3b3a37;color:#fff}} img{{max-width:100%;margin-top:12px}}</style></head><body>
<div>{buttons} <span style="margin-left:12px">arrow keys switch</span></div><img id="view">
<script>const src=[{sources}];let i=0;const b=[...document.querySelectorAll("button")];
function go(k){{i=(k+src.length)%src.length;document.getElementById("view").src=src[i];
b.forEach((x,j)=>x.classList.toggle("on",j===i));}}
b.forEach(x=>x.onclick=()=>go(+x.dataset.i));
document.onkeydown=e=>{{if(e.key==="ArrowRight")go(i+1);if(e.key==="ArrowLeft")go(i-1);}};go(0);</script>
</body></html>"""
    (out_dir / "viewer.html").write_text(html)


def main(run: Path, steps: tuple) -> None:
    cfg = load_config()
    plan = pl.read_parquet(run / "plan.parquet")
    pears = []
    for fid in PEARS:
        part = plan.filter((pl.col("fruit_id") == fid) & pl.col("step").is_in(["decoded", *steps]))
        if part.height < len(steps) + 1 or not all(volume_file(run, k).exists() for k in part["row"]):
            print(f"{fid}: not every step decoded, left out")
            continue
        plain = load(run, part.filter(pl.col("step") == "decoded")["row"][0])
        edited = {s: load(run, part.filter(pl.col("step") == s)["row"][0]) for s in steps}
        widest = max(steps, key=lambda s: int(s.rsplit("_", 1)[1]))
        z = int(np.argmax(np.abs(edited[widest] - plain).sum(axis=(0, 1))))
        centre = float(part["centre"][0])  # same wedge centre for every step of a pear
        pears.append({
            "fruit_id": fid,
            "group": part["group"][0],
            "z": z,
            "plain": views(plain, z, centre),
            "edited": {s: views(v, z, centre) for s, v in edited.items()},
        })
        print(f"{fid}: cross-section at height {z}, wedge centre {centre:.0f} degrees")

    fig, axes = plt.subplots(2, len(pears), figsize=(2.6 * len(pears), 5.6), dpi=100,
                             layout="constrained", squeeze=False)
    images = []
    for col, p in enumerate(pears):
        way = "healthy → browned" if p["group"] == "healthy" else "bad → healed"
        axes[0, col].set_title(f"{p['fruit_id'].removeprefix('2526_')}\n{way}", fontsize=10)
        pair = []
        for row in range(2):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            pair.append(ax.imshow(p["plain"][row], cmap="gray", vmin=0, vmax=1, origin="lower"))
        # height of the cross-section, marked on the longitudinal cut
        axes[1, col].axhline(p["z"], color="#d9822b", lw=0.8, ls=":")
        images.append(pair)
    title = fig.suptitle("", fontsize=12)

    def show(s, a):
        """a = 0: the unedited decoded pears; a = 1: their counterfactuals of step s."""
        for p, pair in zip(pears, images, strict=True):
            for row in range(2):
                base = p["plain"][row]
                pair[row].set_data(base + a * (p["edited"][s][row] - base))
        width = s.rsplit("_", 1)[1]
        title.set_text(f"{width}° edit" if a > 0 else "unedited (decoded)")

    out_dir = cfg.path("derived_dir") / "figures" / "counterfactual_ct" / run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("*.gif")]:
        old.unlink()  # earlier versions were GIFs
    states = [("unedited", "unedited", steps[0], 0.0)]
    states += [(s, f"{s.rsplit('_', 1)[1]}°", s, 1.0) for s in steps]
    for name, _, s, a in states:
        show(s, a)
        fig.savefig(out_dir / f"{name}.png", dpi=150)
    plt.close(fig)
    write_viewer(out_dir, [(name, label) for name, label, _, _ in states])
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), tuple(sys.argv[2:]) or DEFAULT_STEPS)
