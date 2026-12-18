"""Cut check sheets of the sealed fruit (protocol of the sealed test, section 4 step 3; 18 December 2026).

Ruben checks every sealed fruit for cuts with the limit of `docs/outlier_rule.md`, section 11, before any
prediction of these fruit exists. The sheets show only the fruit code: no grade, no score.

Per fruit six panels, as the sheets of the open fruit (14 December 2026): two long sections through the
middle of the volume (stem-calyx axis vertical, calyx at the bottom), then cross-sections at heights 14,
35, 80 and 108 of 128. Heights 14 (bottom) and 108 (neck) are the two heights of the limit: a fruit is
out when the cross-section there has a straight side. 35 and 80 show the body. The open sheets used 15
and 100 instead of 14 and 108; the limit heights are shown here directly.

Written (all under `derived/sealed/cut_check/`, ignored by git):
- `2526_page_NN.png` and `2425_page_NN.png`, 24 fruit per page;
- `cut_decisions.csv`: one row per fruit, `decision` empty, for Ruben to fill in with `keep` or `out`
  (and a `note`).

    uv run python scripts/sealed_cut_sheets.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import polars as pl

from pearlatent.config import load_config
from pearlatent.sealed import read_sealed_fruit

CROSS_SECTION_HEIGHTS = (
    14,
    35,
    80,
    108,
)  # 14 and 108: the limit of outlier_rule section 11
FRUIT_PER_PAGE = 24  # 8 rows of 3 fruit, as the open sheets
FRUIT_PER_ROW = 3
PANELS = 2 + len(CROSS_SECTION_HEIGHTS)


def panels(volume: np.ndarray) -> list[np.ndarray]:
    """Two long sections through the middle and the cross-sections, transposed so the stem is up."""
    middle = volume.shape[0] // 2
    long_sections = [volume[middle].T, volume[:, middle].T]
    cross_sections = [volume[:, :, z].T for z in CROSS_SECTION_HEIGHTS]
    return long_sections + cross_sections


def draw_pages(fruit_ids: list[str], ct_dir, prefix: str, out_dir) -> int:
    """Draw the sheets of one season; return the number of pages."""
    pages = 0
    for start in range(0, len(fruit_ids), FRUIT_PER_PAGE):
        page_ids = fruit_ids[start : start + FRUIT_PER_PAGE]
        rows = FRUIT_PER_PAGE // FRUIT_PER_ROW
        fig, axes = plt.subplots(
            rows, FRUIT_PER_ROW * PANELS, figsize=(24, 11.5), squeeze=False
        )
        for ax in axes.flat:
            ax.axis("off")
        for j, fruit_id in enumerate(page_ids):
            code = fruit_id.split("_", 1)[1]  # "2526_F01" -> "F01"
            volume = np.asarray(nib.load(ct_dir / f"{code}.nii").dataobj, dtype=float)
            volume = volume / volume.max()  # same grey scale for every fruit
            row, column = divmod(j, FRUIT_PER_ROW)
            for q, image in enumerate(panels(volume)):
                ax = axes[row, column * PANELS + q]
                ax.imshow(image, cmap="gray", origin="lower", vmin=0, vmax=1)
                if q == 0:
                    ax.set_title(code, fontsize=13, fontweight="bold")
                elif q >= 2:
                    ax.set_title(f"h {CROSS_SECTION_HEIGHTS[q - 2]}", fontsize=8)
        plt.tight_layout(pad=0.3)
        pages += 1
        fig.savefig(out_dir / f"{prefix}_page_{pages:02d}.png", dpi=80)
        plt.close(fig)
    return pages


def main() -> None:
    """Draw the sheets of both sealed parts and write the empty decision list."""
    cfg = load_config()
    sealed = read_sealed_fruit(cfg.path("derived_dir") / "sealed_fruit.csv")
    out_dir = cfg.path("derived_dir") / "sealed" / "cut_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    for season in ("2526", "2425"):
        ids = sorted(sealed.filter(pl.col("season") == season)["fruit_id"].to_list())
        ct_dir = cfg.path(f"ct_dir_{season}")
        missing = [
            i for i in ids if not (ct_dir / f"{i.split('_', 1)[1]}.nii").exists()
        ]
        if missing:
            raise FileNotFoundError(f"{season}: no volume for {missing}")
        pages = draw_pages(ids, ct_dir, season, out_dir)
        print(f"{season}: {len(ids)} sealed fruit, {pages} pages")

    decisions = out_dir / "cut_decisions.csv"
    if decisions.exists():
        print(f"{decisions.name} exists, not overwritten")
    else:
        sealed.select("fruit_id", "sealed_part").sort("fruit_id").with_columns(
            decision=pl.lit(""), note=pl.lit("")
        ).write_csv(decisions)
        print(f"empty decision list: {decisions}")


if __name__ == "__main__":
    main()
