"""What the sealed test gives when the primary model is as good as in cross-validation.

Draws 3 of the 12 open boxes, redraws the fruit inside each box, and scores them with the saved
out-of-fold predictions of the primary row; 20,000 times, seed 369. No sealed fruit is read.
The limits in `docs/sealed_test_protocol.md` come from here.

    uv run python scripts/sealed_test_limits.py
"""

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from pearlatent.config import load_config
from pearlatent.plsda import youden_cutoff
from pearlatent.runs import EPO_STRETCH_RUN_DIRS

run = load_config().path("results_dir") / EPO_STRETCH_RUN_DIRS["hugo_vae_hr_sd"]
table = pl.read_parquet(run / "predictions.parquet")
score, bad = table["prediction"].to_numpy(), table["binary_23"].to_numpy()
box = table["box"].to_numpy()
members = [np.flatnonzero(box == name) for name in np.unique(box)]
cutoff = youden_cutoff(score, bad)

rng = np.random.default_rng(369)
rows = []
for _ in range(20_000):
    drawn = rng.choice(len(members), 3, replace=False)
    index = np.concatenate([rng.choice(members[k], len(members[k])) for k in drawn])
    s, b = score[index], bad[index]
    rows.append(
        {
            "fruit": len(b),
            "bad fruit": b.sum(),
            "AUC": roc_auc_score(b, s),
            "bad found, Youden": (s[b == 1] >= cutoff).mean(),
            "good called bad, Youden": (s[b == 0] >= cutoff).mean(),
            "bad found, 0.5": (s[b == 1] >= 0.5).mean(),
            "good called bad, 0.5": (s[b == 0] >= 0.5).mean(),
        }
    )
print(f"{run.name}: {len(bad)} fruit, Youden cut-off {cutoff:.4f}")
for name in rows[0]:
    low, middle, high = np.quantile([r[name] for r in rows], [0.025, 0.5, 0.975])
    print(f"{name:26s} {low:.3f}  {middle:.3f}  {high:.3f}  (2.5 %, median, 97.5 %)")
