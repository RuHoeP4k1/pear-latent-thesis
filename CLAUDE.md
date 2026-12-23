# CLAUDE.md

Master's thesis of Ruben Hoeven (KU Leuven), supervisor Hugo Li. Is internal browning of pears detectable
in the latent of Hugo's frozen 3D autoencoder, and at which grade does that stop? No network is trained
from scratch except the ResNet-18 baseline.

## Protect the data and the test
- Data, labels, weights, latents and result tables never enter git. The repository is public: private
  details go to `private/`. No data to cloud services.
- `data/` is read-only. Products go to `derived/` or `results/<run_id>/` with a `run.json`
  (`pearlatent.runs`). Paths come from `load_config()`. Seeds are fixed and recorded.
- Split by box, never by fruit: use the saved folds and call `assert_no_group_leakage` before fitting.
- Fruit IDs carry the season (`2526_A01`); the same name in two seasons is a different fruit.
  Read labels with `pearlatent.labels.load_labels`, which applies the corrections.
- Never load the sealed test set (boxes F, J, M; Hugo's 66 test fruit) in a notebook. Final results come from
  scripts. The sealed test runs once, on Ruben's go.
- Exclude a volume only under `docs/outlier_rule.md`, never because the fruit is defective.
- Record only results whose output you have read. Mark unverified facts in code `# UNVERIFIED:`.

## Work with Ruben
- Plan first (plan mode) for anything beyond a small fix. Ask before changing the analysis plan
  or starting a run longer than a few minutes.
- Challenge your own reasoning before presenting it: look for the strongest evidence against it.
- If I'm wrong, say so first with evidence. Change position only for new evidence or a better argument.
- Keep replies short: result first, then what I need to decide.
- Scale checks to the risk; don't report routine ones.
- Don't add rules, checks or new .md files unless I ask. Suggest them in one line.
- No black box: for a method step, say what it does and why, and where I can check the result. Do not build
  on results I have not seen. Filters and joins print how many fruit went in and came out.
- Plain literal language; statistical framing before machine-learning framing.
- Bother Hugo only with what blocks the work; keep those points in `private/points_for_hugo.md`.
- Grades are closed: reference only (`docs/methods_plsda.md` section 26).

## Literature
- Cite only papers in my Zotero library. Otherwise give the DOI and mark it UNVERIFIED.
- Before citing a paper for a claim, check that its text supports it. Say so if you only saw the abstract.

## Tools
- `uv` only (`uv add`, `uv run`), never pip. Always `uv sync --extra cpu` (`cu128` on the workstation):
  a plain `uv sync` removes torch. Thesis numbers come from CPU runs.
- marimo, not Jupyter; Polars, not pandas. Hugo's repository has no licence: do not copy its code.
- Commits: `<type>: <description>`, no co-author line.

## Where things are
- `CHARTER.md`: question, fixed decisions, evaluation rules
- `HANDOFF.md`: current state and next steps
- `docs/facts.md`: data, latent, pipeline, statistics, machines, commands ("CLAUDE.md section N" elsewhere = section N there)
- `docs/claims.md`: what the thesis can say, with evidence for and against; `docs/results.md`: every result with its run;
  `docs/decisions.md`: every decision with its reason (new ones only here)
- `thesis/`: the text in LaTeX, one file per chapter (not in git)
- `docs/log.md`: open questions, history
- `docs/methods_*.md`: method records and results
- Skills: `thesis-notebook` before touching `notebooks/`, `workstation-run` before a GPU job
