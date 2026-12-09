---
name: workstation-run
description: How to prepare, launch and collect long or GPU jobs on the MeBioS lab workstation 03173 (Windows, reached by Remote Desktop) — ResNet-18 baseline. Load before writing anything that will run on the workstation or when the user asks to run something on the GPU.
---

# Running work on the lab workstation

Workstation 03173 runs **Windows** (checked 9 December 2026; it was assumed to be Linux before).
Ruben reaches it by Remote Desktop through the KU Leuven RDP proxy (ICTS guide, A-zone
instructions), from the Windows App on the Mac. There is no SSH and no tmux. Commands run in
PowerShell inside the remote session. Ruben has no administrator rights there.

Hardware: Quadro RTX 4000, 8 GB GPU memory, driver 572.60 (CUDA 12.8). The machine is shared:
on 9 December 2026, 6.8 of 8 GB were already in use by another user's job.

Code arrives only through git. Files outside git (the bundle from `derived/workstation_bundle/`,
the CT volumes) come from the Mac through the Windows App's folder sharing, never through a cloud
service.

## Before launching

1. Commit and push the code from the Mac or laptop. On the workstation: `git pull`, then
   `uv sync --extra cu128`. Never a plain `uv sync`: it removes torch. Never `--extra cpu` here.
   A run from uncommitted code is not reproducible; `run.json` records `dirty: true` if so.
2. Check the GPU is free: `nvidia-smi`. Under Windows (WDDM driver mode) it does not list other
   users' processes, so look at "Memory-Usage" and "GPU-Util" in the header, not the process list.
   If memory is already taken, say so and stop.
3. Check PyTorch sees the GPU:
   `uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
4. Run the preflight and a tiny run first (`--folds 1 --epochs 2`) before the full run.

## Launching a long job

```powershell
uv run python -m pearlatent.resnet_baseline 2>&1 | Tee-Object -FilePath resnet_run1.log
```

- To leave it running: **close the Remote Desktop window. Do not sign out**: signing out ends
  every program in the session. Reconnecting returns to the same session.
- Keep the PowerShell window open; closing it stops the job.
- A Windows restart (updates) stops the job. `resnet_baseline` saves weights at the end of each
  fold and cannot resume mid-run. Whether automatic restarts or a limit on disconnected sessions
  exist was asked to Hugo on 9 December 2026; check `HANDOFF.md` for the answer.
- Data loading with `num_workers > 0` on Windows starts new Python processes (spawn) and needs
  the `if __name__ == "__main__":` guard; both ResNet scripts have it.

## Interactive marimo

Inside the remote session: `uv run marimo edit notebooks/`, and use the browser on the
workstation.

## Outputs

1. Everything goes to `derived/` or `results/<run_id>/` created by `pearlatent.runs.new_run_dir`,
   with `write_run_record(run_dir, params)` called before the job starts.
2. Run folders go back to the Mac through the shared folder. Weights stay out of git.
3. After the run, append to `HANDOFF.md`: run id, what was run, where the output is.

## Failure handling

- CUDA out of memory: first check with `nvidia-smi` whether another user holds the memory. If
  not, stop and ask Ruben. The ResNet batch size (16, Hugo's training default, in
  `resnet_baseline.py` settings) is part of the method; changing it, or switching to `--amp`
  (which has no gradient scaler), is a plan change.
- `torch.cuda.is_available()` is False although a GPU exists: either the CPU build is installed
  (`uv sync --extra cu128` again) or the CUDA wheel does not match the driver. Compare
  `nvidia-smi` (driver's maximum CUDA version) with the `cu128` index in `pyproject.toml`; see
  `docs/workflow.md` section 4.
