# ResNet-18 runs on the lab workstation: steps

Written 9 December 2026. In PowerShell on the workstation, one block at a time.
Send the output of each step to Claude before the next one.

ALWAYS include `--amp` in a training command. Without it the run uses float32, does not
fit in the 8 GB GPU and takes 8 to 10 hours (`docs/methods_resnet.md` section 6a).
Keep the PowerShell window open during a run. Do not switch the VPN on or off while connected.

## 1. Latest code and packages (1 minute)

```powershell
cd D:\Ruben\pear-latent-thesis
git pull
uv sync --extra cu128
```

## 2. Is the GPU free?

```powershell
nvidia-smi
```

Memory-Usage should be under about 1500 MiB. Much higher: someone else is on the GPU; stop.

## 3. Preflight (a few minutes)

```powershell
uv run python -m pearlatent.resnet_preflight
```

The mixed-precision lines must say PASS. The float32 lines say FAIL; that is expected.

## 4. Short test run (a few minutes: 6 fruit per box, fold 1, 2 epochs)

```powershell
uv run python -m pearlatent.resnet_baseline --folds 1 --epochs 2 --max-fruit-per-box 6 --amp
```

## 5. Run 1: DONE on 9 December 2026

Training finished (4 folds, out-of-fold predictions for 315 fruit, pooled AUC 0.891 on
binary_23, folder `results\20261209T*_resnet18_binary23`). The ordinal step after it crashed on
Windows (numpy: "array type float64 is unsupported in linalg"); it is redone on the Mac from the
saved predictions. Do not run run 1 again.

## 5a. Diagnostic of the loss spikes of run 1 (added 14 December 2026, before run 2)

Run 2 waits until this is read (Ruben, 14 December 2026). Trains fold 2 again and measures the
validation loss with the stored and with recomputed batch normalisation averages; the question
and the reading rule are at the top of `src/pearlatent/resnet_bn_check.py`.

```powershell
uv run --no-sync python -m pearlatent.resnet_bn_check --amp 2>&1 | Tee-Object -FilePath bn_check.log
Get-Content bn_check.log | Set-Clipboard
```

## 6. Runs with the second recipe (14 December 2026; `docs/methods_resnet.md` section 11b)

One at a time, in this order. Run 2 without `--recompute-bn --augment` is no longer planned.

First, in every new PowerShell window (the first line prevents running out of GPU memory, the
second an error when the last table is printed):

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
$env:PYTHONIOENCODING = "utf-8"
```

A. Run 1, second recipe, seed 369 (DONE on 14 December, pooled AUC 0.944):

```powershell
uv run --no-sync python -m pearlatent.resnet_baseline --amp --recompute-bn --augment 2>&1 | Tee-Object -FilePath run1_recipe2.log
```

B. Run 2 (grades), second recipe, seed 369:

```powershell
uv run --no-sync python -m pearlatent.resnet_baseline --target grades --amp --recompute-bn --augment 2>&1 | Tee-Object -FilePath run2_recipe2.log
```

C. Two more seeds of A, only if the GPU is free (for example overnight):

```powershell
foreach ($s in 370, 371) { uv run --no-sync python -m pearlatent.resnet_baseline --amp --recompute-bn --augment --seed $s 2>&1 | Tee-Object -FilePath "run1_recipe2_seed$s.log" }
```

D. Run 2 with the corrected grade head (`docs/methods_resnet.md` section 11d). Pull the code only
when no run is active or queued:

```powershell
uv run --no-sync python -m pearlatent.resnet_baseline --target grades --amp --recompute-bn --augment --threshold-lr 0.01 2>&1 | Tee-Object -FilePath run2_thresholds.log
```

## 7. Check of the Windows ordinal error (1 minute, while nothing else runs)

```powershell
uv run --no-sync python -m pytest -q tests/test_ordinal.py
```

Send the output to Claude.

## 8. Results to the Mac (through H:)

```powershell
robocopy D:\Ruben\pear-latent-thesis\results H:\results /E
```

Then on the Mac: Finder, Cmd + K, Ruben's H: drive (see `private/workstation.md`), and tell Claude the
`results` folder is there; Claude copies it into the repository and runs the ordinal step.
