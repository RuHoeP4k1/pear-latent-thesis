# Counterfactual pears: steps on the Mac and on workstation 03173

Written 14 December 2026. Method: `docs/methods_counterfactuals.md`. The Mac makes the edited latents and
scores the volumes; the GPU only decodes. Send the output of each step to Claude before the next one.

## 0. Tonight: the pilot (14 December 2026)

Four pears, 26 volumes. The ResNet judges later, when it is retrained on the 305 fruit; that does not hold up
decoding. The full set waits for the choice between the variants (method document, section 11).

## 1. Mac: prepare (DONE for the pilot: `20261214T162307Z_wedge_edits`)

```bash
uv run --no-sync python -m pearlatent.wedge_edit_run prepare --pilot
```

The last line names the run folder. Without `--pilot` it prepares the full set.

## 2. Copy to the workstation (through H:)

On the Mac: Finder, Cmd + K, `smb://stud-home.icts.kuleuven.be/r0948344`. Copy the folder
`derived/workstation_bundle_pilot` to H: (about 400 MB: the VAE weights and the prepared pilot). It has the
same folders as the repository. On the workstation:

```powershell
robocopy H:\workstation_bundle_pilot D:\Ruben\pear-latent-thesis /E
```

## 3. Workstation: test one decode (a few minutes)

After the push, and only when no ResNet run is active or queued (`git pull` changes the code under it, and
both need the GPU).

```powershell
cd D:\Ruben\pear-latent-thesis
git pull
nvidia-smi
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
$env:PYTHONIOENCODING = "utf-8"
uv run --no-sync python -m pearlatent.wedge_edit_run decode --run derived/wedge_edits/20261214T162307Z_wedge_edits --limit 1
```

It prints the seconds and the highest GPU memory. Whether decoding fits in the 8 GB is not tested yet.
"CUDA out of memory": if `nvidia-smi` shows the GPU is free, stop and send the output to Claude.

## 4. Workstation: decode everything

The same command without `--limit`. It skips volumes that exist, so after a stop start it again.

```powershell
uv run --no-sync python -m pearlatent.wedge_edit_run decode --run derived/wedge_edits/20261214T162307Z_wedge_edits 2>&1 | Tee-Object -FilePath wedge_decode.log
```

Close the Remote Desktop window to leave it running; do not sign out.

## 5. Back to the Mac, and score

```powershell
robocopy D:\Ruben\pear-latent-thesis\derived\wedge_edits H:\wedge_edits /E
```

Copy `wedge_edits` from H: into `derived/` on the Mac (at most 4 MB per volume). Then:

```bash
uv run --no-sync python -m pearlatent.wedge_edit_run score --run derived/wedge_edits/20261214T162307Z_wedge_edits
uv run --no-sync python -m pearlatent.wedge_pilot_check --run derived/wedge_edits/20261214T162307Z_wedge_edits
uv run marimo edit notebooks/27_wedge_counterfactuals.py
```

With a ResNet run on the same fruit list: add `--resnet-run results/<ResNet run>` to `score`.

It stops when the fruit list changed after step 1, and warns when the ResNet was trained on another list.

## 6. Pilot: what settles what

`wedge_pilot_check` answers these in numbers, notebook 27 section 2 shows the images. Look at the images first.

1. Same volume on the GPU as on the Mac?
2. Does browning make the CT darker, inside the wedge only?
3. Does the CT change in the same rings as in real bad pears? Compare `wedge` (shift and stretch) with `shift`.
4. Does Med3D agree, and does the control stay behind the real edit?
