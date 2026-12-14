# Counterfactual pears: steps on the Mac and on workstation 03173

Written 14 December 2026. Method: `docs/methods_counterfactuals.md`. The Mac makes the edited latents and
scores the volumes; the GPU only decodes. Send the output of each step to Claude before the next one.

## 0. Before the pilot

- Final fruit list in `derived/volume_decisions.csv`, models refitted.
- ResNet-18, second recipe, trained on that list; its run folder copied to the Mac with the
  `best_fold*.pth` files.
- Code committed and pushed.

Only the test of one decode (step 3) can be done earlier, with any prepared run.

## 1. Mac: prepare (1 minute)

```bash
uv run --no-sync python -m pearlatent.wedge_edit_run prepare --fruit 2526_C23 2526_N17 2526_K07 2526_A03
```

The last line names the run folder, `derived/wedge_edits/<run>`. Without `--fruit` it prepares the full set.

## 2. Copy to the workstation (through H:)

On the Mac, Finder, Cmd + K, `smb://stud-home.icts.kuleuven.be/r0948344`. Copy to H::

| From the Mac | To, on the workstation, under `D:\Ruben\pear-latent-thesis\` | Size |
|---|---|---|
| `derived/wedge_edits/<run>` | `derived\wedge_edits\<run>` | 3 MB (pilot), about 30 MB (full) |
| `data/weights/hugo_vae` (once) | `data\weights\hugo_vae` | 390 MB |

`robocopy H:\hugo_vae D:\Ruben\pear-latent-thesis\data\weights\hugo_vae /E`, and the same for the run folder.

## 3. Workstation: test one decode (a few minutes)

Only when no ResNet run is active or queued (`git pull` changes the code under it).

```powershell
cd D:\Ruben\pear-latent-thesis
git pull
nvidia-smi
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
$env:PYTHONIOENCODING = "utf-8"
uv run --no-sync python -m pearlatent.wedge_edit_run decode --run derived/wedge_edits/<run> --limit 1
```

It prints the seconds and the highest GPU memory. Whether decoding fits in the 8 GB is not tested yet.
"CUDA out of memory": check `nvidia-smi` for another user first. If the GPU is free, stop and tell Claude;
the next try is `--amp` on a freshly prepared run, compared with a Mac decode of the same pear.

## 4. Workstation: decode everything

The same command without `--limit`. It skips volumes that exist, so after a stop start it again.

```powershell
uv run --no-sync python -m pearlatent.wedge_edit_run decode --run derived/wedge_edits/<run> 2>&1 | Tee-Object -FilePath wedge_decode.log
```

Close the Remote Desktop window to leave it running; do not sign out.

## 5. Back to the Mac, and score

Copy `derived\wedge_edits\<run>` back through H: (at most 4 MB per volume, under 1 GB for the full set). Then:

```bash
uv run --no-sync python -m pearlatent.wedge_edit_run score --run derived/wedge_edits/<run> --resnet-run results/<ResNet run>
uv run marimo edit notebooks/27_wedge_counterfactuals.py
```

It stops when the fruit list changed after step 1, and warns when the ResNet was trained on another list.

## 6. Pilot: look before the full run

1. Is `decoded` scored about the same as the real CT? If not, look at that first.
2. Does the GPU give the same volume as the Mac? The unedited decodes of the four pilot pears from 9 November
   are in `derived/step0_examples/`.
3. Does the image change inside the wedge and not on the other side? Does it look like browning?
