# Counterfactual pears: steps on the Mac and on workstation 03173

Written 14 December 2026, rewritten 16 December 2026 for the full set. Method:
`docs/methods_counterfactuals.md` (sections 6 and 7: design; section 12: the pilot). The Mac makes the edited
latents and scores the volumes; the GPU only decodes. Send the output of each step to Claude before the next one.

Full set: 188 pears (141 healthy, 47 bad without cavity), 14 volumes each, 2,632 volumes; edited by the final
ring model, judged per fold (methods sections 3, 8 and 13).

**Current run: `20261216T101741Z_wedge_edits`** (prepared 16 December 2026, 329 MB). The run
`20261216T083509Z_wedge_edits` (fold models, no w version) is superseded: it may finish decoding, it is not
scored.

## Copying files between the Mac and 03173 (learned 16 December 2026)

- Only through H:. On the Mac: Finder, Cmd + K, `smb://stud-home.icts.kuleuven.be/r0948344`. This works on
  the campus network (eduroam); over the VPN from home the file server does not answer (port 445 closed).
- Remote Desktop folder redirection (`\\tsclient`) does not work through the KU Leuven RDP proxy (error 1707).
- Hugo's VAE weights are on 03173 since 16 December (`data\weights\hugo_vae\`). From now on only the run
  folder goes over.

## 1. Mac: prepare

```bash
uv run --no-sync python -m pearlatent.wedge_edit_run prepare
```

The last line names the run folder `derived/wedge_edits/<run>`. About 250 MB of latents.

## 2. Mac: copy the run folder to H: (on campus)

Copy `derived/wedge_edits/<run>` to `H:\wedge_edits\<run>`.

## 3. Workstation: copy in, update, test one decode

Only when no ResNet run is active or queued (`git pull` changes the code under it, and both need the GPU).

```powershell
cd D:\Ruben\pear-latent-thesis
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
$env:PYTHONIOENCODING = "utf-8"
robocopy H:\wedge_edits\<run> D:\Ruben\pear-latent-thesis\derived\wedge_edits\<run> /E
git pull
nvidia-smi
uv run --no-sync python -m pearlatent.wedge_edit_run decode --run derived/wedge_edits/<run> --limit 1
```

Pilot: 3 s and 3.1 GB per volume. If it is much slower or runs out of memory while `nvidia-smi` shows the GPU
free, stop and send the output to Claude.

## 4. Workstation: decode everything (about 2.2 hours)

Start it as a separate process, so it keeps running when a window closes (16 December 2026: a decode inside the
PowerShell window stopped when the window closed). Start it once only: two at a time decode the same volumes.

```powershell
$env:PYTHONUNBUFFERED = "1"
Start-Process -FilePath "uv" -ArgumentList "run --no-sync python -m pearlatent.wedge_edit_run decode --run derived/wedge_edits/<run>" -WorkingDirectory D:\Ruben\pear-latent-thesis -WindowStyle Hidden -RedirectStandardOutput wedge_decode_<run>.log -RedirectStandardError wedge_decode_<run>.err
```

Check: `Get-Process python` shows one pair of processes, and the count of
`(Get-ChildItem derived\wedge_edits\<run>\volumes).Count` rises. It skips volumes that exist, so after a stop
start it again.

## 5. Back to the Mac (on campus)

```powershell
robocopy D:\Ruben\pear-latent-thesis\derived\wedge_edits\<run> H:\wedge_edits\<run> /E
```

On the Mac copy `H:\wedge_edits\<run>` into `derived/wedge_edits/` (about 750 MB). Then:

```bash
uv run --no-sync python -m pearlatent.wedge_edit_run score --run derived/wedge_edits/<run> \
    --resnet-run results/20261214T164832Z_resnet18_binary23_bn_aug
uv run marimo edit notebooks/27_wedge_counterfactuals.py
```

`score` stops when the fruit list changed after step 1, and warns when the ResNet was trained on another list.
Pilot: 20 s for 26 volumes, so roughly 35 minutes for the full set.
