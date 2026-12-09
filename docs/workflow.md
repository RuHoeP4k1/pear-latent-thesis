# Workflow across machines

## 1. The three machines

| Machine | Operating system | Role | PyTorch build |
|---|---|---|---|
| Laptop | Windows | Main editing, Claude Code sessions, statistics on saved latents, figures | CPU |
| School PC | Windows, no administrator rights | Same as laptop when away from it | CPU |
| Lab workstation 03173 | Windows, Quadro RTX 4000 (8 GB), reached by Remote Desktop through the KU Leuven RDP proxy, shared with other users | ResNet-18 baseline (encoding runs on the laptop) | CUDA 12.8 |
| Mac | macOS | Editing, Claude Code, statistics | CPU |

Git is the only route by which code moves between machines. Data moves separately (university
storage, folder sharing in the Remote Desktop app), and never through git, GitHub or a cloud service.

The workstation was assumed to run Linux until access was granted; it runs Windows (checked
9 December 2026).

## 2. First-time setup on a machine

### Windows (laptop or school PC), no administrator rights needed

```powershell
# 1. Install uv into your user folder
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# 2. Get the code
git clone git@github.com:<your-user>/pear-latent-thesis.git
cd pear-latent-thesis
# 3. Install Python 3.12 and every package, exactly as in uv.lock (CPU PyTorch)
uv sync --extra cpu
# 4. Machine-specific paths
copy config\local.example.toml config\local.toml
notepad config\local.toml
# 5. Check the environment
uv run marimo edit notebooks\00_environment_check.py
```

Or run `scripts\setup.ps1`, which does steps 1, 3 and 4.

If git is not installed on the school PC and cannot be installed, use the portable version
("PortableGit" from git-scm.com), which runs from the user folder.

Claude Code on the school PC: install it in the user folder with the native installer from the
Claude Code documentation, and sign in. If installation is not allowed, edit code there and run
Claude Code only on the laptop.

### Lab workstation 03173 (Windows, Remote Desktop)

Connect with the Windows App (Mac) following the ICTS guide "Connecting to internal Windows
device through an external RDP proxy", A-zone instructions. Then, in PowerShell on the workstation:

```powershell
# 1. uv, if not yet installed (zip into the user folder, no installer script)
mkdir $HOME\tools\uv
Invoke-WebRequest https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip -OutFile $HOME\tools\uv.zip
Expand-Archive $HOME\tools\uv.zip -DestinationPath $HOME\tools\uv
# 2. The code and Hugo's repository at the pinned commit, side by side
git clone https://github.com/RuHoeP4k1/pear-latent-thesis.git
git clone https://github.com/Hugo-Li-Junyan/Synthetic_CT_pear.git
git -C Synthetic_CT_pear checkout 183112f
cd pear-latent-thesis
# 3. Python and packages with the CUDA build of PyTorch
uv sync --extra cu128
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Files outside git (bundle, CT volumes) come from the Mac through the Windows App's folder
sharing (edit the PC, Folders). Close the Remote Desktop window to leave a job running; signing
out stops every program in the session.

## 3. Daily cycle

1. `git pull` and `uv sync --extra cpu` (`--extra cu128` on the workstation; picks up any package
   change another machine committed). Plain `uv sync` without an extra removes torch.
2. Start Claude Code in the repository folder. The session-start hook shows the current state from
   `HANDOFF.md`.
3. Open marimo next to it: `uv run marimo edit --watch notebooks/NN_name.py`. With `--watch` the
   editor reloads when Claude edits the file.
   For live collaboration where Claude runs cells in your open notebook, install the official
   `marimo-pair` skill (section 6) and type `/marimo-pair pair with me on notebooks/NN_name.py`.
4. Work. Commit small steps.
5. `/handoff`, then commit and `git push`.

## 4. PyTorch and CUDA

`pyproject.toml` lists torch in two extras: `cpu` (PyTorch CPU index) and `cu128` (CUDA 12.8
index). Each machine names one in `uv sync --extra ...`; uv refuses both at once. The choice is
by extra and not by operating system because the workstation runs Windows like the laptop
(changed 9 December 2026). `uv run` keeps the build that is installed. The CUDA
wheel works only if the workstation's NVIDIA driver supports that CUDA version (03173: driver
572.60, CUDA 12.8, 9 December 2026). Check with
`nvidia-smi`: the "CUDA Version" in its header is the highest version the driver supports.

- 12.8 or higher: keep `cu128`.
- 12.6 to 12.7: change the `cu128` extra, source and index to `cu126` (URL and name), then `uv lock`.
- Lower: ask the workstation administrator about a driver update, or use `cu118`.

If your laptop has an NVIDIA GPU and you want CUDA there too, use `uv sync --extra cu128` there.
Commit `uv.lock` after every change to `pyproject.toml`.

The two extras resolve to different torch versions (cpu 2.14.1, cu128 2.11.0+cu128 in the lock of
9 December 2026): the cu128 index has no newer build.

## 5. Data and the cloud (molab)

molab gives free GPU notebooks, but molab notebooks are public (unlisted) by default and data
uploaded there leaves the university. Rule until Hugo confirms otherwise in writing: molab only for
toy data or public examples. The project workflow does not depend on it.

## 6. Optional: official marimo agent skills

The marimo team publishes skills that teach agents marimo itself (`marimo-notebook`) and let
Claude Code operate a running notebook (`marimo-pair`). They need Node.js (`npx`) or uv:

```bash
npx skills add marimo-team/skills --agent claude-code
npx skills add marimo-team/marimo-pair --agent claude-code
# without Node.js:
uvx deno -A npm:skills add marimo-team/marimo-pair
```

They install into `.claude/skills/`. Commit them so every machine has the same version. The
repository's own `thesis-notebook` skill takes precedence where the two disagree.

## 7. Remote marimo on the workstation

Inside the Remote Desktop session, run `uv run marimo edit notebooks/` and use the browser on the
workstation. There is no SSH access. See `.claude/skills/workstation-run/SKILL.md`.
