"""Device selection and reproducibility for PyTorch."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DeviceInfo:
    device: str
    name: str
    total_memory_gb: float | None
    torch_version: str
    cuda_version: str | None
    bf16_supported: bool


def get_device(preference: str = "auto") -> str:
    """Return "cuda", "mps" or "cpu". `preference` overrides "auto" when available."""
    import torch

    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe_device(preference: str = "auto") -> DeviceInfo:
    import torch

    device = get_device(preference)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        return DeviceInfo(
            device=device,
            name=props.name,
            total_memory_gb=round(props.total_memory / 1024**3, 1),
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
    return DeviceInfo(
        device=device,
        name=device.upper(),
        total_memory_gb=None,
        torch_version=torch.__version__,
        cuda_version=None,
        bf16_supported=False,
    )


# Share of the GPU memory PyTorch may hold: 5.5 of the 8 GB of the workstation GPU. Windows uses
# about 1.7 GB, and training needs 4.4 GB. Measured on 14 December 2026 (augmented training step,
# batch 16): no limit 1.52 s, 0.69 gives 0.71 s, 0.60 runs out of memory.
GPU_MEMORY_FRACTION = 0.69


def limit_gpu_memory(device: str, fraction: float = GPU_MEMORY_FRACTION) -> None:
    """Cap the memory PyTorch holds on the GPU; does nothing on another device.

    PyTorch keeps freed memory for reuse and without a limit grew to the full 8 GB; Windows then
    moves data to the much slower system memory instead of giving an error. At the limit PyTorch
    first gives its unused memory back. Results do not change, only speed.
    """
    import torch

    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(fraction)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch. `deterministic=True` trades speed for bitwise repeatability."""
    import torch

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds libraries that use the global generator
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
