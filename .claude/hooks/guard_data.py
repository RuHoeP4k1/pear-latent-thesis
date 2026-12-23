"""PreToolUse hook: refuse edits that would put data into the repository or alter raw data.

Blocks Write/Edit to data/, and to data-like files (volumes, weights, arrays) anywhere.
Also blocks edits that load the sealed test set in a notebook. Notebook 04 is the one exception: it
encoded the sealed volumes in October 2026 and stays as the record of that run.
Exit code 2 blocks the tool call and tells Claude why.
"""

import json
import re
import sys
from pathlib import Path

BLOCKED_DIRS = {"data"}
BLOCKED_SUFFIXES = {
    ".nii",
    ".gz",
    ".mha",
    ".mhd",
    ".raw",
    ".tif",
    ".tiff",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".parquet",
}
ALLOWED_FILES = {"README.md"}
# Text that loads sealed fruit. `drop_sealed` and `sealed_fruit.csv` are not here: they keep it out.
SEALED_LOADING = re.compile(
    r"include_sealed\s*=\s*True|derived/sealed/|[\"']sealed[\"']\s*/|/\s*[\"']sealed[\"']"
    r"|sealed_features|sealed_fruit_with_labels"
)
SEALED_EXCEPTIONS = {"04_encode_latents.py"}


def new_text(tool_input: dict) -> str:
    """The text a Write, Edit or MultiEdit call would put in the file."""
    edits = [tool_input, *(tool_input.get("edits") or [])]
    keys = ("content", "new_string", "new_source")
    return "\n".join(str(edit.get(key) or "") for edit in edits for key in keys)


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    tool_input = payload.get("tool_input") or {}
    file_path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not file_path:
        return 0

    path = Path(file_path)
    root = Path(payload.get("cwd") or ".").resolve()
    try:
        rel = path.resolve().relative_to(root)
    except ValueError:
        rel = path

    if rel.parts and rel.parts[0] in BLOCKED_DIRS and rel.name not in ALLOWED_FILES:
        print(
            f"Blocked: {rel} is inside data/, which is read-only raw data. "
            "Write products to derived/ or results/ from code instead.",
            file=sys.stderr,
        )
        return 2
    if path.suffix.lower() in BLOCKED_SUFFIXES:
        print(
            f"Blocked: {rel} is a data or weights file. These are produced by running code "
            "on the data, never written by hand.",
            file=sys.stderr,
        )
        return 2
    if (
        path.suffix == ".py"
        and "notebooks" in path.parts
        and path.name not in SEALED_EXCEPTIONS
        and SEALED_LOADING.search(new_text(tool_input))
    ):
        print(
            f"Blocked: this edit loads the sealed test set in {path.name}. Sealed fruit are only "
            "read by the script pearlatent.sealed_test.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
