"""PreToolUse hook of the three reviewer agents: which files they may read.

The reviewers (`.claude/agents/*-reviewer.md`) must never open the sealed test set. They may read
files inside this repository, except `data/`, `derived/` (it holds the sealed features and the list
of sealed fruit) and the result folder of the real sealed test. A search (Grep, Glob) must name a
folder or file that holds none of these. Exit code 2 blocks the call and tells the agent why.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCKED_DIRS = {"data", "derived"}
SEALED_RUN = re.compile(r"_sealed_test(/|$)")  # not `_sealed_test_rehearsal`


def refusal(path: Path) -> str | None:
    """Why `path` may not be read, or None when it may."""
    try:
        rel = path.resolve().relative_to(ROOT)
    except ValueError:
        return "it is outside the repository"
    if rel.parts and rel.parts[0].lower() in BLOCKED_DIRS:
        return f"{rel.parts[0]}/ holds raw data or sealed test fruit"
    if SEALED_RUN.search(str(rel)):
        return "it is the result of the sealed test"
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        tool = payload["tool_name"]
        tool_input = payload["tool_input"]
        cwd = Path(payload.get("cwd") or ROOT)
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        print(
            f"Blocked: the reviewer guard could not read the call ({err}).",
            file=sys.stderr,
        )
        return 2

    paths = [cwd / (tool_input.get("file_path") or tool_input.get("path") or ".")]
    if tool in ("Grep", "Glob"):
        # Git-ignored files are skipped by Grep only when the search starts above them, so a search
        # of the whole of results/ is refused, as is a pattern that walks out of its folder.
        if paths[0].resolve() == ROOT / "results":
            print(
                "Blocked: name one run folder in results/, not all of it.",
                file=sys.stderr,
            )
            return 2
        pattern = tool_input.get("pattern" if tool == "Glob" else "glob") or ""
        first = re.split(r"[*?\[{]", pattern)[0]
        if first:
            paths.append(paths[0] / first)
        if ".." in Path(pattern).parts:
            print("Blocked: no '..' in a search pattern.", file=sys.stderr)
            return 2
    for path in paths:
        reason = refusal(path)
        if reason:
            print(f"Blocked: reviewers may not read {path}: {reason}.", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
