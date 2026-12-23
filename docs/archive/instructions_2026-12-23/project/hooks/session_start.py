"""SessionStart hook: print the whole of HANDOFF.md and the git status.

Standard output of a SessionStart hook is added to Claude's context. Claude Code keeps hook
output whole only up to a size limit (about 10,000 characters); longer output is cut to a short
preview of about 2 KB. HANDOFF.md is kept under 6 KB so that the file and the git status fit.
"""

import subprocess
import sys
from pathlib import Path

# Most characters of HANDOFF.md to print. Above this the output would risk being cut to a
# preview by Claude Code, so the hook prints a warning and the start of the file instead.
MAX_HANDOFF_CHARS = 8_000


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    handoff = root / "HANDOFF.md"
    if handoff.exists():
        text = handoff.read_text(encoding="utf-8").strip()
        print("== HANDOFF.md ==")
        if len(text) > MAX_HANDOFF_CHARS:
            print(
                f"WARNING: HANDOFF.md has {len(text):,} characters, more than "
                f"{MAX_HANDOFF_CHARS:,}. Only the start is shown; read the file and move "
                "history to docs/log.md."
            )
            text = text[:MAX_HANDOFF_CHARS]
        print(text)
    status = subprocess.run(
        ["git", "status", "--short", "--branch"],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if status:
        print("\n== git status ==")
        print(status)
    if not (root / "config" / "local.toml").exists():
        print(
            "\nNote: config/local.toml is missing on this machine; data paths are not set."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
