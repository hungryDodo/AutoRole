from __future__ import annotations

from pathlib import Path
import subprocess


def git_path_state(relative: str | None, *, workspace_root: str | Path) -> str:
    """Return tracked/ignored/untracked without reading artifact contents."""
    if relative is None:
        return "not_applicable"
    root = Path(workspace_root).resolve()
    try:
        repository = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if repository.returncode != 0 or Path(repository.stdout.strip()).resolve() != root:
            return "unknown"
        tracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", relative],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if tracked.returncode == 0:
            return "tracked"
        ignored = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "--quiet", "--", relative],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return "ignored" if ignored.returncode == 0 else "untracked"


__all__ = ["git_path_state"]
