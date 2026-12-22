"""Ask git which commit the files a run was made from belong to.

joshpy never commits or changes anything here; it only reads.

Example:
    >>> from joshpy.git import describe
    >>> describe(["models/forest.josh", "configs/forest.jshc.j2"])  # doctest: +SKIP
    '3fa91c0e77d2+dirty'
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

_TIMEOUT_SECONDS = 5


def _git(args: list[str], cwd: Path) -> str | None:
    """Run git in *cwd* and return its stdout, or None if it fails or isn't installed."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
        )
    except (FileNotFoundError, NotADirectoryError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def repo_root(path: str | Path) -> Path | None:
    """The top folder of the git repository holding *path*, or None if there isn't one.

    *path* need not exist, as long as its folder does.
    """
    path = Path(path).resolve()
    folder = path if path.is_dir() else path.parent
    if not folder.is_dir():
        return None
    out = _git(["rev-parse", "--show-toplevel"], folder)
    return Path(out.strip()) if out else None


def describe(paths: Iterable[str | Path | None] | None = None) -> str | None:
    """The short HEAD commit of the repository holding *paths*, plus ``+dirty`` if any
    of them isn't committed as it is.

    A file counts as uncommitted if it's changed, staged, untracked, ignored or
    missing. Other uncommitted work in the repository doesn't count.

    The repository is the one holding the first of *paths* that's inside one; paths
    in another repository or in none are left out. Returns None if no path is in a
    repository, the repository has no commits, or git isn't installed.

    With *paths* None, describes the current folder's repository and counts anything
    uncommitted in it. That's only for callers that don't know which files a run was
    made from.

    Args:
        paths: The files a run was made from. ``None`` entries are skipped.

    Returns:
        12 hex characters, with ``+dirty`` appended if needed, or None.
    """
    if paths is None:
        root = repo_root(Path.cwd())
        if root is None:
            return None
        head = _git(["rev-parse", "HEAD"], root)
        if not head:
            return None
        status = _git(["status", "--porcelain"], root)
        dirty = status is None or bool(status.strip())
        return head.strip()[:12] + ("+dirty" if dirty else "")

    files = [Path(p).resolve() for p in paths if p is not None]
    root = next((r for r in map(repo_root, files) if r is not None), None)
    if root is None:
        return None
    head = _git(["rev-parse", "HEAD"], root)
    if not head:
        return None

    relative = sorted({f.relative_to(root).as_posix() for f in files if f.is_relative_to(root)})
    committed = _git(["ls-tree", "-r", "-z", "--name-only", "HEAD", "--", *relative], root)
    status = _git(["status", "--porcelain", "--ignored", "--", *relative], root)
    if committed is None or status is None:
        dirty = True
    else:
        dirty = bool(set(relative) - set(committed.split("\0"))) or bool(status.strip())
    return head.strip()[:12] + ("+dirty" if dirty else "")
