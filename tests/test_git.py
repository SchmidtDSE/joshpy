"""Tests for joshpy.git: which commit a run's files belong to."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from joshpy.git import describe, repo_root


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with model.josh and config.jshc committed."""
    root = tmp_path / "project"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "model.josh").write_text("model\n")
    (root / "config.jshc").write_text("config\n")
    (root / ".gitignore").write_text("*.ignored\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "first")
    return root


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD")[:12]


def test_repo_root_from_a_file_or_folder(repo: Path) -> None:
    (repo / "sub").mkdir()
    assert repo_root(repo / "model.josh") == repo.resolve()
    assert repo_root(repo / "sub") == repo.resolve()
    assert repo_root(repo / "sub" / "not-yet.josh") == repo.resolve()


def test_clean_when_given_files_are_committed(repo: Path) -> None:
    (repo / "scratch.py").write_text("uncommitted, but not one of the run's files\n")
    (repo / "config.jshc").write_text("changed, but not asked about\n")
    assert describe([repo / "model.josh"]) == _head(repo)


@pytest.mark.parametrize(
    "change",
    ["edited", "staged", "untracked", "ignored", "missing"],
)
def test_dirty_when_a_given_file_is_not_committed_as_is(repo: Path, change: str) -> None:
    other = repo / "other.josh"
    if change == "edited":
        (repo / "config.jshc").write_text("changed\n")
        other = repo / "config.jshc"
    elif change == "staged":
        (repo / "config.jshc").write_text("changed\n")
        _git(repo, "add", "config.jshc")
        other = repo / "config.jshc"
    elif change == "untracked":
        other.write_text("new\n")
    elif change == "ignored":
        other = repo / "data.ignored"
        other.write_text("ignored\n")
    # "missing": other.josh doesn't exist

    assert describe([repo / "model.josh", other]) == _head(repo) + "+dirty"


def test_uses_the_repository_of_the_first_file_in_one(repo: Path, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere.josh"
    outside.write_text("not in any repository\n")
    assert describe([None, outside, repo / "model.josh"]) == _head(repo)


def test_none_outside_any_repository(tmp_path: Path) -> None:
    lone = tmp_path / "lone.josh"
    lone.write_text("model\n")
    assert describe([lone]) is None
    assert describe([]) is None


def test_none_before_the_first_commit(tmp_path: Path) -> None:
    root = tmp_path / "fresh"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "model.josh").write_text("model\n")
    assert describe([root / "model.josh"]) is None


def test_no_paths_means_the_current_folder(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo)
    assert describe() == _head(repo)
    (repo / "scratch.py").write_text("anything uncommitted counts here\n")
    assert describe() == _head(repo) + "+dirty"
