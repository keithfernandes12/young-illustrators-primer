"""The shared commit-and-dirty helper, `primer._git.git_state` (cross-slice-coherence S2).

The fake-`subprocess` tests are hermetic. The last two read this checkout's real git, which CI has.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from primer import _git
from primer._git import git_state

ROOT = Path(__file__).resolve().parents[1]


def _fake_git(monkeypatch, *, sha: str | None = "abc1234\n", porcelain: str | None = ""):
    """Answer git the way a checkout would; `None` makes that command fail as if git were absent."""
    calls: list[tuple[list[str], object]] = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs.get("cwd")))
        # A hung git must not stall a run: the call is bounded, by the module's own limit.
        assert kwargs.get("timeout") == _git.TIMEOUT_S and 0 < _git.TIMEOUT_S <= 60
        answer = sha if command[1] == "rev-parse" else porcelain
        if answer is None:
            raise OSError("git is not installed")
        return SimpleNamespace(returncode=0, stdout=answer)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


@pytest.mark.parametrize(
    ("porcelain", "dirty"),
    [(" M src/x.py\n", True), ("?? scratch.txt\n", True), ("", False), (None, None)],
    ids=["modified", "untracked-counts", "clean", "status-fails"],
)
def test_dirty_follows_git_status(monkeypatch, tmp_path, porcelain, dirty):
    _fake_git(monkeypatch, porcelain=porcelain)

    assert git_state(tmp_path) == ("abc1234", dirty)


def test_git_runs_in_the_package_given_not_the_working_directory(monkeypatch, tmp_path):
    calls = _fake_git(monkeypatch)
    package = tmp_path / "some_package"

    git_state(package)

    assert {cwd for _, cwd in calls} == {package}
    status = next(command for command, _ in calls if command[1] == "status")
    assert status[-2:] == ["--", "."], "the dirty check is scoped to that package"


def test_without_git_the_commit_falls_back_to_the_environment_then_unknown(monkeypatch, tmp_path):
    _fake_git(monkeypatch, sha=None, porcelain=None)

    monkeypatch.delenv(_git.SHA_ENV, raising=False)
    assert git_state(tmp_path) == ("unknown", None)

    # In a container the image sets it at build time; the dirty flag stays unknown, not "clean".
    monkeypatch.setenv(_git.SHA_ENV, " f00ba12 ")
    assert git_state(tmp_path) == ("f00ba12", None)


def test_the_environment_never_overrides_a_commit_git_can_read(monkeypatch, tmp_path):
    _fake_git(monkeypatch)
    monkeypatch.setenv(_git.SHA_ENV, "f00ba12")

    assert git_state(tmp_path)[0] == "abc1234"


def test_a_git_that_exits_non_zero_reads_as_unknown(monkeypatch, tmp_path):
    monkeypatch.delenv(_git.SHA_ENV, raising=False)
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: SimpleNamespace(returncode=128, stdout="")
    )

    assert git_state(tmp_path) == ("unknown", None)


def test_a_failing_status_is_unknown_never_clean(monkeypatch, tmp_path):
    # The commit reads fine but `git status` exits non-zero with nothing on stdout. Reading that empty
    # stdout as "no changes" would report a clean tree that nobody checked.
    def run(command, **kwargs):
        if command[1] == "rev-parse":
            return SimpleNamespace(returncode=0, stdout="abc1234\n")
        return SimpleNamespace(returncode=128, stdout="")

    monkeypatch.setattr(subprocess, "run", run)

    assert git_state(tmp_path) == ("abc1234", None)


def test_a_git_that_times_out_reads_as_unknown(monkeypatch, tmp_path):
    monkeypatch.delenv(_git.SHA_ENV, raising=False)

    def hangs(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", _git.TIMEOUT_S))

    monkeypatch.setattr(subprocess, "run", hangs)
    assert git_state(tmp_path) == ("unknown", None)

    # A timeout in the dirty check alone keeps the commit and leaves the flag unknown.
    def status_hangs(command, **kwargs):
        if command[1] == "status":
            raise subprocess.TimeoutExpired(command, _git.TIMEOUT_S)
        return SimpleNamespace(returncode=0, stdout="abc1234\n")

    monkeypatch.setattr(subprocess, "run", status_hangs)
    assert git_state(tmp_path) == ("abc1234", None)


def test_undecodable_git_output_does_not_raise(monkeypatch, tmp_path):
    # `text=True` alone decodes strictly, so bytes git printed that the locale's encoding rejects (a
    # file name in a legacy encoding, in `status`) would raise out of a function documented never to.
    # Real `subprocess.run` here, with the git command swapped for a process that prints such bytes.
    # 0xff is invalid UTF-8 and 0x81 is undefined in cp1252, so it fails to decode on any platform.
    real_run = subprocess.run
    printer = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'caf\\xff\\x81\\n')"]
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: real_run(printer, **kwargs))

    sha, dirty = git_state(tmp_path)

    assert sha.startswith("caf") and dirty is True, "the output decoded with replacement, not an error"


def test_the_recorded_commit_is_the_packages_not_the_callers(monkeypatch, tmp_path):
    # Moved from tests/drawing/test_top5.py with the helper. Run from an unrelated folder, it must
    # still record this checkout's commit, because git runs in the package passed in.
    expected = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()
    monkeypatch.chdir(tmp_path)

    sha, dirty = git_state(ROOT / "src" / "primer" / "drawing")

    assert sha == expected
    assert isinstance(dirty, bool)


def test_the_helper_imports_no_model_area():
    # Any area may import it, so it must import none of them (the plan's boundary for a shared helper).
    import ast

    tree = ast.parse((ROOT / "src" / "primer" / "_git.py").read_text(encoding="utf-8"))
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not {name for name in imported if name.startswith("primer")}
