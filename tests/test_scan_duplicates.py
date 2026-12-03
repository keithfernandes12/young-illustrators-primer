"""The advisory duplicate scan (scripts/scan_duplicates.py, cross-slice-coherence S5 and S9)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def scan_duplicates(load_script):
    return load_script("scripts/scan_duplicates.py", "scan_duplicates")


HELPER = "def _load(path):\n    a = 1\n    b = 2\n    return a + b + len(path)\n"
TAGS = (
    '{"stage": "s", "owner": o, "data_version": "v", "git_sha": "g", '
    '"base_model": "b", "gate_group": "s", "where": "local"}'
)


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def _kinds(module, root: Path) -> list[str]:
    return [f.kind for f in module.scan(root)]


def test_two_identical_private_helpers_are_reported_and_one_is_not(scan_duplicates, tmp_path):
    one = _tree(tmp_path / "one", {"src/a.py": HELPER})
    two = _tree(tmp_path / "two", {"src/a.py": HELPER, "src/b.py": HELPER})

    assert _kinds(scan_duplicates, one) == []
    assert sorted(_kinds(scan_duplicates, two)) == ["same-body", "same-name"]


def test_a_short_body_is_never_a_duplicate(scan_duplicates, tmp_path):
    tiny = "def f(x):\n    return x\n"
    assert _kinds(scan_duplicates, _tree(tmp_path, {"src/a.py": tiny, "src/b.py": tiny})) == []


def test_a_hand_written_tag_set_is_reported(scan_duplicates, tmp_path):
    root = _tree(tmp_path, {"src/a.py": f"def f(o):\n    return {TAGS}\n"})
    assert _kinds(scan_duplicates, root) == ["tag-set"]


def test_only_a_slice_style_other_than_the_documented_one_is_reported(scan_duplicates, tmp_path):
    slash = "def f(k, v, m):\n    return f'slice/{k}/{v}/{m}'\n"
    colon = "def g(k, v, m):\n    return f'slice/{k}:{v}/{m}'\n"

    assert _kinds(scan_duplicates, _tree(tmp_path / "one", {"src/a.py": slash})) == []
    found = scan_duplicates.scan(_tree(tmp_path / "two", {"src/a.py": slash, "src/b.py": colon}))
    assert [(f.kind, f.where.split(":")[0]) for f in found] == [("slice-style", "src/b.py")]
    assert _kinds(scan_duplicates, _tree(tmp_path / "three", {"src/b.py": colon})) == ["slice-style"]


def test_an_experiment_name_in_two_modules_is_reported(scan_duplicates, tmp_path):
    root = _tree(tmp_path, {"src/a.py": "E = 'yip-drawing'\n", "src/b.py": "E = 'yip-drawing'\n"})
    assert _kinds(scan_duplicates, root) == ["experiment"]


@pytest.mark.parametrize(
    "code, kind",
    [
        ("import subprocess\nsubprocess.run(['git', 'rev-parse', 'HEAD'])\n", "git-rev-parse"),
        ("m.set_tag('owner', 'someone')\n", "literal-owner"),
        ("t = dict(owner='someone')\n", "literal-owner"),
        ("t = {**base, 'owner': 'someone'}\n", "literal-owner"),
        ("MlflowClient().create_run('1')\n", "create-run"),
        ("from mlflow import start_run as sr\n", "mlflow-alias"),
        ("s = getattr(mlflow, 'start_run')\n", "mlflow-alias"),
        ("s = mlflow.start_run\n", "mlflow-alias"),
        ("mlflow.start_run(None, None, None, False, None, {'a': 1})\n", "start-run-tags"),
        ("mlflow.start_run(**opts)\n", "start-run-tags"),
        ("mlflow.start_run(run_name='x')\n", "start-run"),
    ],
)
def test_each_s1_blind_spot_is_reported(scan_duplicates, tmp_path, code, kind):
    assert _kinds(scan_duplicates, _tree(tmp_path, {"src/a.py": code})) == [kind]


def test_scripts_are_scanned_too(scan_duplicates, tmp_path):
    root = _tree(tmp_path, {"scripts/tool.py": "subprocess.run(['git', 'rev-parse', 'HEAD'])\n"})
    assert _kinds(scan_duplicates, root) == ["git-rev-parse"]


def test_a_finding_s1_already_lists_is_marked_known(scan_duplicates, tmp_path):
    found = scan_duplicates.scan(
        _tree(tmp_path, {"src/primer/a.py": "subprocess.run(['git', 'rev-parse'])\n"})
    )

    marked = scan_duplicates.mark_known(found, {("git-rev-parse", "src/primer/a.py")})

    assert [f.known for f in marked] == [True]


def test_the_cli_exits_1_only_for_new_findings(scan_duplicates, tmp_path, capsys):
    clean = _tree(tmp_path / "clean", {"src/a.py": "x = 1\n"})
    dirty = _tree(tmp_path / "dirty", {"src/a.py": HELPER, "src/b.py": HELPER})

    assert scan_duplicates.main(["--root", str(clean)]) == 0
    assert scan_duplicates.main(["--root", str(dirty)]) == 1
    assert "2 findings (2 new, 0 in baseline, 0 known)" in capsys.readouterr().out


def test_methods_with_the_same_name_in_different_classes_are_not_a_duplicate(scan_duplicates, tmp_path):
    one = "class A:\n    def _load(self):\n        a = 1\n        return a\n"
    two = "class B:\n    def _load(self):\n        b = 2\n        return b\n"

    assert _kinds(scan_duplicates, _tree(tmp_path, {"src/a.py": one, "src/b.py": two})) == []


CONVENTIONS = """
REQUIRED_TAGS = frozenset({"w", "x", "y", "z"})
GIT_ALLOWED = {("primer/a.py", "git_sha"): 1}
SHARED_GIT = ("primer/b.py", "_git_state")
START_RUN_ALLOWED = {"primer/c.py": 1}
SHARED_LOGGER = "primer/d.py"
"""


def test_the_required_tags_come_from_the_conventions_file_when_there_is_one(scan_duplicates, tmp_path):
    root = _tree(
        tmp_path,
        {
            "src/primer/_conventions.py": CONVENTIONS,
            "src/a.py": "t = {'w': 1, 'x': 2, 'y': 3, 'z': 4}\n",
        },
    )

    assert _kinds(scan_duplicates, root) == ["tag-set"]


def test_s1s_allowlists_mark_start_run_and_git_sites_known(scan_duplicates, tmp_path):
    root = _tree(
        tmp_path,
        {
            "src/primer/_conventions.py": CONVENTIONS,
            "src/primer/c.py": "mlflow.start_run()\n",
            "src/primer/d.py": "mlflow.start_run()\n",
            "src/primer/e.py": "mlflow.start_run()\n",
            "src/primer/a.py": "subprocess.run(['git', 'rev-parse', 'HEAD'])\n",
            "src/primer/data/versioning.py": "subprocess.run(['git', 'rev-parse', 'HEAD'])\n",
        },
    )

    found = scan_duplicates.mark_known(scan_duplicates.scan(root), scan_duplicates._allowlisted(root))

    new = [f.where.split(":")[0] for f in found if not f.known]
    assert new == ["src/primer/e.py"], "only the site no allowlist lists is new"


def test_a_conventions_file_that_will_not_import_is_named_on_stderr(scan_duplicates, tmp_path, capsys):
    root = _tree(tmp_path, {"src/primer/_conventions.py": "raise RuntimeError('x')\n", "src/a.py": "x = 1\n"})

    assert scan_duplicates.main(["--root", str(root)]) == 0

    assert "allowlist is unavailable" in capsys.readouterr().err


def test_a_tree_without_the_conventions_file_says_nothing_can_be_known(scan_duplicates, tmp_path, capsys):
    # review-pr runs the head's scan on its base; a base older than S12 has no conventions file.
    root = _tree(tmp_path, {"src/a.py": "x = 1\n"})

    assert scan_duplicates.main(["--root", str(root)]) == 0

    err = capsys.readouterr().err
    assert scan_duplicates.CONVENTIONS in err.replace("\\", "/")
    assert "is missing" in err and "count as new" in err


def test_a_tree_with_the_conventions_file_gives_no_warning(scan_duplicates, tmp_path, capsys):
    # A guard, not proof of the fix: it passes without it too, and only catches a warning that
    # always fires.
    root = _tree(tmp_path, {"src/primer/_conventions.py": CONVENTIONS, "src/a.py": "x = 1\n"})

    scan_duplicates.main(["--root", str(root)])

    assert capsys.readouterr().err == ""


def test_a_scan_that_crashes_says_so_and_exits_2(scan_duplicates, tmp_path, capsys):
    root = _tree(tmp_path, {"src/a.py": "def broken(:\n"})

    assert scan_duplicates.main(["--root", str(root)]) == 2

    assert capsys.readouterr().out.startswith("ERROR")


def test_a_root_with_nothing_to_scan_is_an_error_not_a_clean_scan(scan_duplicates, tmp_path, capsys):
    assert scan_duplicates.main(["--root", str(tmp_path / "no-such-folder")]) == 2

    assert capsys.readouterr().out.startswith("ERROR")


def test_the_fallback_tag_set_matches_the_one_in_the_conventions_file(scan_duplicates, load_script):
    conventions = load_script(scan_duplicates.CONVENTIONS, "_conventions_for_scan_test")

    assert scan_duplicates.REQUIRED_TAGS == conventions.REQUIRED_TAGS


def test_the_scan_does_not_execute_a_test_file(scan_duplicates):
    """cross-slice-coherence S12: the scan reads the shared module, not tests/test_conventions.py."""
    assert not scan_duplicates.CONVENTIONS.startswith("tests/")


def test_it_runs_on_the_real_tree(scan_duplicates):
    # Not a count or a name: main changes weekly and S1's allowlists are meant to shrink.
    assert isinstance(scan_duplicates.scan(), list)


# ------------------------------------------------------------------------- the baseline (S9)


def _accept(module, root: Path) -> None:
    """Write the baseline from the tree as it is, as a person running --update-baseline would."""
    assert module.main(["--root", str(root), "--update-baseline"]) == 0


def test_findings_in_the_baseline_are_not_new(scan_duplicates, tmp_path, capsys):
    root = _tree(tmp_path, {"src/a.py": HELPER, "src/b.py": HELPER})
    _accept(scan_duplicates, root)
    capsys.readouterr()

    assert scan_duplicates.main(["--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "0 new, 2 in baseline" in out and "same-name" not in out, "accepted findings are not printed"


def test_a_finding_the_branch_adds_is_the_only_one_reported(scan_duplicates, tmp_path, capsys):
    root = _tree(tmp_path, {"src/a.py": HELPER, "src/b.py": HELPER})
    _accept(scan_duplicates, root)
    (root / "src" / "c.py").write_text(f"def f(o):\n    return {TAGS}\n", encoding="utf-8")
    capsys.readouterr()

    assert scan_duplicates.main(["--root", str(root)]) == 1
    lines = [line for line in capsys.readouterr().out.splitlines() if not line[0].isdigit()]
    assert len(lines) == 1 and lines[0].startswith("tag-set") and "src/c.py" in lines[0]


def test_a_baseline_entry_the_code_no_longer_produces_is_stale(scan_duplicates, tmp_path, capsys):
    root = _tree(tmp_path, {"src/a.py": HELPER, "src/b.py": HELPER})
    _accept(scan_duplicates, root)
    (root / "src" / "b.py").unlink()
    capsys.readouterr()

    assert scan_duplicates.main(["--root", str(root)]) == 1, "a stale entry warns, so the baseline shrinks"
    out = capsys.readouterr().out
    assert "stale" in out and "--update-baseline" in out and "2 stale baseline entries" in out


def test_moving_code_does_not_change_a_fingerprint(scan_duplicates, tmp_path, capsys):
    root = _tree(tmp_path, {"src/a.py": HELPER, "src/b.py": HELPER})
    _accept(scan_duplicates, root)
    (root / "src" / "a.py").write_text("\n\n\nx = 1\n\n" + HELPER, encoding="utf-8")
    capsys.readouterr()

    assert scan_duplicates.main(["--root", str(root)]) == 0
    assert "0 new" in capsys.readouterr().out


def test_two_sites_with_one_fingerprint_are_counted_so_a_third_is_new(scan_duplicates, tmp_path, capsys):
    # Line numbers are not in the fingerprint, so two tag sets in one file look alike.
    two = f"def f(o):\n    return {TAGS}\n\n\ndef g(o):\n    return {TAGS}\n"
    root = _tree(tmp_path, {"src/a.py": two})
    _accept(scan_duplicates, root)
    (root / "src" / "a.py").write_text(two + f"\n\ndef h(o):\n    return {TAGS}\n", encoding="utf-8")
    capsys.readouterr()

    assert scan_duplicates.main(["--root", str(root)]) == 1
    assert "1 new, 2 in baseline" in capsys.readouterr().out


def test_updating_keeps_each_entrys_jira_key_and_leaves_a_new_one_empty(scan_duplicates, tmp_path):
    root = _tree(tmp_path, {"src/a.py": HELPER, "src/b.py": HELPER})
    _accept(scan_duplicates, root)
    path = root / scan_duplicates.BASELINE
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data["accepted"]:
        entry["tracked"] = "KAN-1"
    path.write_text(json.dumps(data), encoding="utf-8")
    (root / "src" / "c.py").write_text(f"def f(o):\n    return {TAGS}\n", encoding="utf-8")

    _accept(scan_duplicates, root)

    tracked = {
        e["fingerprint"].split(" | ")[0]: e["tracked"]
        for e in json.loads(path.read_text(encoding="utf-8"))["accepted"]
    }
    assert tracked == {"same-body": "KAN-1", "same-name": "KAN-1", "tag-set": ""}


def test_updating_keeps_each_entrys_reason(scan_duplicates, tmp_path):
    root = _tree(tmp_path, {"src/a.py": HELPER, "src/b.py": HELPER})
    _accept(scan_duplicates, root)
    path = root / scan_duplicates.BASELINE
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data["accepted"]:
        entry["reason"] = "moves in KAN-1"
    path.write_text(json.dumps(data), encoding="utf-8")

    _accept(scan_duplicates, root)

    reasons = {e["reason"] for e in json.loads(path.read_text(encoding="utf-8"))["accepted"]}
    assert reasons == {"moves in KAN-1"}


def test_a_partly_stale_entry_says_how_many_are_left(scan_duplicates, tmp_path, capsys):
    two = f"def f(o):\n    return {TAGS}\n\n\ndef g(o):\n    return {TAGS}\n"
    root = _tree(tmp_path, {"src/a.py": two})
    _accept(scan_duplicates, root)
    (root / "src" / "a.py").write_text(f"def f(o):\n    return {TAGS}\n", encoding="utf-8")
    capsys.readouterr()

    assert scan_duplicates.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "accepted 2, found 1" in out and "no longer found" not in out


@pytest.mark.parametrize(
    "content",
    ["{not json", '{"accepted": [{"count": 1}]}', '{"accepted": [{"fingerprint": "x", "count": "many"}]}'],
)
def test_a_baseline_that_cannot_be_read_exits_2_naming_the_file(scan_duplicates, tmp_path, capsys, content):
    root = _tree(tmp_path, {"src/a.py": HELPER})
    (root / scan_duplicates.BASELINE).parent.mkdir(parents=True, exist_ok=True)
    (root / scan_duplicates.BASELINE).write_text(content, encoding="utf-8")

    assert scan_duplicates.main(["--root", str(root)]) == 2
    assert capsys.readouterr().out.startswith("ERROR")


def test_all_prints_every_finding_with_its_status(scan_duplicates, tmp_path, capsys):
    root = _tree(tmp_path, {"src/a.py": HELPER, "src/b.py": HELPER})
    _accept(scan_duplicates, root)
    capsys.readouterr()

    scan_duplicates.main(["--root", str(root), "--all"])

    out = capsys.readouterr().out
    assert out.count("[baseline]") == 2, "the seams review reads the whole list"


def test_every_committed_baseline_entry_names_the_jira_issue_that_tracks_it(scan_duplicates):
    # The baseline accepts a finding for now; it must say who owns removing it, as S1's allowlist does.
    entries = scan_duplicates.load_baseline(ROOT / scan_duplicates.BASELINE)
    assert entries, "the committed baseline exists"
    for fingerprint, entry in entries.items():
        assert entry.count >= 1, fingerprint
        assert entry.reason.strip(), f"{fingerprint} has no reason; say why it is not fixed"
        assert entry.tracked.startswith("KAN-") and entry.tracked[4:].isdigit(), (
            f"{fingerprint} has no Jira key; name the issue that tracks it"
        )
