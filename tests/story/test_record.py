"""The production record is written only for the serving revision, and never over a newer write."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from primer.story import record

URI = "gs://yip-models/models/story/production.json"


class World:
    """A fake bucket object (generation + content) and a Cloud Run service, driven through `gcloud`."""

    def __init__(self, serving: str | None, content: dict | None = None) -> None:
        self.serving = serving
        self.content = content
        self.generation = 1 if content is not None else 0
        self.calls: list[list[str]] = []
        self.before_copy = None  # hooks to simulate another run acting between this one's steps
        self.after_traffic = None

    def promote(self, revision: str) -> None:
        self.serving = revision

    def write(self, content: dict) -> None:
        self.content, self.generation = content, self.generation + 1

    def __call__(self, cmd):
        cmd = list(cmd)
        self.calls.append(cmd)

        def ok(out: str = "") -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, out, "")

        def fail(err: str) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 1, "", err)

        if cmd[1:4] == ["storage", "objects", "describe"]:
            if self.content is None:
                return fail(f"ERROR: (gcloud.storage.objects.describe) {URI} not found: 404.")
            return ok(f"{self.generation}\n")
        if cmd[1:4] == ["run", "services", "describe"]:
            traffic = [{"revisionName": "yip-story-00001-old", "percent": 0, "tag": "canary"}]
            if self.serving:
                traffic.insert(0, {"revisionName": self.serving, "percent": 100})
            answer = ok(json.dumps({"status": {"traffic": traffic}}))
            if self.after_traffic:
                hook, self.after_traffic = self.after_traffic, None
                hook()
            return answer
        if cmd[1:3] == ["storage", "cp"]:
            if self.before_copy:
                self.before_copy()
            # Like gcloud: with no precondition the copy always lands.
            match = next((a for a in cmd if a.startswith("--if-generation-match=")), None)
            if match and int(match.split("=", 1)[1]) != self.generation:
                return fail(
                    "ERROR: HTTPError 412: At least one of the pre-conditions you specified did not hold."
                )
            self.write(json.loads(Path(cmd[3]).read_text(encoding="utf-8")))
            return ok()
        raise AssertionError(f"unexpected gcloud call: {cmd}")


def candidate(tmp_path: Path, model: str) -> Path:
    path = tmp_path / f"{model}.json"
    path.write_text(json.dumps({"model": model, "temperature": 0.7, "label": "x"}), encoding="utf-8")
    return path


def write(world: World, tmp_path: Path, model: str, revision: str) -> record.Outcome:
    return record.record(candidate(tmp_path, model), revision=revision, uri=URI, service="yip-story",
                         region="us-central1", project="young-illustrators-primer", runner=world)


def copies(world: World) -> list[list[str]]:
    return [c for c in world.calls if c[1:3] == ["storage", "cp"]]


def test_the_serving_revision_is_recorded_with_a_generation_precondition(tmp_path):
    world = World(serving="yip-story-00002-a", content={"model": "old"})
    result = write(world, tmp_path, "A", "yip-story-00002-a")
    assert result.outcome == "written"
    assert world.content["model"] == "A" and world.content["revision"] == "yip-story-00002-a"
    assert "--if-generation-match=1" in copies(world)[0]


def test_no_record_yet_writes_only_if_none_appears(tmp_path):
    world = World(serving="yip-story-00002-a")
    assert write(world, tmp_path, "A", "yip-story-00002-a").outcome == "written"
    assert "--if-generation-match=0" in copies(world)[0]


def test_an_older_record_after_a_newer_promotion_is_refused(tmp_path):
    # Adit's case: A promoted, its record job delayed; B promoted and recorded; then A's record runs.
    world = World(serving="yip-story-00001-z", content={"model": "Z"})
    world.promote("yip-story-00002-a")
    world.promote("yip-story-00003-b")
    assert write(world, tmp_path, "B", "yip-story-00003-b").outcome == "written"

    late = write(world, tmp_path, "A", "yip-story-00002-a")

    assert late.outcome == "stale" and late.serving == "yip-story-00003-b"
    assert world.content["model"] == "B"  # B's record stands, so the next push deploy keeps B
    assert len(copies(world)) == 1  # A never attempted a copy


def test_a_write_racing_a_newer_one_fails_instead_of_overwriting(tmp_path):
    # A passes its traffic check, then B is promoted and recorded before A copies: the generation A
    # read is no longer current, so A's copy is refused, and its retry finds B serving.
    world = World(serving="yip-story-00002-a", content={"model": "Z"})

    def newer_run_lands() -> None:
        world.before_copy = None
        world.promote("yip-story-00003-b")
        world.write({"model": "B", "revision": "yip-story-00003-b"})

    world.before_copy = newer_run_lands
    result = write(world, tmp_path, "A", "yip-story-00002-a")
    assert result.outcome == "stale" and result.serving == "yip-story-00003-b"
    assert world.content["model"] == "B"


def test_the_newest_run_wins_when_an_older_one_copies_first(tmp_path):
    # B (newest, serving) has passed its checks when a late A, which checked while A still served,
    # copies first. B's copy loses the precondition, retries, still serves, and writes.
    world = World(serving="yip-story-00003-b", content={"model": "Z"})

    def older_run_copies() -> None:
        world.before_copy = None
        world.write({"model": "A", "revision": "yip-story-00002-a"})

    world.before_copy = older_run_copies
    result = write(world, tmp_path, "B", "yip-story-00003-b")
    assert result.outcome == "written"
    assert world.content["model"] == "B"


def test_the_generation_is_read_before_the_traffic_check(tmp_path):
    # B is promoted and recorded just after A's traffic check saw A serving. A's generation, read
    # before that check, is now old, so A's copy fails and its retry finds B. Had A read the generation
    # after the check, it would hold B's fresh generation and copy over B.
    world = World(serving="yip-story-00002-a", content={"model": "Z"})

    def newer_run_lands() -> None:
        world.promote("yip-story-00003-b")
        world.write({"model": "B", "revision": "yip-story-00003-b"})

    world.after_traffic = newer_run_lands
    assert write(world, tmp_path, "A", "yip-story-00002-a").outcome == "stale"
    assert world.content["model"] == "B"


def test_a_write_that_keeps_losing_is_a_conflict_and_writes_nothing(tmp_path):
    world = World(serving="yip-story-00002-a", content={"model": "Z"})

    def someone_else_writes() -> None:
        world.write({"model": "Z", "touched": world.generation})

    world.before_copy = someone_else_writes  # never cleared: every attempt loses
    result = write(world, tmp_path, "A", "yip-story-00002-a")
    assert result.outcome == "conflict"
    assert world.content.get("model") == "Z" and len(copies(world)) == record.ATTEMPTS


@pytest.mark.parametrize("err", ["ERROR: 403 PERMISSION_DENIED",
                                 "ERROR: (gcloud.auth) Your default credentials were not found.",
                                 "ERROR: The project p was not found or you lack access."])
def test_an_unreadable_record_is_an_error_not_a_conflict(tmp_path, err):
    """Only gcloud's missing-object answer means "no record yet"; another "not found" is a failure."""
    def runner(cmd):
        if cmd[1:4] == ["storage", "objects", "describe"]:
            return subprocess.CompletedProcess(cmd, 1, "", err)
        raise AssertionError(f"must stop after the generation read: {cmd}")

    result = record.record(candidate(tmp_path, "A"), revision="r", uri=URI, service="yip-story",
                           region="us-central1", project="p", runner=runner)
    assert result.outcome == "error" and "generation" in result.detail


def test_a_revision_superseded_by_a_push_deploy_is_not_recorded(tmp_path):
    world = World(serving="yip-story-00004-push", content={"model": "Z"})
    assert write(world, tmp_path, "A", "yip-story-00002-a").outcome == "stale"
    assert world.content == {"model": "Z"}


def test_no_revision_at_100_percent_is_stale(tmp_path):
    world = World(serving=None, content={"model": "Z"})
    assert write(world, tmp_path, "A", "yip-story-00002-a").outcome == "stale"
    assert not copies(world)


def test_an_unreadable_service_is_an_error_and_writes_nothing(tmp_path):
    def runner(cmd):
        if cmd[1:3] == ["run", "services"]:
            return subprocess.CompletedProcess(cmd, 1, "", "PERMISSION_DENIED")
        if cmd[1:3] == ["storage", "cp"]:
            raise AssertionError("must not copy")
        return subprocess.CompletedProcess(cmd, 0, "3\n", "")

    result = record.record(candidate(tmp_path, "A"), revision="r", uri=URI, service="yip-story",
                           region="us-central1", project="p", runner=runner)
    assert result.outcome == "error"


@pytest.mark.parametrize(("outcome", "code"), [("written", 0), ("stale", 3), ("conflict", 4), ("error", 1)])
def test_cli_exit_codes(monkeypatch, capsys, tmp_path, outcome, code):
    monkeypatch.setattr(record, "record", lambda *a, **k: record.Outcome(outcome, "rev-b", "d"))
    assert (
        record.main(["--candidate", str(candidate(tmp_path, "A")), "--revision", "r", "--uri", URI]) == code
    )
    out = capsys.readouterr().out
    assert f"RECORD_OUTCOME={outcome}" in out and "RECORD_SERVING=rev-b" in out
