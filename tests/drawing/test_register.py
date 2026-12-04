"""S6h: comparison aliases in the artifact bucket, and the registry path left as the stub.

Hermetic. The "bucket" is a local folder through the same ``Store``; no test reads
``YIP_ARTIFACT_BUCKET`` from the real environment or touches ``gs://yip-models``.
"""

from __future__ import annotations

import json

import pytest
from drawing_fakes import safetensors_bytes, write_candidate

from primer.drawing import register
from primer.drawing.model import DrawingConfig, file_sha256


@pytest.fixture
def config():
    return DrawingConfig.from_yaml()


@pytest.fixture
def store(tmp_path):
    return register.artifact_store((tmp_path / "bucket").as_posix(), {})


def candidate(tmp_path, config, name="cand", padding=0):
    return write_candidate(tmp_path / name, config, weights_bytes=safetensors_bytes(padding=padding))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def pretrained_reports(tmp_path, config):
    """The pretrained encoder's three reports, shaped like the real ones (no candidate in them)."""
    folder = tmp_path / "pretrained"
    return {
        "metrics": write_json(folder / "baseline_test.json",
                              {"encoder_revision": config.encoder_revision, "drawing_top5_acc": 0.54}),
        "bias": write_json(folder / "baseline_bias.json",
                           {"provenance": {"encoder_revision": config.encoder_revision}, "rows_sha256": "r"}),
        "stability": write_json(folder / "base_stability.json", {"encoder_revision": config.encoder_revision}),
    }


def verdict_dir(tmp_path, sha, promote=True):
    """S6i's --out-dir, with only the fields promote reads, where the real files keep them."""
    folder = tmp_path / "compare"
    write_json(folder / "verdict.json", {"promote": promote, "reason": "test", "candidate": {"weights_sha256": sha}})
    write_json(folder / "candidate_test.json", {"candidate": {"weights_sha256": sha}})
    write_json(folder / "candidate_bias.json", {"provenance": {"candidate": {"weights_sha256": sha}}})
    write_json(folder / "candidate_stability.json", {"candidate": {"weights_sha256": sha}})
    return folder


def seeded(store, tmp_path, config):
    register.seed_baseline(store, config, pretrained_reports(tmp_path, config), "tester")


# ----------------------------------------------------------------------------- the bucket named


def test_the_bucket_must_be_named_and_is_never_the_data_bucket():
    with pytest.raises(ValueError, match="YIP_ARTIFACT_BUCKET"):
        register.artifact_uri(None, {})
    with pytest.raises(ValueError, match="data bucket"):
        register.artifact_uri("young-illustrators-primer-data", {})
    with pytest.raises(ValueError, match="data bucket"):
        register.artifact_uri(None, {"YIP_ARTIFACT_BUCKET": "gs://young-illustrators-primer-data/"})
    assert register.artifact_uri(None, {"YIP_ARTIFACT_BUCKET": "yip-models"}) == "gs://yip-models"
    assert register.artifact_uri("other", {"YIP_ARTIFACT_BUCKET": "yip-models"}) == "gs://other"


# ------------------------------------------------------------------------------------- upload


def test_an_upload_names_the_folder_by_the_weights_hash_and_sets_the_candidate_alias(tmp_path, store, config):
    folder = candidate(tmp_path, config)
    result = register.upload(store, folder, config, "tester")
    sha = file_sha256(folder / "vision.safetensors")
    assert result["model"] == sha[:register.ID_DIGITS]
    base = f"{register.MODELS}/{result['model']}"
    assert store.read_bytes(f"{base}/vision.safetensors") == (folder / "vision.safetensors").read_bytes()
    assert store.read_json(f"{base}/manifest.json")["encoder_revision"] == config.encoder_revision
    assert store.read_json(f"{base}/record.json")["candidate"]["weights_sha256"] == sha
    aliases = store.read_json(register.ALIASES)
    assert aliases["aliases"] == {"challenger": result["model"], "baseline": None, "previous-baseline": None}
    assert aliases["kind"] == register.FILE_KIND
    assert "Not the MLflow Model Registry" in aliases["note"]


def test_a_candidate_for_another_config_never_reaches_the_bucket(tmp_path, store, config):
    folder = write_candidate(tmp_path / "other", config, encoder_revision="0" * 40)
    with pytest.raises(ValueError, match="encoder_revision"):
        register.upload(store, folder, config, "tester")
    assert not store.exists(register.MODELS)


def test_the_same_weights_again_only_move_the_alias(tmp_path, store, config):
    folder = candidate(tmp_path, config)
    first = register.upload(store, folder, config, "tester")
    again = register.upload(store, folder, config, "tester")
    assert again["record"]["uploaded_at"] == first["record"]["uploaded_at"]
    assert len(store.read_json(register.ALIASES)["history"]) == 2


def test_a_folder_holding_other_weights_is_never_overwritten(tmp_path, store, config):
    folder = candidate(tmp_path, config)
    model = register.upload(store, folder, config, "tester")["model"]
    record = f"{register.MODELS}/{model}/record.json"
    store.write_json(record, store.read_json(record) | {"candidate": {"weights_sha256": "f" * 64}})
    with pytest.raises(ValueError, match="other weights"):
        register.upload(store, folder, config, "tester")


def test_an_unfinished_upload_has_no_record_and_is_redone(tmp_path, store, config):
    folder = candidate(tmp_path, config)
    model = register.upload(store, folder, config, "tester")["model"]
    store.fs.rm(store.path(f"{register.MODELS}/{model}/record.json"))
    assert register.upload(store, folder, config, "tester")["model"] == model
    assert store.exists(f"{register.MODELS}/{model}/record.json")


# ------------------------------------------------------------------------------ seed-baseline


def test_the_pretrained_encoder_seeds_the_first_baseline_with_its_reports(tmp_path, store, config):
    result = register.seed_baseline(store, config, pretrained_reports(tmp_path, config), "tester")
    assert result["model"] == f"pretrained-{config.encoder_revision[:12]}"
    assert result["aliases"]["baseline"] == result["model"]
    record = result["record"]
    assert record["pretrained"] is True
    assert set(record["reports"]) == {"metrics", "bias", "stability"}
    assert store.read_json(record["reports"]["metrics"])["drawing_top5_acc"] == 0.54


def test_seeding_twice_is_refused(tmp_path, store, config):
    seeded(store, tmp_path, config)
    with pytest.raises(ValueError, match="promote or rollback"):
        seeded(store, tmp_path, config)


@pytest.mark.parametrize(
    ("role", "report", "named"),
    [
        ("metrics", {"encoder_revision": "x", "candidate": {"weights_sha256": "a"}}, "fine-tuned"),
        ("stability", {"encoder_revision": "0" * 40}, "revision"),
    ],
)
def test_a_seed_report_that_is_not_the_pretrained_encoders_is_refused(tmp_path, store, config, role, report, named):
    reports = pretrained_reports(tmp_path, config)
    reports[role] = write_json(tmp_path / "bad.json", report)
    with pytest.raises(ValueError, match=named):
        register.seed_baseline(store, config, reports, "tester")
    assert not store.exists(register.ALIASES)


# ------------------------------------------------------------------------- promote / rollback


def test_promote_moves_baseline_to_the_winner_and_the_old_one_to_rollback(tmp_path, store, config):
    seeded(store, tmp_path, config)
    folder = candidate(tmp_path, config)
    model = register.upload(store, folder, config, "tester")["model"]
    sha = file_sha256(folder / "vision.safetensors")
    result = register.promote(store, verdict_dir(tmp_path, sha), "tester")
    pretrained = f"pretrained-{config.encoder_revision[:12]}"
    assert result["aliases"] == {"challenger": None, "baseline": model, "previous-baseline": pretrained}
    reports = store.read_json(f"{register.MODELS}/{model}/record.json")["reports"]
    assert set(reports) == {"metrics", "bias", "stability", "verdict"}
    assert store.read_json(reports["bias"])["provenance"]["candidate"]["weights_sha256"] == sha


@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        (lambda d, sha: write_json(d / "verdict.json", {"promote": False, "reason": "bias bar fails",
                                                         "candidate": {"weights_sha256": sha}}), "does not promote"),
        (lambda d, sha: write_json(d / "verdict.json", {"promote": True, "candidate": {"weights_sha256": "0" * 64}}),
         "other weights"),
        (lambda d, sha: write_json(d / "candidate_stability.json", {"candidate": {"weights_sha256": "0" * 64}}),
         "stability"),
        (lambda d, sha: (d / "candidate_bias.json").unlink(), "cannot be read"),
    ],
)
def test_promote_is_refused_unless_the_verdict_and_reports_are_this_candidates(tmp_path, store, config, spoil, named):
    seeded(store, tmp_path, config)
    folder = candidate(tmp_path, config)
    register.upload(store, folder, config, "tester")
    sha = file_sha256(folder / "vision.safetensors")
    out = verdict_dir(tmp_path, sha)
    spoil(out, sha)
    before = store.read_json(register.ALIASES)["aliases"]
    with pytest.raises(ValueError, match=named):
        register.promote(store, out, "tester")
    assert store.read_json(register.ALIASES)["aliases"] == before


def test_promote_without_a_candidate_is_refused(tmp_path, store, config):
    seeded(store, tmp_path, config)
    with pytest.raises(ValueError, match="no challenger"):
        register.promote(store, tmp_path, "tester")


def test_rollback_is_one_alias_move_and_keeps_the_history(tmp_path, store, config):
    seeded(store, tmp_path, config)
    folder = candidate(tmp_path, config)
    register.upload(store, folder, config, "tester")
    register.promote(store, verdict_dir(tmp_path, file_sha256(folder / "vision.safetensors")), "tester")
    result = register.rollback(store, "tester")
    assert result["aliases"]["baseline"] == f"pretrained-{config.encoder_revision[:12]}"
    assert result["aliases"]["previous-baseline"] is None
    actions = [entry["action"] for entry in store.read_json(register.ALIASES)["history"]]
    assert actions == ["seed-baseline", "upload", "promote", "rollback"]
    with pytest.raises(ValueError, match="nothing to roll back"):
        register.rollback(store, "tester")


def test_an_alias_file_of_another_kind_is_refused(store):
    store.write_json(register.ALIASES, {"candidate": "x"})
    with pytest.raises(ValueError, match="not a comparison-alias file"):
        register.show(store)


# ---------------------------------------------------------------------------------------- CLI


def test_the_cli_uploads_and_shows_and_refuses_with_exit_2(tmp_path, config, capsys):
    bucket = (tmp_path / "bucket").as_posix()
    folder = candidate(tmp_path, config)
    assert register.main(["comparison", "--bucket", bucket, "--by", "t", "upload", str(folder)], {}) == 0
    assert register.main(["comparison", "--bucket", bucket, "show"], {}) == 0
    shown = json.loads(capsys.readouterr().out.split("\n}\n", 1)[1])
    assert shown["records"]["challenger"]["pretrained"] is False
    assert register.main(["comparison", "show"], {}) == 2
    assert "YIP_ARTIFACT_BUCKET" in capsys.readouterr().err


def test_the_registry_path_is_still_the_stub():
    with pytest.raises(NotImplementedError, match="stub"):
        register.main(["--run-id", "r", "--alias", "production"])


def test_no_comparison_alias_shares_a_name_with_the_model_registrys():
    assert set(register.COMPARISON_ALIASES) == {"challenger", "baseline", "previous-baseline"}
    assert not set(register.COMPARISON_ALIASES) & {"candidate", "production", "rollback"}
