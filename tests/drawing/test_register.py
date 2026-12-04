"""S6h: comparison aliases in the artifact bucket, and the registry path left as the stub.

Hermetic. The "bucket" is a local folder through the same ``Store``; no test reads
``YIP_ARTIFACT_BUCKET`` from the real environment or touches ``gs://yip-models``.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from drawing_fakes import safetensors_bytes, write_candidate

from primer.drawing import register
from primer.drawing.bias_report import check_comparable
from primer.drawing.compare import check_scores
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


def scored(config, candidate=None, top5=0.5):
    """An accuracy file in the fields S6i's check_scores reads."""
    out = {
        "data_version": "v1.1",
        "split": "test",
        "limit": None,
        "encoder": config.encoder,
        "encoder_revision": config.encoder_revision,
        "prompts_sha256": "p",
        "dtype": "bfloat16",
        "device": "cuda",
        "overall": {"drawing_top5_acc": top5},
    }
    return out | ({"candidate": candidate} if candidate else {})


def biased(config, candidate=None):
    """A bias report in the fields bias_report's check_comparable reads."""
    provenance = {
        "data_version": "v1.1",
        "split": "test",
        "encoder": config.encoder,
        "encoder_revision": config.encoder_revision,
        "prompt_template": "t",
        "dtype": "bfloat16",
        "candidate": candidate,
    }
    return {
        "provenance": provenance,
        "country": {"tests": []},
        "alpha": 0.05,
        "small_slice": 100,
        "rows_sha256": hashlib.sha256(json.dumps(candidate).encode()).hexdigest(),
    }


def pretrained_reports(tmp_path, config):
    """The pretrained encoder's three reports, shaped like the real ones (no candidate in them)."""
    folder = tmp_path / "pretrained"
    return {
        "metrics": write_json(folder / "baseline_test.json", scored(config)),
        "bias": write_json(folder / "baseline_bias.json", biased(config)),
        "stability": write_json(
            folder / "base_stability.json", {"encoder_revision": config.encoder_revision}
        ),
    }


def file_hashes(reports):
    return {role: hashlib.sha256(path.read_bytes()).hexdigest() for role, path in reports.items()}


def verdict_dir(tmp_path, config, sha, against, promote=True, baseline_candidate=None, name="compare"):
    """S6i's --out-dir as promote reads it: the verdict (with the baseline files it compared
    against) and the candidate's three reports."""
    folder = tmp_path / name
    identity = {"weights_sha256": sha}
    write_json(
        folder / "verdict.json",
        {
            "promote": promote,
            "reason": "test",
            "candidate": identity,
            "baseline_files": against,
            "baseline_candidate": baseline_candidate,
        },
    )
    write_json(folder / "candidate_test.json", scored(config, identity, 0.9))
    write_json(folder / "candidate_bias.json", biased(config, identity))
    write_json(folder / "candidate_stability.json", {"candidate": identity})
    return folder


def seeded(store, tmp_path, config):
    """Seed the pretrained baseline; return the hashes S6i would record for its files."""
    reports = pretrained_reports(tmp_path, config)
    register.seed_baseline(store, config, reports, "tester")
    return file_hashes(reports)


def uploaded(store, tmp_path, config, name="cand", padding=0):
    folder = candidate(tmp_path, config, name, padding)
    model = register.upload(store, folder, config, "tester")["model"]
    return model, file_sha256(folder / "vision.safetensors")


def stored_hashes(store, model):
    reports = store.read_json(f"{register.MODELS}/{model}/record.json")["reports"]
    return {
        role: hashlib.sha256(store.read_bytes(rel)).hexdigest()
        for role, rel in reports.items()
        if role in register.REPORTS
    }


def edited(path, **change):
    return write_json(path, json.loads(path.read_text(encoding="utf-8")) | change)


# ----------------------------------------------------------------------------- the bucket named


def test_the_bucket_must_be_named_and_is_never_the_data_bucket():
    with pytest.raises(ValueError, match="YIP_ARTIFACT_BUCKET"):
        register.artifact_uri(None, {})
    for name in (
        "young-illustrators-primer-data",
        "gs://young-illustrators-primer-data/",
        "gs://young-illustrators-primer-data/models",
    ):
        with pytest.raises(ValueError, match="data bucket"):
            register.artifact_uri(None, {"YIP_ARTIFACT_BUCKET": name})
    with pytest.raises(ValueError, match="data bucket"):
        register.artifact_uri("my-data", {"PRIMER_DATA_URI": "gs://my-data/sub"})
    assert register.artifact_uri(None, {"YIP_ARTIFACT_BUCKET": "yip-models"}) == "gs://yip-models"
    assert register.artifact_uri("other", {"YIP_ARTIFACT_BUCKET": "yip-models"}) == "gs://other"


# ------------------------------------------------------------------------------------- upload


def test_an_upload_names_the_folder_by_the_weights_hash_and_sets_the_challenger_alias(
    tmp_path, store, config
):
    folder = candidate(tmp_path, config)
    result = register.upload(store, folder, config, "tester")
    sha = file_sha256(folder / "vision.safetensors")
    assert result["model"] == sha[: register.ID_DIGITS]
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
    assert store.read_json(record["reports"]["metrics"])["overall"]["drawing_top5_acc"] == 0.5


def test_seeding_twice_is_refused(tmp_path, store, config):
    seeded(store, tmp_path, config)
    with pytest.raises(ValueError, match="promote or rollback"):
        seeded(store, tmp_path, config)


@pytest.mark.parametrize(
    ("role", "change", "named"),
    [
        ("metrics", {"candidate": {"weights_sha256": "a"}}, "fine-tuned"),
        ("stability", {"encoder_revision": "0" * 40}, "revision"),
        ("metrics", {"split": "val"}, "all of `test`"),
        ("metrics", {"limit": 100}, "all of `test`"),
        ("bias", {"rows_sha256": None}, "rows_sha256"),
    ],
)
def test_a_seed_report_s6i_would_not_accept_is_refused(tmp_path, store, config, role, change, named):
    reports = pretrained_reports(tmp_path, config)
    edited(reports[role], **change)
    with pytest.raises(ValueError, match=named):
        register.seed_baseline(store, config, reports, "tester")
    assert not store.exists(register.ALIASES)


# ------------------------------------------------------------------------- promote / rollback


def test_promote_moves_baseline_to_the_winner_and_the_old_one_to_previous_baseline(tmp_path, store, config):
    against = seeded(store, tmp_path, config)
    model, sha = uploaded(store, tmp_path, config)
    result = register.promote(store, verdict_dir(tmp_path, config, sha, against), "tester")
    pretrained = f"pretrained-{config.encoder_revision[:12]}"
    assert result["aliases"] == {"challenger": None, "baseline": model, "previous-baseline": pretrained}
    reports = store.read_json(f"{register.MODELS}/{model}/record.json")["reports"]
    assert set(reports) == {"metrics", "bias", "stability", "verdict"}
    assert store.read_json(reports["bias"])["provenance"]["candidate"]["weights_sha256"] == sha


def test_a_promoted_baselines_stored_reports_pass_s6is_baseline_checks(tmp_path, store, config):
    """The next comparison reads the stored reports as its baseline, with --baseline-candidate."""
    against = seeded(store, tmp_path, config)
    model, sha = uploaded(store, tmp_path, config)
    register.promote(store, verdict_dir(tmp_path, config, sha, against), "tester")
    reports = store.read_json(f"{register.MODELS}/{model}/record.json")["reports"]
    base_metrics, base_bias = store.read_json(reports["metrics"]), store.read_json(reports["bias"])
    challenger = {"weights_sha256": "next"}
    check_scores(base_metrics, scored(config, challenger, 0.95), baseline_candidate=sha)
    check_comparable(base_bias, biased(config, challenger), baseline_candidate=sha)
    with pytest.raises(ValueError, match="a candidate's file"):
        check_scores(base_metrics, scored(config, challenger, 0.95))


def test_a_second_promotion_compares_against_the_first(tmp_path, store, config):
    against = seeded(store, tmp_path, config)
    first, first_sha = uploaded(store, tmp_path, config)
    register.promote(store, verdict_dir(tmp_path, config, first_sha, against), "tester")
    second, second_sha = uploaded(store, tmp_path, config, "cand2", padding=8)
    out = verdict_dir(
        tmp_path,
        config,
        second_sha,
        stored_hashes(store, first),
        baseline_candidate=first_sha,
        name="compare2",
    )
    result = register.promote(store, out, "tester")
    assert result["aliases"] == {"challenger": None, "baseline": second, "previous-baseline": first}


@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        (lambda d: edited(d / "verdict.json", promote=False, reason="bias bar fails"), "does not promote"),
        (lambda d: edited(d / "verdict.json", candidate={"weights_sha256": "0" * 64}), "other weights"),
        (
            lambda d: edited(d / "candidate_stability.json", candidate={"weights_sha256": "0" * 64}),
            "stability",
        ),
        (lambda d: (d / "candidate_bias.json").unlink(), "cannot be read"),
    ],
)
def test_promote_is_refused_unless_the_verdict_and_reports_are_this_candidates(
    tmp_path, store, config, spoil, named
):
    against = seeded(store, tmp_path, config)
    _, sha = uploaded(store, tmp_path, config)
    out = verdict_dir(tmp_path, config, sha, against)
    spoil(out)
    before = store.read_json(register.ALIASES)["aliases"]
    with pytest.raises(ValueError, match=named):
        register.promote(store, out, "tester")
    assert store.read_json(register.ALIASES)["aliases"] == before


@pytest.mark.parametrize(
    ("against", "baseline_candidate", "named"),
    [
        (lambda h: h | {"bias": "0" * 64}, None, "its bias file"),
        (lambda h: {k: v for k, v in h.items() if k != "stability"}, None, "its stability file"),
        (lambda h: {}, None, "its bias, metrics, stability file"),
        (lambda h: h, "f" * 64, "baseline weights"),
    ],
)
def test_promote_is_refused_for_a_verdict_not_compared_against_the_current_baseline(
    tmp_path, store, config, against, baseline_candidate, named
):
    """A verdict for B scored against an older baseline must not put B above the current one."""
    hashes = seeded(store, tmp_path, config)
    _, sha = uploaded(store, tmp_path, config)
    out = verdict_dir(tmp_path, config, sha, against(hashes), baseline_candidate=baseline_candidate)
    with pytest.raises(ValueError, match=named):
        register.promote(store, out, "tester")


def test_promote_without_a_baseline_is_refused(tmp_path, store, config):
    _, sha = uploaded(store, tmp_path, config)
    with pytest.raises(ValueError, match="seed the baseline first"):
        register.promote(store, verdict_dir(tmp_path, config, sha, {}), "tester")


def test_promote_without_a_challenger_is_refused(tmp_path, store, config):
    seeded(store, tmp_path, config)
    with pytest.raises(ValueError, match="no challenger"):
        register.promote(store, tmp_path, "tester")


def test_rollback_is_one_alias_move_and_keeps_the_history(tmp_path, store, config):
    against = seeded(store, tmp_path, config)
    _, sha = uploaded(store, tmp_path, config)
    register.promote(store, verdict_dir(tmp_path, config, sha, against), "tester")
    result = register.rollback(store, "tester")
    assert result["aliases"]["baseline"] == f"pretrained-{config.encoder_revision[:12]}"
    assert result["aliases"]["previous-baseline"] is None
    actions = [entry["action"] for entry in store.read_json(register.ALIASES)["history"]]
    assert actions == ["seed-baseline", "upload", "promote", "rollback"]
    with pytest.raises(ValueError, match="nothing to roll back"):
        register.rollback(store, "tester")


def test_rollback_to_a_model_with_no_record_is_refused(tmp_path, store, config):
    against = seeded(store, tmp_path, config)
    _, sha = uploaded(store, tmp_path, config)
    register.promote(store, verdict_dir(tmp_path, config, sha, against), "tester")
    store.fs.rm(store.path(f"{register.MODELS}/pretrained-{config.encoder_revision[:12]}/record.json"))
    with pytest.raises(ValueError, match="has no record.json"):
        register.rollback(store, "tester")


@pytest.mark.parametrize(
    ("data", "named"),
    [
        ({"candidate": "x"}, "not a comparison-alias file"),
        ({"kind": register.FILE_KIND, "history": []}, "must name exactly"),
        (
            {"kind": register.FILE_KIND, "aliases": {"challenger": None, "baseline": None}, "history": []},
            "must name exactly",
        ),
        (
            {
                "kind": register.FILE_KIND,
                "aliases": dict.fromkeys(register.COMPARISON_ALIASES, 3),
                "history": [],
            },
            "neither a model id nor null",
        ),
        ({"kind": register.FILE_KIND, "aliases": dict.fromkeys(register.COMPARISON_ALIASES)}, "no history"),
    ],
)
def test_an_alias_file_of_the_wrong_shape_is_refused_not_a_traceback(store, data, named):
    store.write_json(register.ALIASES, data)
    with pytest.raises(ValueError, match=named):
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
