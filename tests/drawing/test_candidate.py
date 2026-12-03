"""S6d-2a: scoring an S6d-1 candidate, and capping a country's share of training.

Hermetic. A candidate folder is a manifest and a weights file written here; reading and checking
it needs no torch. The one test that loads weights into a module is skipped where torch is absent
(CI), and the real tower is proven by the GPU check recorded in the plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import pandas as pd
import pytest

from primer.drawing import bias_report, evaluate, tracking, train
from primer.drawing.model import CANDIDATE_MANIFEST, DrawingConfig, SiglipEncoder, read_candidate


@pytest.fixture
def config():
    return DrawingConfig.from_yaml()


def candidate(tmp_path, config, **overrides):
    folder = tmp_path / "cand"
    folder.mkdir(exist_ok=True)
    (folder / "vision.safetensors").write_bytes(b"weights")
    manifest = {
        "weights": "vision.safetensors",
        "module": "vision_model",
        "encoder": config.encoder,
        "encoder_revision": config.encoder_revision,
        "prompt_template": config.prompt_template,
        "prompts_sha256": hashlib.sha256("\n".join(config.prompts()).encode()).hexdigest(),
        "data_version": "v1.1",
        "steps": 300,
        "git_sha": "abc1234",
        "git_dirty": False,
    }
    manifest.update(overrides)
    (folder / CANDIDATE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return folder


# ------------------------------------------------------------------------------- the candidate


def test_a_matching_candidate_is_identified_by_its_weights_hash_and_manifest(tmp_path, config):
    identity = read_candidate(candidate(tmp_path, config), config)

    assert identity["weights_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert (identity["steps"], identity["data_version"], identity["git_sha"]) == (300, "v1.1", "abc1234")


@pytest.mark.parametrize(
    "override, named",
    [
        ({"encoder": "another/model"}, "encoder"),
        ({"encoder_revision": "deadbeef"}, "encoder_revision"),
        ({"prompts_sha256": "0" * 64}, "prompts_sha256"),
        ({"module": "text_model"}, "module"),
    ],
)
def test_a_candidate_trained_for_another_scoring_config_is_refused(tmp_path, config, override, named):
    with pytest.raises(ValueError, match=named):
        read_candidate(candidate(tmp_path, config, **override), config)


def test_a_candidate_without_its_weights_or_manifest_is_refused(tmp_path, config):
    folder = candidate(tmp_path, config)
    (folder / "vision.safetensors").unlink()
    with pytest.raises(ValueError, match="not there"):
        read_candidate(folder, config)
    with pytest.raises(ValueError, match="cannot be read"):
        read_candidate(tmp_path / "nowhere", config)


def test_the_encoder_refuses_a_bad_candidate_when_built_before_any_weights_load(tmp_path, config):
    with pytest.raises(ValueError, match="encoder_revision"):
        SiglipEncoder(config, candidate=candidate(tmp_path, config, encoder_revision="deadbeef"))


def test_without_a_candidate_the_encoder_is_the_base_tower(config):
    encoder = SiglipEncoder(config)

    assert encoder.candidate is None and encoder.candidate_identity is None
    assert evaluate.candidate_kwargs(None) == {}, "no keyword at all, so the call is unchanged"


def test_evaluate_refuses_a_bad_candidate_as_a_parser_error(tmp_path, config, capsys):
    parser = argparse.ArgumentParser(prog="evaluate")

    with pytest.raises(SystemExit):
        evaluate.check_candidate(parser, candidate(tmp_path, config, encoder="x/y"), config)
    assert "encoder" in capsys.readouterr().err
    assert evaluate.check_candidate(parser, None, config) is None


def test_both_evaluate_paths_take_candidate(tmp_path):
    for parser in (evaluate.accuracy_parser(), evaluate.stability_parser()):
        flags = {option for action in parser._actions for option in action.option_strings}
        assert "--candidate" in flags


# ------------------------------------------------------------------- the identity travels on


def test_the_candidate_is_logged_as_params_and_absent_for_the_base(tmp_path, config):
    identity = read_candidate(candidate(tmp_path, config), config)
    base = {"encoder": config.encoder}

    params = tracking.run_params(base | {"candidate": identity})

    assert params["candidate.weights_sha256"] == identity["weights_sha256"]
    assert params["candidate.steps"] == "300"
    assert not any(key.startswith("candidate.") for key in tracking.run_params(base))
    assert not any(key.startswith("candidate.") for key in tracking.run_params(base | {"candidate": None}))


def test_the_bias_report_carries_the_candidate_in_its_provenance():
    assert "candidate" in bias_report.PROVENANCE


# --------------------------------------------------------------------------- the country cap


def frame(us=50, others=("GB", "DE", "FR", "JP", "BR"), each=10):
    return pd.DataFrame({"country_code": ["US"] * us + [c for c in others for _ in range(each)]})


def test_without_a_cap_sampling_is_uniform_and_the_shares_are_recorded():
    probabilities, shares = train.country_sampling(frame(), None)

    assert probabilities is None, "uniform: the same draw S6d-1 made"
    assert shares["US"] == pytest.approx(0.5)


def test_a_cap_holds_every_country_to_its_share_and_matches_capped_weights():
    from primer.data.bias import capped_weights

    rows = frame()
    probabilities, shares = train.country_sampling(rows, 0.3)

    by_country = pd.Series(probabilities).groupby(rows["country_code"]).sum()
    assert by_country["US"] == pytest.approx(0.3)
    assert (by_country <= 0.3 + 1e-12).all()
    assert shares["US"] == pytest.approx(0.3)
    weights = capped_weights(rows["country_code"], 0.3)
    assert list(probabilities) == pytest.approx(list(weights / weights.sum()))


def test_a_missing_country_code_is_sampled_as_unknown_not_dropped():
    rows = pd.DataFrame({"country_code": ["US", None, "GB", None]})

    probabilities, shares = train.country_sampling(rows, 1.0)

    assert len(probabilities) == 4 and "unknown" in shares


@pytest.mark.parametrize("share", [0, 1.5, True, "half"])
def test_a_cap_outside_zero_to_one_is_refused(share):
    raw = yaml_settings() | {"max_country_share": share}
    with pytest.raises(ValueError, match="max_country_share"):
        train.TrainConfig(**raw)


def test_a_config_written_before_the_cap_still_loads_with_it_off(tmp_path):
    import yaml

    raw = yaml_settings()
    raw.pop("max_country_share", None)
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    assert train.TrainConfig.from_yaml(path).max_country_share is None
    assert train.TrainConfig.from_yaml().max_country_share is None, "the shipped config keeps it off"


def yaml_settings():
    import yaml

    return yaml.safe_load(train.TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------- loading the weights (needs torch)


def test_the_weights_load_whole_or_not_at_all(tmp_path, config):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from primer.drawing.model import load_candidate_weights

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = torch.nn.Linear(3, 2)

    source = Model()
    folder = candidate(tmp_path, config)
    safetensors.save_file(
        {k: v.contiguous() for k, v in source.vision_model.state_dict().items()},
        str(folder / "vision.safetensors"),
    )
    target = Model()

    load_candidate_weights(target, folder, torch.float32)

    assert all(
        torch.equal(target.vision_model.state_dict()[k], v)
        for k, v in source.vision_model.state_dict().items()
    )
    safetensors.save_file({"weight": torch.zeros(2, 3)}, str(folder / "vision.safetensors"))
    with pytest.raises(ValueError, match="does not match the vision tower"):
        load_candidate_weights(Model(), folder, torch.float32)
