"""S6d-2a: scoring an S6d-1 candidate, and capping a country's share of training.

Hermetic. A candidate folder is a manifest and a weights file written here; reading and checking
it needs no torch. The one test that loads weights into a module is skipped where torch is absent
(CI), and the real tower is proven by the GPU check recorded in the plan.
"""

from __future__ import annotations

import argparse
import hashlib

import pandas as pd
import pytest
from drawing_fakes import safetensors_bytes, write_candidate

from primer.drawing import bias_report, evaluate, tracking, train
from primer.drawing.model import (
    CANDIDATE_MANIFEST,
    DrawingConfig,
    SiglipEncoder,
    file_sha256,
    prompts_sha256,
    read_candidate,
    safetensors_names,
    verified_bytes,
)


@pytest.fixture
def config():
    return DrawingConfig.from_yaml()


def candidate(tmp_path, config, **overrides):
    return write_candidate(tmp_path / "cand", config, **overrides)


# ------------------------------------------------------------------------------- the candidate


def test_a_matching_candidate_is_identified_by_its_weights_hash_and_manifest(tmp_path, config):
    identity = read_candidate(candidate(tmp_path, config), config)

    assert identity["weights_sha256"] == hashlib.sha256(safetensors_bytes()).hexdigest()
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


def test_the_prompts_hash_is_one_definition_for_the_scoring_file_and_the_manifest(config):
    from primer.drawing import sensitivity

    prompts = config.prompts()

    assert prompts_sha256(prompts) == hashlib.sha256("\n".join(prompts).encode()).hexdigest()
    assert evaluate.scored_under(config, "cpu", "float32")["prompts_sha256"] == prompts_sha256(prompts)
    assert sensitivity.prompts_sha256 is prompts_sha256, "sensitivity records it through the same function"
    assert prompts_sha256(prompts[::-1]) != prompts_sha256(prompts), "order is part of the hash"


def test_a_file_is_hashed_in_chunks_to_the_same_digest(tmp_path):
    data = safetensors_bytes(padding=(1 << 20) * 2 + 7)  # more than two reads of the chunk size
    path = tmp_path / "w.safetensors"
    path.write_bytes(data)

    assert file_sha256(path) == hashlib.sha256(data).hexdigest()


def test_weights_that_changed_after_the_check_are_refused_at_load(tmp_path, config):
    folder = candidate(tmp_path, config)
    identity = read_candidate(folder, config)
    weights = folder / identity["weights"]

    assert verified_bytes(weights, identity["weights_sha256"]) == safetensors_bytes()
    weights.write_bytes(safetensors_bytes(("weight", "bias")))  # replaced between check and load
    with pytest.raises(ValueError, match="changed after it was checked"):
        verified_bytes(weights, identity["weights_sha256"])


def test_tensor_names_come_from_the_header_alone(tmp_path):
    path = tmp_path / "w.safetensors"
    path.write_bytes(safetensors_bytes(("b", "a")))

    assert safetensors_names(path) == ["a", "b"]


@pytest.mark.parametrize(
    "contents",
    [b"", b"weights", b"\xff" * 8 + b"x", (5).to_bytes(8, "little") + b"[1,2]"],
    ids=["empty", "not safetensors", "absurd header length", "header not an object"],
)
def test_a_file_that_is_not_safetensors_is_refused_with_the_arguments(tmp_path, config, contents):
    folder = candidate(tmp_path, config, weights_bytes=contents)

    with pytest.raises(ValueError, match="not a safetensors file"):
        read_candidate(folder, config)


def test_a_checkpoint_with_no_tensors_is_refused(tmp_path, config):
    folder = candidate(tmp_path, config, weights_bytes=safetensors_bytes(()))

    with pytest.raises(ValueError, match="holds no tensors"):
        read_candidate(folder, config)


@pytest.mark.parametrize("manifest", ["[]", "null", '"text"', "3"])
def test_a_manifest_that_is_not_a_json_object_is_refused_not_an_attribute_error(tmp_path, config, manifest):
    folder = candidate(tmp_path, config)
    (folder / CANDIDATE_MANIFEST).write_text(manifest, encoding="utf-8")

    with pytest.raises(ValueError, match="not a JSON object"):
        read_candidate(folder, config)


@pytest.mark.parametrize(
    "name", ["../outside.safetensors", "sub/vision.safetensors", "..", ".", "", None, 7], ids=repr
)
def test_a_weights_name_that_leaves_the_folder_is_refused(tmp_path, config, name):
    folder = candidate(tmp_path, config, weights=name)
    (tmp_path / "outside.safetensors").write_bytes(safetensors_bytes())

    with pytest.raises(ValueError, match="not a file name in the folder"):
        read_candidate(folder, config)


def test_an_absolute_weights_path_is_refused(tmp_path, config):
    outside = tmp_path / "elsewhere.safetensors"
    outside.write_bytes(safetensors_bytes())
    folder = candidate(tmp_path, config, weights=str(outside))

    with pytest.raises(ValueError, match="not a file name in the folder"):
        read_candidate(folder, config)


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
    identity = read_candidate(folder, config)
    target = Model()

    load_candidate_weights(target, folder, torch.float32, identity)

    assert all(
        torch.equal(target.vision_model.state_dict()[k], v)
        for k, v in source.vision_model.state_dict().items()
    )
    safetensors.save_file({"weight": torch.zeros(2, 3)}, str(folder / "vision.safetensors"))
    with pytest.raises(ValueError, match="does not match the vision tower"):
        load_candidate_weights(Model(), folder, torch.float32, read_candidate(folder, config))
    safetensors.save_file(
        {k: v.contiguous() for k, v in source.vision_model.state_dict().items()},
        str(folder / "vision.safetensors"),
    )
    stale = dict(identity, weights_sha256="0" * 64)  # the names match, but not the bytes that were checked
    with pytest.raises(ValueError, match="changed after it was checked"):
        load_candidate_weights(Model(), folder, torch.float32, stale)


# ------------------------------------------- the load wiring, with torch and transformers faked
#
# `ci.yml`'s test job has no torch, so the test above is skipped there (`checks-by-type.yml`'s
# `drawing` row runs it). These fake the three modules the load path imports, which is enough to
# prove what the real tower cannot prove cheaply: that the candidate's weights are loaded at all,
# from the bytes that were hashed, whole, under `strict=True`.


class FakeTensor:
    def to(self, dtype):
        return ("cast", dtype)


class FakeTower:
    """A model with a `vision_model` whose `load_state_dict` records how it was called."""

    def __init__(self, names=("weight",)):
        self.loaded: list[tuple[dict, bool]] = []
        tower = self

        class Vision:
            def state_dict(self):
                return {name: FakeTensor() for name in names}

            def load_state_dict(self, state, strict):
                tower.loaded.append((state, strict))

        self.vision_model = Vision()

    def to(self, device):
        return self

    def eval(self):
        return self


@pytest.fixture
def fake_safetensors(monkeypatch):
    """A `safetensors.torch` whose `load` records the bytes it was given."""
    import sys
    import types

    given: list[bytes] = []
    module = types.ModuleType("safetensors.torch")

    def load(data):
        given.append(data)
        return {name: FakeTensor() for name in ("weight",)}

    module.load = load
    monkeypatch.setitem(sys.modules, "safetensors.torch", module)
    return given


def test_the_bytes_that_were_hashed_are_the_bytes_loaded_whole_and_strictly(
    tmp_path, config, fake_safetensors
):
    from primer.drawing.model import load_candidate_weights

    folder = candidate(tmp_path, config)
    tower = FakeTower()

    load_candidate_weights(tower, folder, "bf16", read_candidate(folder, config))

    assert fake_safetensors == [safetensors_bytes()], "the bytes `verified_bytes` hashed"
    assert tower.loaded == [({"weight": ("cast", "bf16")}, True)], "cast to the tower's dtype, strict=True"


def test_a_tensor_name_mismatch_is_refused_before_any_tensor_is_read(tmp_path, config, fake_safetensors):
    from primer.drawing.model import load_candidate_weights

    folder = candidate(tmp_path, config)
    tower = FakeTower(names=("weight", "bias"))  # the tower has a tensor the file lacks

    with pytest.raises(ValueError, match="does not match the vision tower: missing"):
        load_candidate_weights(tower, folder, "bf16", read_candidate(folder, config))

    assert fake_safetensors == [] and tower.loaded == [], "nothing was built, nothing half-loaded"


def test_weights_that_no_longer_match_the_recorded_hash_are_not_loaded(tmp_path, config, fake_safetensors):
    from primer.drawing.model import load_candidate_weights

    folder = candidate(tmp_path, config)
    identity = read_candidate(folder, config)
    tower = FakeTower()
    (folder / identity["weights"]).write_bytes(safetensors_bytes(("weight",), padding=8))  # replaced

    with pytest.raises(ValueError, match="changed after it was checked"):
        load_candidate_weights(tower, folder, "bf16", identity)

    assert fake_safetensors == [] and tower.loaded == []


def _faked_transformers(monkeypatch, tower):
    """`torch` and `transformers` stand-ins good enough for `SiglipEncoder.load` to run."""
    import sys
    import types

    from primer.drawing.preprocess import default_prepare_config

    size = default_prepare_config().size
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.bfloat16, torch.float32 = "bf16", "fp32"
    processor = types.SimpleNamespace(
        image_processor=types.SimpleNamespace(size={"height": size, "width": size})
    )
    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *a, **k: processor)
    transformers.AutoModel = types.SimpleNamespace(from_pretrained=lambda *a, **k: tower)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def test_the_encoder_loads_the_candidates_weights_into_the_tower_it_builds(
    tmp_path, config, fake_safetensors, monkeypatch
):
    tower = FakeTower()
    _faked_transformers(monkeypatch, tower)
    encoder = SiglipEncoder(config, device="cpu", candidate=candidate(tmp_path, config))

    encoder.load()

    assert tower.loaded == [({"weight": ("cast", "fp32")}, True)]
    assert fake_safetensors == [safetensors_bytes()]
    assert encoder.candidate_identity["weights_sha256"] == hashlib.sha256(safetensors_bytes()).hexdigest()


def test_the_base_encoder_loads_no_candidate_weights(config, fake_safetensors, monkeypatch):
    tower = FakeTower()
    _faked_transformers(monkeypatch, tower)

    SiglipEncoder(config, device="cpu").load()

    assert tower.loaded == [] and fake_safetensors == []
