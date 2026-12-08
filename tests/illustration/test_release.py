"""Release evidence must identify the actual model and a persisted, conditioned page."""

from pathlib import Path

import pytest

from primer.illustration.release import verify_page


def test_smoke_requires_persistence_conditioning_and_selected_version():
    ready = {"model": {"config_sha256": "selected"}}
    page = {
        "model": ready["model"],
        "generate_ms": 1000,
        "illustration": {"image_ref": "gs://pages/generated.png", "conditioned_on_sketch": True},
    }
    assert verify_page(ready, page, "selected")["result"] == "PASS"
    with pytest.raises(ValueError, match="model"):
        verify_page(ready, page, "another")
    for change in ({"image_ref": "file:///tmp/page.png"}, {"conditioned_on_sketch": False}):
        broken = {**page, "illustration": {**page["illustration"], **change}}
        with pytest.raises(ValueError):
            verify_page(ready, broken, "selected")


def test_page_client_refreshes_token_and_checks_model_and_page():
    import io
    import json

    from primer.illustration.client import PageClient

    calls = []

    def send(request, **kwargs):
        calls.append(request)
        payload = json.loads(request.data)
        return io.BytesIO(
            json.dumps(
                {
                    "model": {"config_sha256": "selected"},
                    "illustration": {
                        "page_index": payload["page_index"],
                        "image_ref": "gs://pages/page.png",
                        "alt_text": "A house",
                        "conditioned_on_sketch": True,
                    },
                }
            ).encode()
        )

    audiences = []

    def token(url):
        audiences.append(url)
        return "synthetic-token"

    client = PageClient("https://worker.example", "selected", token=token, transport=send)
    page = client.illustrate(2, "A house", "crayon", drawing_ref="gs://drawings/synthetic.png")
    assert page.page_index == 2
    assert audiences == ["https://worker.example"]
    assert calls[0].get_header("Authorization") == "Bearer synthetic-token"
    client.config_sha256 = "different"
    with pytest.raises(ValueError, match="version"):
        client.illustrate(2, "A house", "crayon", drawing_ref="gs://drawings/synthetic.png")


def test_monitor_distinguishes_insufficient_data_decay_and_positive_quality_change():
    from primer.illustration.monitor import assess

    base = [{"sketch_lift": 0.5, "stroke_share": 0.1, "bbox_share": 0.4}] * 3
    policy = {"min_samples": 3, "mean_shift": dict.fromkeys(base[0], 0.1)}
    assert assess(base, base[:1], **policy)["status"] == "INSUFFICIENT_DATA"
    assert assess(base, base, **policy)["status"] == "PASS"
    worse = [{**base[0], "sketch_lift": 0.2}] * 3
    assert assess(base, worse, **policy)["retraining_requested"] is True
    better = [{**base[0], "sketch_lift": 0.8}] * 3
    assert assess(base, better, **policy)["status"] == "PASS"
    shifted = [{**base[0], "stroke_share": 0.7}] * 3
    assert "stroke_share" in assess(base, shifted, **policy)["shifts"]


def test_quality_never_records_image_content():
    from PIL import Image

    from primer.illustration.quality import page_quality

    control = Image.new("L", (64, 64), 0)
    control.paste(255, (8, 8, 24, 24))
    page = Image.new("RGB", (64, 64), "white")
    page.paste("black", (8, 8, 24, 24))
    quality = page_quality(control, page)
    assert quality.sketch_lift > 0
    assert set(quality.as_dict()) == {
        "edge_recall",
        "control_recall",
        "sketch_lift",
        "stroke_share",
        "bbox_share",
    }


def test_service_template_pins_image_model_and_staging_limits(load_script):
    import yaml

    prepare = load_script("infra/illustration/prepare_service.py", "illustration_service_template")
    image = "us-central1-docker.pkg.dev/team/yip/illustrate@sha256:" + "a" * 64
    text = prepare.render(
        image,
        "b" * 64,
        "worker@team.iam.gserviceaccount.com",
        "models-bucket",
        "models/illustration/" + "b" * 16,
        "gs://pages-bucket/staging",
    )
    spec = yaml.safe_load(text)["spec"]["template"]
    assert spec["metadata"]["annotations"]["autoscaling.knative.dev/maxScale"] == "1"
    assert spec["spec"]["containers"][0]["image"] == image
    assert spec["spec"]["volumes"][0]["csi"]["readOnly"] is True
    with pytest.raises(ValueError, match="immutable"):
        prepare.render(
            "moving:latest",
            "b" * 64,
            "worker@team.iam.gserviceaccount.com",
            "models-bucket",
            "models/illustration/" + "b" * 16,
            "gs://pages-bucket/staging",
        )


def test_prepared_runtime_can_list_fuse_mount_without_unscoped_object_reads():
    import shlex

    root = Path(__file__).resolve().parents[2]
    script = (root / "infra/illustration/bootstrap-runtime.sh").read_text().replace("\\\n", " ")
    grants = [
        shlex.split(line)
        for line in script.splitlines()
        if line.startswith("gcloud storage buckets add-iam-policy-binding")
    ]
    roles = {args[args.index("--role") + 1]: args for args in grants}
    assert "roles/storage.legacyBucketReader" in roles
    assert "--condition=None" in roles["roles/storage.legacyBucketReader"]
    assert "--condition" in roles["roles/storage.objectViewer"]
    assert "--condition" in roles["roles/storage.objectCreator"]


def test_monitor_reads_page_quality_records_from_a_cloud_logging_export():
    from primer.illustration.monitor import rows

    signals = {"sketch_lift": 0.4, "stroke_share": 0.1, "bbox_share": 0.5}
    export = [
        {"jsonPayload": {"message": "request", "route": "/v1/pages:illustrate", "status": 200}},
        {"jsonPayload": {"message": "page quality", "edge_recall": 0.6, **signals}},
    ]
    assert rows(export) == [signals]
    assert rows([signals]) == [signals], "plain rows pass through unchanged"


def test_cpu_demo_is_explicit_and_keeps_the_default_gpu_template(load_script):
    import yaml

    prepare = load_script("infra/illustration/prepare_service.py", "cpu_demo_service_template")
    args = (
        "us-central1-docker.pkg.dev/team/yip/illustrate@sha256:" + "a" * 64,
        "b" * 64,
        "worker@team.iam.gserviceaccount.com",
        "models-bucket",
        "models/illustration/" + "b" * 16,
        "gs://pages-bucket/staging",
    )
    gpu = yaml.safe_load(prepare.render(*args))
    cpu = yaml.safe_load(prepare.render(*args, cpu_demo=True))
    assert gpu["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "1"
    assert cpu["metadata"]["labels"]["yip-mode"] == "cpu-demo"
    spec = cpu["spec"]["template"]["spec"]
    assert "nodeSelector" not in spec
    assert "nvidia.com/gpu" not in spec["containers"][0]["resources"]["limits"]
    assert "--allow-cpu" in spec["containers"][0]["args"]
    assert spec["timeoutSeconds"] == 900
    env = {item["name"]: item["value"] for item in spec["containers"][0]["env"]}
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "4"


def test_explicit_cpu_timeout_reaches_transport_without_retrying():
    from primer.illustration.client import PageClient

    calls = []

    def fail(request, *, timeout):
        calls.append(timeout)
        raise TimeoutError("synthetic timeout")

    client = PageClient(
        "https://worker.example", "selected", token=lambda _: "fake", transport=fail, timeout=900
    )
    with pytest.raises(TimeoutError):
        client.illustrate(0, "house", "crayon", drawing_ref="gs://synthetic/house.png")
    assert calls == [900], "a retry can duplicate a billed generation whose response was lost"
    for invalid in (True, 0, 901, 1.5):
        with pytest.raises(ValueError, match="timeout"):
            PageClient("https://worker.example", "selected", timeout=invalid)


def test_cpu_smoke_uses_selected_timeout_and_reads_stored_png(monkeypatch):
    import io
    import json

    from primer.illustration import release, sketch

    calls = []
    ready = {"model": {"config_sha256": "selected"}}
    page = {
        **ready,
        "generate_ms": 600000,
        "illustration": {
            "page_index": 2,
            "image_ref": "gs://synthetic/page.png",
            "conditioned_on_sketch": True,
        },
    }

    def send(request, *, timeout):
        calls.append(timeout)
        return io.BytesIO(json.dumps(page if request.data else ready).encode())

    reads = []

    def read(ref):
        reads.append(ref)
        return b"\x89PNG\r\n\x1a\n"

    monkeypatch.setattr(release, "authenticated_transport", send)
    monkeypatch.setattr(sketch, "load_drawing", read)
    times = iter([10.0, 12.5])
    result = release.smoke(
        "https://worker.example",
        "fake",
        "gs://synthetic/sketch.png",
        "selected",
        timeout=900,
        page_index=2,
        clock=lambda: next(times),
    )
    assert result["result"] == "PASS"
    assert result["roundtrip_ms"] == 2500
    assert calls == [900, 900, 900]
    assert reads == ["gs://synthetic/page.png"]


def test_rtx_service_uses_required_resources_and_global_single_instance_cap(load_script):
    import yaml

    prepare = load_script("infra/illustration/prepare_service.py", "rtx_service_template")
    args = (
        "us-central1-docker.pkg.dev/team/yip/illustrate@sha256:" + "a" * 64,
        "b" * 64,
        "worker@team.iam.gserviceaccount.com",
        "models-bucket",
        "models/illustration/" + "b" * 16,
        "gs://pages-bucket/staging",
    )
    service = yaml.safe_load(prepare.render(*args, gpu_type="nvidia-rtx-pro-6000"))
    assert service["metadata"]["annotations"]["run.googleapis.com/maxScale"] == "1"
    revision = service["spec"]["template"]
    assert revision["metadata"]["annotations"]["autoscaling.knative.dev/maxScale"] == "1"
    spec = revision["spec"]
    assert spec["nodeSelector"]["run.googleapis.com/accelerator"] == "nvidia-rtx-pro-6000"
    assert spec["containers"][0]["resources"]["limits"] == {
        "cpu": "20",
        "memory": "80Gi",
        "nvidia.com/gpu": "1",
    }
    assert "--allow-cpu" not in spec["containers"][0]["args"]
    with pytest.raises(ValueError, match="CPU demo"):
        prepare.render(*args, gpu_type="nvidia-rtx-pro-6000", cpu_demo=True)
    with pytest.raises(ValueError, match="GPU type"):
        prepare.render(*args, gpu_type="unsupported")


def test_latency_report_keeps_the_first_slow_page_and_refuses_mixed_models():
    from primer.illustration.release import sample_report

    rows = [
        {"result": "PASS", "model_config": "selected", "roundtrip_ms": value}
        for value in [8000, 1000, 1000, 1000, 1000, 1000]
    ]
    report = sample_report(rows)
    assert report["sample_p50_s"] == 1
    assert report["sample_p95_nearest_rank_s"] == 8
    with pytest.raises(ValueError, match="same selected model"):
        sample_report([*rows[:-1], {**rows[-1], "model_config": "another"}])
    with pytest.raises(ValueError, match="2 to 6"):
        sample_report(rows * 2)


def test_profile_cli_samples_distinct_pages_and_caps_paid_requests(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from primer.illustration import release

    token = tmp_path / "token"
    token.write_text("fake")
    indices = []

    def fake_smoke(*args, page_index, **kwargs):
        indices.append(page_index)
        return {"result": "PASS", "model_config": "selected", "roundtrip_ms": 1000}

    monkeypatch.setattr(
        release.ModelVersion, "from_yaml", lambda _: SimpleNamespace(config_sha256="selected")
    )
    monkeypatch.setattr(release, "smoke", fake_smoke)
    args = [
        "--url",
        "https://worker.example",
        "--token-file",
        str(token),
        "--drawing-ref",
        "gs://synthetic/sketch",
        "--config",
        "unused",
        "--pages",
    ]
    assert release.main([*args, "6"]) == 0
    assert indices == list(range(6))
    with pytest.raises(SystemExit) as refused:
        release.main([*args, "7"])
    assert refused.value.code == 2
    assert indices == list(range(6)), "an oversized sample is refused before any more generation"


@pytest.mark.parametrize("page_index", [-1, 32, True, 1.0])
def test_smoke_refuses_a_page_index_outside_0_to_31_before_any_request(monkeypatch, page_index):
    from primer.illustration import release

    def send(request, *, timeout):
        raise AssertionError("no request may be sent for an invalid page index")

    monkeypatch.setattr(release, "authenticated_transport", send)
    with pytest.raises(ValueError, match="page index must be an integer from 0 to 31"):
        release.smoke(
            "https://worker.example", "fake", "gs://synthetic/sketch.png", "selected", page_index=page_index
        )


def test_smoke_refuses_a_reply_for_a_different_page(monkeypatch):
    import io
    import json

    from primer.illustration import release, sketch

    ready = {"model": {"config_sha256": "selected"}}
    page = {
        **ready,
        "generate_ms": 1000,
        "illustration": {
            "page_index": 0,
            "image_ref": "gs://synthetic/page.png",
            "conditioned_on_sketch": True,
        },
    }

    def send(request, *, timeout):
        return io.BytesIO(json.dumps(page if request.data else ready).encode())

    def read(ref):
        raise AssertionError("a reply for another page must be refused before its PNG is read")

    monkeypatch.setattr(release, "authenticated_transport", send)
    monkeypatch.setattr(sketch, "load_drawing", read)
    with pytest.raises(ValueError, match="different page index"):
        release.smoke("https://worker.example", "fake", "gs://synthetic/sketch.png", "selected", page_index=3)


REPO = Path(__file__).resolve().parents[2]


def _image_sources() -> set[str]:
    """Every source file the illustration worker can import: src/primer/illustration and, following
    its ``primer.*`` imports, every module they reach (a package's ``__init__`` runs too)."""
    import ast

    src = REPO / "src"

    def module_file(parts: list[str]) -> Path | None:
        path = src.joinpath(*parts)
        for candidate in (path / "__init__.py", path.with_suffix(".py")):
            if candidate.exists():
                return candidate
        return None

    files = set((src / "primer" / "illustration").rglob("*.py"))
    todo = list(files)
    while todo:
        names: set[str] = set()
        for node in ast.walk(ast.parse(todo.pop().read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
        for name in names:
            parts = name.split(".")
            if parts[0] != "primer":
                continue
            for i in range(1, len(parts) + 1):
                found = module_file(parts[:i])
                if found and found not in files:
                    files.add(found)
                    todo.append(found)
    return {f.relative_to(REPO).as_posix() for f in files}


def _matches(pattern: str, path: str) -> bool:
    """Cloud Build's includedFiles glob: ``**`` crosses folders, ``*`` does not."""
    import re

    regex = re.escape(pattern).replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
    return re.fullmatch(regex, path) is not None


def test_trigger_watches_every_file_the_worker_image_imports():
    import yaml

    patterns = yaml.safe_load((REPO / "infra/illustration/trigger.yaml").read_text())["includedFiles"]
    needed = _image_sources() | {
        "src/primer/illustration/Dockerfile", "infra/illustration/cloudbuild.yaml",
        "infra/illustration/constraints.txt", "pyproject.toml", "README.md",
    }
    assert "src/primer/data/bias.py" in needed  # the walk follows imports out of the package
    missed = sorted(p for p in needed if not any(_matches(g, p) for g in patterns))
    assert not missed, f"a change to these would not rebuild the image: {missed}"


def test_trigger_only_builds_and_import_tests_the_image():
    import yaml

    build = yaml.safe_load((REPO / "infra/illustration/cloudbuild.yaml").read_text())
    assert {step["name"] for step in build["steps"]} == {"gcr.io/cloud-builders/docker"}
    assert [step["args"][0] for step in build["steps"]] == ["build", "run"]
    assert "deploy" not in (REPO / "infra/illustration/cloudbuild.yaml").read_text()
