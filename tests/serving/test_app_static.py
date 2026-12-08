"""The gateway serves `app/` itself, on one origin, without shadowing the API.

One origin is not a preference. `app/js/api.js` fetches `/v1/...` relative, and the session cookie
is `SameSite=Strict`, so a separately hosted front end would never have its cookie sent and could
not authenticate at all. Serving the files here is what makes the browser's own session the
boundary, which is what lets the Cloud Run service stop being IAM-private.

The risk this file exists for is ordering: a mount at `/` matches anything no earlier route
claimed, so registering it too early silently swallows `/v1/...` and `/healthz`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from primer._webheaders import CSP
from primer.serving import app as app_module

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
SIGNED_IN = "00000000-0000-4000-8000-00000000beef"


@pytest.fixture
def client() -> TestClient:
    return TestClient(
        app_module.create_app(
            recognizer=lambda: None,
            session=lambda request: SIGNED_IN,
        )
    )


def test_the_repository_ships_the_files_being_served() -> None:
    """If this fails, the mount below is serving an empty directory and proving nothing."""
    assert (APP_DIR / "index.html").is_file()
    assert (APP_DIR / "js" / "api.js").is_file()


def test_the_root_serves_the_app(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_a_named_page_is_served(client: TestClient) -> None:
    assert client.get("/dashboard.html").status_code == 200


def test_a_module_is_served_with_a_javascript_type(client: TestClient) -> None:
    """ES modules are refused by the browser when the type is wrong, which looks like a 404."""
    response = client.get("/js/api.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]


def test_the_api_is_not_shadowed_by_the_mount() -> None:
    """The ordering guarantee. A mount at `/` registered too early would swallow these.

    `/healthz` and a signed-out `POST /v1/drawings` both have an answer only the real route can
    give: the second is `not_signed_in`, which no static file produces. (A `StaticFiles` miss is
    JSON under FastAPI, so a content-type check alone cannot tell the two apart.)
    """
    signed_out = TestClient(
        app_module.create_app(recognizer=lambda: None, session=lambda request: None)
    )
    assert signed_out.get("/healthz").json() == {"status": "ok"}
    refused = signed_out.post("/v1/drawings", params={"child_id": "x"}, json={"image": "data:,"})
    assert refused.status_code == 401
    assert refused.json()["error"] == "not_signed_in"


def test_an_unknown_path_is_not_served_as_the_app(client: TestClient) -> None:
    """`html=True` serves index.html for *directories*, not for every miss.

    A catch-all would turn a typo in an API path into a 200 with an HTML page, which a fetch would
    then try to parse as JSON.
    """
    assert client.get("/not-a-real-page.html").status_code == 404


def test_the_security_headers_are_on_the_app(client: TestClient) -> None:
    response = client.get("/")
    assert response.headers["Content-Security-Policy"] == CSP
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_the_security_headers_are_on_the_api_too(client: TestClient) -> None:
    """A JSON error is as good a place to start a leak as an HTML page."""
    assert client.get("/healthz").headers["Content-Security-Policy"] == CSP


def test_the_security_headers_are_on_refusals_and_misses() -> None:
    """Errors too: a middleware that skipped `status >= 400` passed every other test (review F7).

    401 is the gate, 404 is the static mount, 503 is the route's own "recogniser is off", and
    500 is a writer that raises (the app's own handler answers it, inside the middleware).
    """
    signed_out = TestClient(
        app_module.create_app(recognizer=lambda: None, session=lambda request: None)
    )
    signed_in = TestClient(
        app_module.create_app(recognizer=lambda: None, session=lambda request: SIGNED_IN)
    )
    class Exploding:
        def write(self, request):
            raise RuntimeError("boom")

    failing = TestClient(
        app_module.create_app(
            recognizer=lambda: None,
            session=lambda request: SIGNED_IN,
            dry_run_writer=lambda: Exploding(),
        )
    )
    dry_run = json.loads((ROOT / "tests" / "fixtures" / "smoke_book_request.json").read_text("utf-8"))
    answers = {
        500: failing.post("/v1/books:dryRun", json=dry_run),
        401: signed_out.post("/v1/drawings", params={"child_id": "x"}, json={"image": "data:,"}),
        404: signed_in.get("/nothing-here.html"),
        503: signed_in.post("/v1/drawings", params={"child_id": "x"}, json={"image": "data:,"}),
    }
    for status, answer in answers.items():
        assert answer.status_code == status
        assert answer.headers["Content-Security-Policy"] == CSP, status
        assert answer.headers["X-Content-Type-Options"] == "nosniff", status


def test_api_answers_are_never_cacheable(client: TestClient) -> None:
    """The headers middleware must not turn a route's `no-store` into the static `no-cache`.

    `accounts._private` marks session answers `no-store`; applying the shared headers with
    `update` replaced that on every account route (review of #167, F5). The dry run and a drawing
    describe a child's story or drawing, so they get the same.
    """
    assert client.get("/v1/me").headers["Cache-Control"] == "no-store"
    assert client.post("/v1/books:dryRun", json={}).headers["Cache-Control"] == "no-store"


def test_the_app_is_revalidated_not_stored(client: TestClient) -> None:
    """`no-cache` stays for the files: no build step, so no `max-age` (`_webheaders`)."""
    assert client.get("/").headers["Cache-Control"] == "no-cache"
    assert client.get("/js/api.js").headers["Cache-Control"] == "no-cache"


def test_the_gateway_still_starts_without_the_app_directory() -> None:
    """The API must not depend on the web app being present.

    `tests/` and any image that does not copy `app/` still have to import and serve this module;
    `web_root=None` is that case, and it is what `APP_ROOT` resolves to when the files are absent.
    """
    bare = TestClient(
        app_module.create_app(
            recognizer=lambda: None, session=lambda request: SIGNED_IN, web_root=None
        )
    )
    assert bare.get("/healthz").json() == {"status": "ok"}
    assert bare.get("/").status_code == 404


# --------------------------------------------------------------- where the app is, and what ships


def test_a_named_app_root_is_used_as_it_is(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html>", encoding="utf-8")
    assert app_module.app_root_from({"PRIMER_APP_ROOT": str(tmp_path)}) == tmp_path


def test_a_named_app_root_without_the_app_stops_startup(tmp_path: Path) -> None:
    """Set but wrong must raise: the silent skip is what hid the image serving no app (F2)."""
    with pytest.raises(RuntimeError, match="PRIMER_APP_ROOT"):
        app_module.app_root_from({"PRIMER_APP_ROOT": str(tmp_path)})


def test_without_the_variable_the_source_tree_is_found() -> None:
    assert app_module.app_root_from({}) == APP_DIR


def test_an_installed_module_does_not_guess_a_location(tmp_path: Path) -> None:
    """Reproduces the image: `pip install` puts the module in site-packages, three levels from
    nothing. Without the variable the answer is None, which is exactly why the image sets it."""
    installed = tmp_path / "site-packages" / "primer" / "serving" / "app.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("", encoding="utf-8")
    assert app_module.app_root_from({}, here=installed) is None


def _copied_by(dockerfile: Path, destination_prefix: str) -> set[str]:
    """The `app/` entries a Dockerfile copies, by name (a directory keeps its trailing slash)."""
    continuation = "\\" + "\n"
    text = dockerfile.read_text(encoding="utf-8").replace(continuation, " ")
    names: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] != "COPY":
            continue
        sources = [p for p in parts[1:-1] if not p.startswith("--")]
        if not parts[-1].startswith(destination_prefix):
            continue
        names |= {p.removeprefix("app/") for p in sources}
    return names


def test_the_gateway_image_serves_the_files_the_app_image_serves() -> None:
    """The mount serves everything it is given, so the list is the control (review F10).

    `app/Dockerfile` is the one place that says which files are the web app; the serving image
    must copy that list, not `app/` wholesale (which would publish `Dockerfile`,
    `nginx.conf.template`, `DESIGN.md` and `README.md`).
    """
    serving = _copied_by(ROOT / "infra" / "serving" / "Dockerfile", "./app")
    nginx = _copied_by(APP_DIR / "Dockerfile", "/usr/share/nginx/html")
    assert serving == nginx
    assert {"index.html", "js/", "css/"} <= serving, "the parser found nothing, so equal proves nothing"
    assert "app" not in serving and "." not in serving
    for banned in ("Dockerfile", "nginx.conf.template", "DESIGN.md", "README.md"):
        assert banned not in serving


def test_the_gateway_image_names_where_the_app_is() -> None:
    text = (ROOT / "infra" / "serving" / "Dockerfile").read_text(encoding="utf-8")
    assert "PRIMER_APP_ROOT=/work/app" in text


def test_the_build_context_includes_the_app() -> None:
    """The red `docker-build` of #167: `.dockerignore` excluded `app`, so `COPY app` found nothing."""
    ignored = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert "app" not in ignored and "app/" not in ignored
