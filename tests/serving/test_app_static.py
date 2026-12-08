"""The gateway serves `app/` itself, on one origin, without shadowing the API.

One origin is not a preference. `app/js/api.js` fetches `/v1/...` relative, and the session cookie
is `SameSite=Strict`, so a separately hosted front end would never have its cookie sent and could
not authenticate at all. Serving the files here is what makes the browser's own session the
boundary, which is what lets the Cloud Run service stop being IAM-private.

The risk this file exists for is ordering: a mount at `/` matches anything no earlier route
claimed, so registering it too early silently swallows `/v1/...` and `/healthz`.
"""

from __future__ import annotations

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


def test_the_api_is_not_shadowed_by_the_mount(client: TestClient) -> None:
    """The ordering guarantee. A mount at `/` registered too early would swallow these."""
    assert client.get("/healthz").json() == {"status": "ok"}
    # Reaches the route rather than the static mount: a 404 from StaticFiles would be HTML.
    refused = client.post("/v1/drawings", params={"child_id": "x"}, json={"image": "data:,"})
    assert refused.status_code != 404
    assert refused.headers["content-type"].startswith("application/json")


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
