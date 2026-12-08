"""The security headers are one rule, served by three things, and must not drift again.

`primer._webheaders` is the source. `tools/demo/server.py` imports it. `app/nginx.conf.template`
is a separate copy because it is nginx configuration rather than Python, so it is pinned here --
the same arrangement as the tokeniser copies in `primer.data.text`, `primer.story.levels` and
`primer.safety.policy`.

These had already drifted when the module was written: the nginx template carried
`interest-cohort=()` and the demo server did not. That is the failure this file exists to catch,
and it is not cosmetic -- `connect-src 'self'` is what stops a child's drawing reaching a third
party from the browser.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from primer._webheaders import CACHE_CONTROL, CSP, PERMISSIONS_POLICY, SECURITY_HEADERS

ROOT = Path(__file__).resolve().parents[2]
NGINX = ROOT / "app" / "nginx.conf.template"


@pytest.fixture(scope="module")
def nginx_conf() -> str:
    return NGINX.read_text(encoding="utf-8")


def _add_header(conf: str, name: str) -> str:
    """The value nginx sends for `name`, with its quoting and line folding removed."""
    match = re.search(rf'add_header\s+{re.escape(name)}\s+"(.*?)"\s*always;', conf, re.DOTALL)
    assert match, f"{name} is not set in {NGINX.name}"
    return " ".join(match.group(1).split())


def test_the_nginx_csp_matches_the_module(nginx_conf: str) -> None:
    """The one that matters most: `connect-src 'self'` is the privacy rule at runtime."""
    assert _add_header(nginx_conf, "Content-Security-Policy") == CSP


def test_the_nginx_permissions_policy_matches_the_module(nginx_conf: str) -> None:
    """This is the pair that had actually drifted, in this direction: nginx was stricter."""
    assert _add_header(nginx_conf, "Permissions-Policy") == PERMISSIONS_POLICY


@pytest.mark.parametrize("name", ["X-Content-Type-Options", "Referrer-Policy"])
def test_the_simple_nginx_headers_match_the_module(nginx_conf: str, name: str) -> None:
    assert _add_header(nginx_conf, name) == SECURITY_HEADERS[name]


def test_the_nginx_cache_rule_means_what_cache_control_means(nginx_conf: str) -> None:
    """`expires -1` is nginx's spelling of `Cache-Control: no-cache`.

    Checked as the spelling rather than the string, because the template explains at length why it
    uses `expires` instead of `add_header`: an `add_header` inside a location discards every header
    inherited from the server block, which would silently drop the CSP from exactly the HTML
    responses that need it.
    """
    assert re.search(r"^\s*expires\s+-1;", nginx_conf, re.MULTILINE), "expected `expires -1;`"
    assert CACHE_CONTROL == "no-cache"


def test_the_demo_harness_uses_the_shared_headers() -> None:
    """It must not keep a fourth copy; it imports the module."""
    source = (ROOT / "tools" / "demo" / "server.py").read_text(encoding="utf-8")
    assert "from primer._webheaders import" in source
    assert "default-src 'self'" not in source, "the demo harness has its own CSP copy again"


def test_every_header_has_a_value() -> None:
    """A header set to an empty string is worse than one that is absent: it looks applied."""
    assert set(SECURITY_HEADERS) == {
        "Content-Security-Policy",
        "X-Content-Type-Options",
        "Referrer-Policy",
        "Permissions-Policy",
        "Cache-Control",
    }
    assert all(value.strip() for value in SECURITY_HEADERS.values())
