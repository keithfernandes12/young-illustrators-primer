"""Calling a private Cloud Run worker: the token, the transport, and what counts as an origin.

One module for every area, for the reason `primer/_git.py` gives about commits. The illustration
client settled this when it reached the first private worker, the drawing client then imported
`_origin` **from illustration by its private name** — a leading underscore reached across an area
boundary — and the #134 review found that before a third copy appeared. This is the third caller
arriving, so the helpers move here rather than being copied again.

Three rules live in these few lines, and each is here because the alternative is a credential leak:

* **A fresh identity token per call, for the service's canonical audience.** Cloud Run mints the
  token for an audience, and a tagged revision URL is not that audience — a token minted for the
  tag is refused by the service, and worse, a token minted for the wrong origin is a token sent
  somewhere it was not meant for.
* **Redirects are refused.** `urllib` follows a 302 by default and re-sends the `Authorization`
  header to wherever it points. A worker that is compromised, misconfigured or merely behind a
  proxy could hand our identity token to another origin by answering with a redirect.
* **A worker URL is a bare HTTPS origin.** No path, no query, no fragment, no credentials in the
  URL. A path would make the audience ambiguous; userinfo in a URL is a credential in a config
  file.

This module imports no model area and nothing outside the standard library at import time, so any
area can use it without a cycle. `google.auth` is imported inside `identity_token`, because the
test suite must not need it and a gateway that never calls a worker should not pay for it.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    """Answer a redirect with None, which makes `urllib` raise rather than follow it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def authenticated_transport(request: Request, *, timeout: int) -> Any:
    """Send `request`, and never follow a redirect: it would forward the token to another origin."""
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


def identity_token(audience: str) -> str:
    """A Google-signed identity token for `audience`, from the ambient service account.

    Imported here rather than at module level so that importing this module costs nothing and the
    test suite does not need `google.auth` installed to read the rules above.
    """
    from google.auth.transport.requests import Request as AuthRequest
    from google.oauth2.id_token import fetch_id_token

    return str(fetch_id_token(AuthRequest(), audience))


def https_origin(value: str, label: str) -> str:
    """`value` as a bare HTTPS origin, or a `ValueError` naming what was wrong.

    `label` is the caller's word for the thing — "worker URL", "token audience" — so the message
    says which of the two was malformed rather than making the reader guess.
    """
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise ValueError(f"{label} must be an HTTPS origin")
    return value.rstrip("/")
