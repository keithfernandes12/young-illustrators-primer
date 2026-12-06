"""IAM-authenticated page client for the gateway; generation is one page per call.

The gateway stores image_ref and serves image bytes through its own authenticated media route.
A gs:// reference is never placed in the browser's img.src. Book scheduling is owned by serving.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from primer.drawing.interface import Character
from primer.illustration.interface import Illustration


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def authenticated_transport(request: Request, *, timeout: int):
    """A redirect must not forward an identity token to another origin."""
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


def identity_token(audience: str) -> str:
    from google.auth.transport.requests import Request as AuthRequest
    from google.oauth2.id_token import fetch_id_token

    return str(fetch_id_token(AuthRequest(), audience))


def _origin(value: str, label: str) -> str:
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


class PageClient:
    """Call an explicitly configured private worker. Token and transport are injectable for tests."""

    def __init__(
        self,
        url: str,
        config_sha256: str,
        *,
        token: Callable[[str], str] = identity_token,
        transport: Callable[..., Any] = authenticated_transport,
        timeout: int = 300,
        audience: str | None = None,
    ) -> None:
        self.url = _origin(url, "worker URL")
        # A tag changes the request URL, not Cloud Run's canonical token audience.
        self.audience = self.url if audience is None else _origin(audience, "token audience")
        self.config_sha256 = config_sha256
        self.token = token
        self.transport = transport
        if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 900:
            raise ValueError("worker timeout must be an integer from 1 to 900 seconds")
        self.timeout = timeout

    def illustrate(
        self, page_index: int, page_text: str, style: str, *, drawing_ref: str, subject: str | None = None
    ) -> Illustration:
        payload = {
            "page_index": page_index,
            "page_text": page_text,
            "style": style,
            "drawing_ref": drawing_ref,
            "subject": subject,
        }
        request = Request(
            self.url + "/v1/pages:illustrate",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": "Bearer " + self.token(self.audience),
                "Content-Type": "application/json",
            },
        )
        with self.transport(request, timeout=self.timeout) as response:
            result = json.load(response)
        if result.get("model", {}).get("config_sha256") != self.config_sha256:
            raise ValueError("worker returned a different model version")
        page = result["illustration"]
        uri = urlparse(page.get("image_ref", ""))
        if uri.scheme != "gs" or not uri.netloc or not uri.path.strip("/"):
            raise ValueError("worker returned an invalid stored-page reference")
        if page.get("page_index") != page_index or page.get("conditioned_on_sketch") is not True:
            raise ValueError("worker returned an unconditioned or mismatched page")
        return Illustration(**page)


class RemoteIllustrator:
    """The Illustrator contract for an asynchronous book consumer calling the GPU worker.

    Uploads are durable before generation. Only their gs:// handles cross the HTTP boundary;
    in-memory sketch bytes and character embeddings never enter the page request. The pretrained
    worker conditions structure, not IP-Adapter identity. Scoring the whole book is a separate,
    required callback, normally the Stage 6-enabled ``IllustratorModel.consistency``. It owns
    reference approval, weight loading and the single monitoring record; this adapter adds none.
    """

    def __init__(
        self,
        client: PageClient,
        *,
        consistency: Callable[[list[Illustration], tuple[Character, ...]], float],
    ) -> None:
        self.client = client
        self._consistency = consistency

    def illustrate(
        self,
        page_index: int,
        page_text: str,
        style: str,
        subject: str | None = None,
        drawing_ref: str | None = None,
        sketch: bytes | None = None,
        characters: tuple[Character, ...] = (),
    ) -> Illustration:
        ref = urlparse(drawing_ref or "")
        if ref.scheme != "gs" or not ref.netloc or not ref.path.strip("/") or ref.query or ref.fragment:
            raise ValueError("remote illustration requires a durable gs:// drawing reference")
        return self.client.illustrate(
            page_index, page_text, style, subject=subject, drawing_ref=drawing_ref or ""
        )

    def consistency(self, illustrations: list[Illustration], characters: tuple[Character, ...] = ()) -> float:
        return self._consistency(illustrations, characters)
