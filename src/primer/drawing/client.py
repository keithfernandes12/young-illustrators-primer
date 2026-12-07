"""`RemoteRecognizer`: the `DrawingRecognizer` that calls the drawing worker over HTTPS (S6m).

`build_book` takes any `DrawingRecognizer`, so ``yip-api`` swaps the in-process model for this
without changing the book code. Each call sends the drawing's bytes as the request body (never in a
URL) with an identity token for the worker's audience, and refuses redirects, so a token is never
forwarded to another origin. The identity-token and no-redirect transport are the illustration
client's (`primer.illustration.client`), reused rather than copied.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request

from primer.drawing.interface import DrawingAnalysis
from primer.drawing.wire import from_wire
from primer.drawing.worker import ROUTE_ANALYSE
from primer.illustration.client import authenticated_transport, identity_token


def https_origin(value: str, label: str) -> str:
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


class RemoteRecognizer:
    """Call the private drawing worker. Token and transport are injectable for tests."""

    def __init__(
        self,
        url: str,
        *,
        audience: str | None = None,
        token: Callable[[str], str] = identity_token,
        transport: Callable[..., Any] = authenticated_transport,
        timeout: int = 120,
        expected_model: str | None = None,
    ) -> None:
        self.url = https_origin(url, "worker URL")
        self.audience = self.url if audience is None else https_origin(audience, "token audience")
        self.token = token
        self.transport = transport
        if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 900:
            raise ValueError("worker timeout must be an integer from 1 to 900 seconds")
        self.timeout = timeout
        #: When set, a response from any other model is refused: a pinned deployment notices drift.
        self.expected_model = expected_model
        #: The model that answered the last call, for the caller to record with the book.
        self.last_model: dict[str, Any] | None = None

    def analyse(self, image: bytes) -> DrawingAnalysis:
        if not image:
            raise ValueError("analyse needs the drawing's bytes; got none")
        request = Request(
            self.url + ROUTE_ANALYSE,
            data=image,
            headers={
                "Authorization": "Bearer " + self.token(self.audience),
                "Content-Type": "application/octet-stream",
            },
        )
        with self.transport(request, timeout=self.timeout) as response:
            result = json.load(response)
        model = result.get("model") or {}
        if self.expected_model is not None and model.get("model") != self.expected_model:
            raise ValueError("the drawing worker answered with a different model")
        self.last_model = model
        return from_wire(result["analysis"])
