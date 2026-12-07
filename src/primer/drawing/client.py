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
from urllib.request import Request

from primer.drawing.interface import DrawingAnalysis
from primer.drawing.wire import from_wire
from primer.drawing.worker import ROUTE_ANALYSE

# `_origin` is private to illustration's client, but it is the one HTTPS-origin check the two clients
# share; this module already imports that client's token and transport. Imported rather than copied,
# so the two cannot drift (review of #134, F6). Making it public is the illustration owner's change.
from primer.illustration.client import _origin as https_origin
from primer.illustration.client import authenticated_transport, identity_token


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
        # A malformed answer is a ValueError, like every other refusal here, so a caller catches one
        # type: not a KeyError for a missing field, nor an AttributeError for a non-object body.
        try:
            analysis = result["analysis"]
            model = result.get("model") or {}
            named = model.get("model")
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("the drawing worker's answer is not an analysis") from error
        if self.expected_model is not None and named != self.expected_model:
            raise ValueError("the drawing worker answered with a different model")
        self.last_model = model
        return from_wire(analysis)
