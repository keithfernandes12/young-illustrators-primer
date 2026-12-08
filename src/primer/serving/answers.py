"""The error shape every route here answers with, in one place.

`app.py` and `accounts.py` both need it, and `app.py` imports `accounts`, so it cannot live in
either without the other importing backwards. It has no state and no imports beyond the response
class, which is why it is a module of its own and not a base class.
"""

from __future__ import annotations

from typing import TypeVar

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


def fail(status: int, error: str, message: str) -> JSONResponse:
    """The error shape `app/js/api.js` reads: ``{error, message}`` plus the status."""
    return JSONResponse({"error": error, "message": message}, status_code=status)


async def read_json(
    request: Request, model: type[M], *, refusal: tuple[str, str]
) -> M | JSONResponse:
    """The request's body as `model`, or the refusal to send.

    Only `application/json` is read. A cross-origin HTML form can post `text/plain` without a
    preflight, and a cookie set in answer would sign the victim's browser in as the attacker;
    refusing every other type forces a preflight, which this app does not answer.

    The body is parsed *inside* the `try`: malformed JSON and bytes that are not UTF-8 are a
    client's mistake and answer 400, not a 500. Pydantic's report is deliberately not shown: it
    quotes the input, and the input here is a password or a PIN. `refusal` is the `(error,
    message)` the caller wants said.
    """
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media != "application/json":
        return fail(415, "bad_type", "Send application/json.")
    try:
        return model.model_validate_json(await request.body())
    except ValidationError:
        return fail(400, *refusal)
