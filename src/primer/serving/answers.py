"""The error shape every route here answers with, in one place.

`app.py` and `accounts.py` both need it, and `app.py` imports `accounts`, so it cannot live in
either without the other importing backwards. It has no state and no imports beyond the response
class, which is why it is a module of its own and not a base class.
"""

from __future__ import annotations

from fastapi.responses import JSONResponse


def fail(status: int, error: str, message: str) -> JSONResponse:
    """The error shape `app/js/api.js` reads: ``{error, message}`` plus the status."""
    return JSONResponse({"error": error, "message": message}, status_code=status)
