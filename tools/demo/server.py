"""The demo harness: `app/` served over a mock API and a seeded SQLite database.

**This is not `yip-api`.** The real serving API is S9 / KAN-136 and belongs in
`src/primer/serving/`; this file exists so the product can be walked through before any of it
ships, and it is not deployed anywhere. Routes are named after the brief's section 11 so that
what S9 implements and what the demo answers are the same list, but nothing here is production
code: there is no Firebase Auth, no Firestore, no bucket, no model and no email.

Run it:

    .venv/Scripts/python.exe -m uvicorn tools.demo.server:app --reload --port 8099

`seed.py` fills the database first; `README.md` has the sign-in details.

Three rules from the brief are enforced here rather than merely described, because each is the
kind that is easy to lose:

1. **The gate is an authentication step, not a navigation step.** Every parent action requires an
   unexpired gate session, checked server-side. Hiding `parent.html` would protect a route and
   leave every endpoint behind it open.
2. **Consent is checked before the request body is read.** Buffering a child's drawing and then
   deleting it is still processing it without consent, so the check runs ahead of `await
   request.json()`, not after it.
3. **A refused or failed build never enters review and never sends mail.** Emailing a parent to
   review a safety refusal would be the worst notice this product could send.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from tools.demo import mocks
from tools.demo.store import MAX_REVISIONS, NotAllowed, Store, check_secret, open_store

from primer._webheaders import SECURITY_HEADERS

APP_DIR = Path(__file__).resolve().parents[2] / "app"

#: Which privacy text a parent agreed to. A change forces re-consent (brief section 1).
POLICY_VERSION = "demo-2026-12-05"

#: Brief section 7. Ten minutes, five attempts, five sends an hour.
CODE_TTL_S = 600
CODE_ATTEMPTS = 5
CODE_SENDS = 5

#: How long the fake pipeline pretends to take, as a multiplier. The waiting states are the
#: reason it is not zero by default: a UI whose spinner nobody has watched is a UI whose spinner
#: does not work. Tests set `PRIMER_DEMO_PACE=0` -- they are checking the rules, not the wait.
PACE = float(os.environ.get("PRIMER_DEMO_PACE", "1"))

AUTH_COOKIE = "yip_auth"
GATE_COOKIE = "yip_gate"


app = FastAPI(title="Young Illustrator's Primer — demo harness", docs_url=None, redoc_url=None)

store: Store = open_store()


@app.middleware("http")
async def security_headers(request: Request, call_next: Any) -> Response:
    response = await call_next(request)
    # One source for these, shared with `yip-api`: `connect-src 'self'` is the runtime half of
    # the privacy rule, and a drifted copy stops enforcing it. See `primer._webheaders`.
    response.headers.update(SECURITY_HEADERS)
    return response


def fail(status: int, code: str, message: str) -> JSONResponse:
    """One error shape. `code` is for the UI to switch on; `message` is for a person to read."""
    return JSONResponse({"error": code, "message": message}, status_code=status)


# --- who is asking ---------------------------------------------------------------------------


@app.exception_handler(NotAllowed)
async def not_allowed(request: Request, exc: NotAllowed) -> JSONResponse:
    """A value outside one of `store.py`'s declared sets.

    The sets are the rule and the store is where they are read, so this is the only place that
    has to turn one into an answer. 400 rather than 422: the request was understood and refused.
    """
    return JSONResponse({"error": "bad_value", "message": str(exc)}, status_code=400)


def signed_in(request: Request) -> dict[str, Any] | None:
    sid = request.cookies.get(AUTH_COOKIE)
    if not sid:
        return None
    session = store.auth_session(sid)
    return store.parent(session["uid"]) if session else None


def gate_open(request: Request, uid: str) -> bool:
    """An open gate belongs to one parent.

    This checked only that *a* gate session existed for the cookie, so a second parent
    signed in on the same device -- or anyone who kept the cookie -- passed a gate they
    never opened, and reached every parent endpoint for their own account. Brief section 7
    says the session is "scoped to this `uid`"; this is that scope.
    """
    sid = request.cookies.get(GATE_COOKIE)
    if not sid:
        return False
    session = store.gate_session(sid)
    return bool(session and session["uid"] == uid)


def parent_only(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Signed in, verified, and behind an open gate. Used by every parent endpoint.

    Returned rather than raised so that the caller can run this *before* reading a body.
    """
    parent = signed_in(request)
    if parent is None:
        return None, fail(401, "not_signed_in", "Sign in to continue.")
    if not parent["email_verified_at"]:
        return None, fail(403, "not_verified", "Verify your email address first.")
    if not gate_open(request, parent["uid"]):
        return None, fail(403, "gate_closed", "Enter your password to reach the parent pages.")
    return parent, None


def child_of(parent: dict[str, Any], child_id: str) -> dict[str, Any] | None:
    child = store.child(child_id)
    return child if child and child["uid"] == parent["uid"] else None


# --- accounts --------------------------------------------------------------------------------

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@app.post("/v1/accounts")
async def create_account(request: Request) -> Response:
    body = await request.json()
    email = str(body.get("email", "")).strip()
    password = str(body.get("password", ""))
    if not EMAIL_RE.match(email):
        return fail(400, "bad_email", "That does not look like an email address.")
    if len(password) < 8:
        return fail(400, "weak_password", "Use at least 8 characters.")
    if store.parent_by_email(email):
        # Deliberately the same answer as success. Telling an anonymous caller which addresses
        # already have accounts is the enumeration the brief's per-IP limit exists to stop.
        return JSONResponse({"ok": True, "verification": "code"}, status_code=202)
    uid = store.create_parent(email, password, POLICY_VERSION)
    issue_code(uid)
    # Which instrument this server uses. The real gateway emails a link instead, and the page
    # reads this rather than assuming (`src/primer/serving/accounts.py`).
    return JSONResponse({"ok": True, "verification": "code"}, status_code=202)


def issue_code(uid: str) -> None:
    """Six digits from a cryptographic RNG, hashed at rest, delivered to the demo outbox.

    Never sequential and never derived from the uid or the time. The code reaches the parent
    through `GET /v1/outbox`, which is the demo's whole mail system; it is not printed, because a
    log line carrying an address is the leak this project's privacy lint exists to catch.
    """
    code = f"{secrets.randbelow(1_000_000):06d}"
    store.put_code(uid, code, CODE_TTL_S)
    store.send(
        uid,
        "verification",
        "Your Young Illustrator's Primer code",
        f"Your code is {code}. It works for ten minutes.",
    )


@app.post("/v1/accounts:verify")
async def verify_account(request: Request) -> Response:
    body = await request.json()
    parent = store.parent_by_email(str(body.get("email", "")))
    if parent is None:
        return fail(400, "bad_code", "That code did not work.")
    record = store.verification(parent["uid"])
    if record is None:
        return fail(400, "bad_code", "That code did not work. Ask for a new one.")
    if record["attempts"] >= CODE_ATTEMPTS:
        store.kill_code(parent["uid"])
        return fail(429, "code_dead", "Too many tries. Ask for a new code.")
    from tools.demo.store import is_past

    if is_past(record["expires_at"]):
        store.kill_code(parent["uid"])
        return fail(400, "code_expired", "That code has expired. Ask for a new one.")
    if not check_secret(str(body.get("code", "")), record["code_hash"]):
        store.bump_attempts(parent["uid"])
        return fail(400, "bad_code", "That code did not work.")
    store.mark_verified(parent["uid"])
    return JSONResponse({"ok": True})


@app.post("/v1/accounts:resendCode")
async def resend_code(request: Request) -> Response:
    body = await request.json()
    parent = store.parent_by_email(str(body.get("email", "")))
    if parent is None or parent["email_verified_at"]:
        return JSONResponse({"ok": True})
    record = store.verification(parent["uid"])
    if record and record["sends"] >= CODE_SENDS:
        return fail(429, "too_many_sends", "Too many codes sent. Try again later.")
    issue_code(parent["uid"])
    return JSONResponse({"ok": True})


@app.post("/v1/sessions")
async def sign_in(request: Request) -> Response:
    """Firebase Auth's job in the real thing. Here: check the stand-in hash, set an opaque id."""
    body = await request.json()
    parent = store.parent_by_email(str(body.get("email", "")))
    if parent is None or not check_secret(str(body.get("password", "")), parent["password_hash"]):
        return fail(401, "bad_credentials", "That email and password do not match.")
    sid = store.open_auth_session(parent["uid"])
    verified = bool(parent["email_verified_at"])
    response = JSONResponse({"ok": True, "verified": verified, "email": parent["email"]})
    response.set_cookie(AUTH_COOKIE, sid, httponly=True, samesite="strict", path="/")
    # A fresh sign-in starts behind a closed gate, always. Without this the gate cookie
    # from whoever used the device last survives the sign-in, and on a shared family
    # tablet that is the whole point of the gate undone.
    stale_gate = request.cookies.get(GATE_COOKIE)
    if stale_gate:
        store.close_gate_session(stale_gate)
    response.delete_cookie(GATE_COOKIE, path="/")
    return response


@app.delete("/v1/sessions")
async def sign_out(request: Request) -> Response:
    sid = request.cookies.get(AUTH_COOKIE)
    if sid:
        store.close_auth_session(sid)
    gate_sid = request.cookies.get(GATE_COOKIE)
    if gate_sid:
        store.close_gate_session(gate_sid)
    response = JSONResponse({"ok": True})
    response.delete_cookie(AUTH_COOKIE, path="/")
    response.delete_cookie(GATE_COOKIE, path="/")
    return response


@app.get("/v1/me")
async def me(request: Request) -> Response:
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    return JSONResponse(
        {
            "email": parent["email"],
            "verified": bool(parent["email_verified_at"]),
            "gate_open": gate_open(request, parent["uid"]),
        }
    )


# --- the parent gate -------------------------------------------------------------------------


@app.put("/v1/gate/pin")
async def gate_set_pin(request: Request) -> Response:
    """Set or replace the PIN. Needs the session, never an open gate.

    An open gate could otherwise set the secret that opens it, which would turn fifteen minutes
    of access into permanent access.
    """
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    body = await request.json()
    pin = str(body.get("pin", ""))
    if len(pin) != 4 or not pin.isdigit():
        return fail(400, "bad_pin", "A PIN is four digits.")
    store.set_pin(parent["uid"], pin)
    return Response(status_code=204)


@app.post("/v1/gate:check")
async def gate_check(request: Request) -> Response:
    """A four-digit PIN, as the product owner decided on 2026-12-07.

    Not the account password: a family tablet autofills it, so a saved password plus one tap is a
    button a six-year-old can press, and typing the password in front of a child several times a
    day teaches them the password. Four digits are weak on their own, which is what the backoff
    below is for. `src/primer/serving/gate.py` implements the same rule for the real service.
    """
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    gate = store.gate(parent["uid"]) or {}
    from tools.demo.store import is_past

    if gate.get("locked_until") and not is_past(gate["locked_until"]):
        return fail(429, "gate_locked", "Too many tries. Wait a moment and try again.")
    if not gate.get("pin_hash"):
        # Answered before the body is read: there is nothing to compare against, and a parent
        # who has never set a PIN is not a parent getting it wrong.
        return fail(409, "no_pin", "Set a PIN first.")
    body = await request.json()
    if not check_secret(str(body.get("pin", "")), str(gate["pin_hash"])):
        attempts = store.gate_failed(parent["uid"])
        return fail(401, "bad_pin", f"That is not the PIN. Tries: {attempts}.")
    store.gate_passed(parent["uid"])
    sid, ttl = store.open_gate_session(parent["uid"])
    response = JSONResponse({"ok": True, "expires_in_s": ttl})
    response.set_cookie(GATE_COOKIE, sid, httponly=True, samesite="strict", path="/")
    return response


@app.delete("/v1/gate")
async def gate_close(request: Request) -> Response:
    """Called when a child surface opens. Leaving for a child drops the gate; so does the TTL."""
    sid = request.cookies.get(GATE_COOKIE)
    if sid:
        store.close_gate_session(sid)
    response = JSONResponse({"ok": True})
    response.delete_cookie(GATE_COOKIE, path="/")
    return response


# --- children --------------------------------------------------------------------------------


def child_view(child: dict[str, Any]) -> dict[str, Any]:
    counts = {"approved": 0, "pending": 0, "archived": 0}
    for book in store.books_for(child["child_id"]):
        if book["review_state"] == "approved":
            counts["approved"] += 1
        elif book["review_state"] == "archived":
            counts["archived"] += 1
        elif book["status"] == "ready" or book["review_state"] != "draft":
            counts["pending"] += 1
    return {
        "child_id": child["child_id"],
        "nickname": child["nickname"],
        "avatar": child["avatar"],
        "theme": child["theme"],
        "age": child["age"],
        "age_mode": child["age_mode"],
        "consent_state": child["consent_state"],
        "books": counts,
    }


@app.get("/v1/children")
async def list_children(request: Request) -> Response:
    """Readable without the gate: the child's own library has to find the profile it belongs to.

    Nothing here is a control -- every mutation below requires the gate.
    """
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    return JSONResponse({"children": [child_view(c) for c in store.children(parent["uid"])]})


@app.post("/v1/children")
async def add_child(request: Request) -> Response:
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    body = await request.json()
    age = int(body.get("age") or 5)
    child_id = store.create_child(
        parent["uid"],
        nickname=str(body.get("nickname", "")),
        avatar=str(body.get("avatar") or "otter"),
        theme=str(body.get("theme") or "moonrise"),
        age=age,
        # Derivable from `age`, stored because a parent may override it (brief section 1).
        # Always the built mode. This used to hand `grow_vocabulary` to any child over 6 --
        # a mode `story/interface.py` says is not built and `parent.html` ships disabled, so
        # the profile carried a setting nothing could honour. An older child gets the mode
        # that exists; the age is still stored, and the day the second mode lands it can be
        # offered rather than assumed.
        age_mode=str(body.get("age_mode") or "learn_to_read"),
    )
    return JSONResponse({"child_id": child_id}, status_code=201)


@app.patch("/v1/children/{child_id}")
async def edit_child(child_id: str, request: Request) -> Response:
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    if child_of(parent, child_id) is None:
        return fail(404, "no_child", "No such profile.")
    body = await request.json()
    store.update_child(child_id, **body)
    child = store.child(child_id)
    assert child is not None
    return JSONResponse(child_view(child))


@app.delete("/v1/children/{child_id}")
async def remove_child(child_id: str, request: Request) -> Response:
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    if child_of(parent, child_id) is None:
        return fail(404, "no_child", "No such profile.")
    store.delete_child(child_id)
    return JSONResponse({"ok": True})


@app.post("/v1/children/{child_id}:grantConsent")
async def grant_consent(child_id: str, request: Request) -> Response:
    """The step the owner's flow did not have, added because section 2.4 requires it.

    A one-time code proves that someone controls a mailbox. It does not show they are the child's
    parent, it does not show they are an adult, and it is not consent to anything. So a profile is
    created `pending_consent`, the drawing page is locked until this runs, and the record and the
    flag move together.
    """
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    if child_of(parent, child_id) is None:
        return fail(404, "no_child", "No such profile.")
    body = await request.json()
    scopes = {"core_processing", *[str(s) for s in body.get("scopes", [])]}
    store.record_consent(
        parent["uid"],
        child_id,
        scopes,
        state="granted",
        # The real method is a signed form or a card check. A demo tickbox is neither, and saying
        # so in the record is better than a record that claims more than happened.
        method="demo_checkbox_not_verifiable",
        policy_version=POLICY_VERSION,
    )
    return JSONResponse({"ok": True, "consent_state": "active"})


@app.post("/v1/children/{child_id}:withdrawConsent")
async def withdraw_consent(child_id: str, request: Request) -> Response:
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    if child_of(parent, child_id) is None:
        return fail(404, "no_child", "No such profile.")
    store.record_consent(
        parent["uid"],
        child_id,
        ["core_processing"],
        state="withdrawn",
        method="parent_request",
        policy_version=POLICY_VERSION,
    )
    # Withdrawal never silently keeps working on "data we already have": the drawings go now,
    # each one ledgered so those bytes are excluded from any future dataset version, and the
    # books are orphaned rather than destroyed (the brief's Option C). This is what the
    # consent screen's "you can take that back, and it takes the drawings with it" means.
    store.delete_drawings_of(child_id, "consent_withdrawn")
    return JSONResponse({"ok": True, "consent_state": "withdrawn"})


@app.get("/v1/children/{child_id}/settings")
async def read_settings(child_id: str, request: Request) -> Response:
    """Behind the gate, because `avoid` is in it.

    "No stories about hospitals" is a parent's free text and can be about the child, which is why
    the brief treats `avoid` as child data. A child surface has no reason to read any of this --
    `POST /v1/books` reads the settings server-side.
    """
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    if child_of(parent, child_id) is None:
        return fail(404, "no_child", "No such profile.")
    return JSONResponse(store.settings(child_id))


@app.put("/v1/children/{child_id}/settings")
async def write_settings(child_id: str, request: Request) -> Response:
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    if child_of(parent, child_id) is None:
        return fail(404, "no_child", "No such profile.")
    store.save_settings(child_id, await request.json())
    return JSONResponse(store.settings(child_id))


# --- the child's surfaces --------------------------------------------------------------------


def library_entry(book: dict[str, Any]) -> dict[str, Any]:
    """What the shelf renders.

    A pending entry carries no title and no thumbnail -- only the child's own drawing -- because
    the whole point of the gate is that unreviewed generated text does not reach a child. The
    brief calls this Option K's pending tile and notes `api.js` has no fixture for it.
    """
    pending = book["review_state"] in ("draft", "awaiting_review", "changes_requested")
    return {
        "book_id": book["book_id"],
        "review_state": book["review_state"],
        "status": book["status"],
        "title": None if pending else book["title"],
        "thumb_ref": None if pending else _object_url(book["thumb_object"]),
        "drawing_ref": _object_url(_drawing_object(book["drawing_id"])),
        "approved_at": book["approved_at"],
        "page_count": 0 if pending else book["page_count"],
        "rating": book["rating"],
    }


def _drawing_object(drawing_id: str | None) -> str | None:
    if not drawing_id:
        return None
    drawing = store.drawing(drawing_id)
    return drawing["image_object"] if drawing else None


def _object_url(name: str | None) -> str | None:
    return f"/v1/objects/{name}" if name else None


@app.get("/v1/children/{child_id}/books")
async def library(child_id: str, request: Request) -> Response:
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    child = child_of(parent, child_id)
    if child is None:
        return fail(404, "no_child", "No such profile.")
    # Archived books are off the shelf. Everything else stays, including a refused build: it
    # carries `status` so the tile resolves immediately to the calm screen rather than waiting
    # forever, which is the rule `kids-ux` already asks for on the refusal screen.
    #
    # `?all=1` is the parent's view of the same shelf, archived books included, and it is behind
    # the gate: a child's surface must not be able to ask for what a parent took off the shelf.
    if request.query_params.get("all") == "1":
        if not gate_open(request, parent["uid"]):
            return fail(403, "gate_closed", "Enter your password to reach the parent pages.")
        books = store.books_for(child_id)
    else:
        # The child's shelf. Brief section 7 says the gate is dropped the moment a child surface
        # opens, and that was a `DELETE /v1/gate` from the browser whose failure was swallowed --
        # so one failed request left the gate open on the tablet now in a child's hands, and
        # `GET /v1/books/{id}` would then serve a book nobody had approved. Closing it here makes
        # it a property of loading the shelf rather than of a call that may not arrive.
        gate_sid = request.cookies.get(GATE_COOKIE)
        if gate_sid:
            store.close_gate_session(gate_sid)
        books = store.books_for(
            child_id, states=["approved", "draft", "awaiting_review", "changes_requested"]
        )
    response = JSONResponse(
        {"child": child_view(child), "books": [library_entry(b) for b in books]}
    )
    if request.query_params.get("all") != "1":
        response.delete_cookie(GATE_COOKIE, path="/")
    return response


@app.get("/v1/books/{book_id}")
async def read_book(book_id: str, request: Request) -> Response:
    """The `Book` shape `api.js` already mirrors, plus the two axes the reader polls.

    **An approved book is readable signed in; anything else needs the gate.** The child's surface
    is handed `book_id`s for its pending tiles, so without this the only thing keeping unreviewed
    generated text away from a child is a check in the client -- which is the "gate protects a
    route, not an endpoint" failure the brief's section 7 is about. The parent's own feedback is
    stripped on the same test: it is their free text about their child's story, not the child's
    to read.
    """
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    book = store.book(book_id)
    if book is None or child_of(parent, book["child_id"]) is None:
        return fail(404, "no_book", "No such book.")
    behind_the_gate = gate_open(request, parent["uid"])
    if book["review_state"] != "approved" and not behind_the_gate:
        return fail(403, "gate_closed", "A grown-up is still reading this one.")
    view = book_view(book)
    if not behind_the_gate:
        view["feedback"] = None
    return JSONResponse(view)


def book_view(book: dict[str, Any]) -> dict[str, Any]:
    return {
        "book_id": book["book_id"],
        "status": book["status"],
        "review_state": book["review_state"],
        "revision": book["revision"],
        "revisions_left": max(0, MAX_REVISIONS - book["revision"]),
        "subject": book["subject"],
        "description": book["description"],
        "story": {"title": book["title"], "pages": [p["text"] for p in book["pages"]]},
        "illustrations": [
            {
                "page_index": p["idx"],
                "image_ref": _object_url(p["illustration_object"]),
                "alt_text": p["alt_text"],
                "conditioned_on_sketch": bool(p["conditioned_on_sketch"]),
            }
            for p in book["pages"]
            if p["illustration_object"]
        ],
        # Stage 7 has no owner (KAN-43), so there is no narration to serve. The reader falls back
        # to the browser's own local voice, which never leaves the device.
        "narration": [],
        "reading_level": book["reading_level"],
        "consistency": book["consistency"],
        "safety": book["safety"],
        "rating": book["rating"],
        "feedback": book["feedback"],
        "drawing_ref": _object_url(_drawing_object(book["drawing_id"])),
        "created_at": book["created_at"],
        "approved_at": book["approved_at"],
    }


@app.post("/v1/drawings")
async def analyse(request: Request) -> Response:
    """The consent gate, in the one place it has to be: ahead of the body.

    `child_id` arrives as a query parameter precisely so this check can run before a single byte
    of the drawing is read. Reading the body first and refusing afterwards would already have
    processed a child's drawing without consent, which is the thing being refused.
    """
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    child_id = request.query_params.get("child_id", "")
    child = child_of(parent, child_id)
    if child is None:
        return fail(404, "no_child", "No such profile.")
    if child["consent_state"] != "active":
        return fail(403, "no_consent", "A grown-up has not finished setting this up yet.")

    body = await request.json()
    png = _decode_png(str(body.get("image", "")))
    if png is None:
        return fail(400, "bad_image", "That drawing did not arrive properly.")
    analysis = mocks.recognise(png)
    object_name = store.put_object("drawings", "image/png", png)
    drawing_id = store.create_drawing(child_id, object_name, png, analysis)
    # The recogniser is fast, but it is not instant. `asyncio.sleep`, not `time.sleep`:
    # this is an async handler, and blocking here would stall every other request --
    # including the library polling that is waiting for a build to finish.
    await asyncio.sleep(0.6 * PACE)
    return JSONResponse({"drawing_id": drawing_id, **analysis})


def _decode_png(data_url: str) -> bytes | None:
    if "," not in data_url:
        return None
    try:
        return base64.b64decode(data_url.split(",", 1)[1])
    except (ValueError, TypeError):
        return None


@app.post("/v1/books")
async def start_book(request: Request) -> Response:
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    child_id = request.query_params.get("child_id", "")
    child = child_of(parent, child_id)
    if child is None:
        return fail(404, "no_child", "No such profile.")
    if child["consent_state"] != "active":
        return fail(403, "no_consent", "A grown-up has not finished setting this up yet.")

    body = await request.json()
    settings = store.settings(child_id)
    # What was asked for, so the dashboard can show it and a rebuild can reproduce it. No theme:
    # the theme dresses the screens and never reaches the writer.
    snapshot = {
        "subject": str(body.get("subject") or "friend"),
        # Named after the drawing, not after the child: the nickname never leaves the profile
        # document, and wiring the two together for convenience is the thing the brief forbids.
        "character_name": str(
            body.get("character_name") or mocks.name_for(str(body.get("drawing_id") or child_id))
        ),
        "age_mode": child["age_mode"],
        "pages": int(body.get("pages") or settings["pages"]),
        "target_words": settings["target_words"],
        "avoid": settings["avoid"],
    }
    drawing_id = str(body.get("drawing_id") or "") or None
    if drawing_id is not None:
        # Unchecked, a book for child C could be built on child B's drawing: C's shelf
        # would then serve B's picture, and deleting C's book would delete B's drawing.
        drawing = store.drawing(drawing_id)
        if drawing is None or drawing["child_id"] != child_id:
            return fail(404, "no_drawing", "That drawing is not this child's.")
    book_id = store.create_book(child_id, drawing_id, snapshot)
    threading.Thread(target=build, args=(book_id, parent["uid"]), daemon=True).start()
    return JSONResponse({"book_id": book_id}, status_code=202)


def build(book_id: str, uid: str) -> None:
    """The pipeline, compressed.

    Real numbers, for scale: the illustrator measures 39-44 s a page, so six pages is four-plus
    minutes. Seconds here, and never zero -- a UI whose waiting state nobody has watched is a UI
    whose waiting state does not work.
    """
    book = store.book(book_id)
    if book is None:
        return
    snapshot = book["request_snapshot"]
    drawing = store.drawing(book["drawing_id"]) if book["drawing_id"] else None
    time.sleep(1.4 * PACE)

    verdict = mocks.safety_verdict(
        label=snapshot["subject"],
        name=snapshot["character_name"],
        avoid=snapshot.get("avoid", []),
    )
    if verdict["flagged"]:
        # The verdict only. No pages are written, so there is no refused text anywhere to read
        # later, and no mail is sent: see the module docstring, rule 3.
        store.finish_book(
            book_id,
            status="refused",
            title="",
            pages=[],
            subject={"label": snapshot["subject"]},
            description=(drawing["analysis"]["description"] if drawing else ""),
            safety=verdict,
            reading_level=0.0,
            consistency=0.0,
            model_versions=mocks.MODEL_VERSIONS,
            thumb_object=None,
        )
        return

    story = mocks.write_story(
        label=snapshot["subject"],
        name=snapshot["character_name"],
        age_mode=snapshot["age_mode"],
        pages=snapshot["pages"],
        target_words=snapshot.get("target_words", []),
        feedback=book["feedback"],
        seed=book_id,
    )

    png = b""
    if drawing:
        obj = store.object(drawing["image_object"])
        png = obj["bytes"] if obj else b""

    # Pages carry no illustration, and that is the honest answer rather than a gap: stage 5 is
    # not deployed, so there is nothing to serve. `api.js` already documents the consequence --
    # the reader falls back to the child's own drawing, staged by `scenes.js`, and says so. A
    # mock page image here would make the reader look finished while hiding that it is not.
    #
    # The cover is the exception, because the shelf needs a tile to show, and a tile made from
    # the child's own lines is a true picture of what they made.
    pages: list[dict[str, Any]] = [
        {"index": index, "text": text, "illustration_object": None, "alt_text": ""}
        for index, text in enumerate(story["pages"])
    ]
    thumb: str | None = None
    if png:
        svg, _ = mocks.illustrate(drawing_png=png, page_index=0, text=story["pages"][0])
        thumb = store.put_object("thumbs", "image/svg+xml", svg.encode())
    time.sleep(0.5 * PACE * len(pages))

    store.finish_book(
        book_id,
        status="ready",
        title=story["title"],
        pages=pages,
        subject=(
            drawing["analysis"]["characters"][0]
            if drawing and drawing["analysis"]["characters"]
            else {"label": snapshot["subject"]}
        ),
        description=(drawing["analysis"]["description"] if drawing else ""),
        safety={"flagged": False, "reasons": []},
        reading_level=1.4 if snapshot["age_mode"] == "learn_to_read" else 2.6,
        consistency=0.0,  # `Illustrator.consistency()` raises on main; 0.0 is the honest number
        model_versions=mocks.MODEL_VERSIONS,
        thumb_object=thumb,
    )
    notify(uid)


def notify(uid: str) -> None:
    """One message: a story is ready, and a link to the dashboard.

    No nickname, no character name, no title, no thumbnail, no book id in the URL, no tracking. A
    sent email is permanently outside every deletion this product can perform, so the only safe
    email is one that says nothing. The dashboard requires sign-in, which is where the content
    stays.
    """
    store.send(
        uid,
        "review",
        "Something is ready for you to read",
        "A story is waiting for you to read before it goes on the shelf.\n\n"
        "Open the dashboard: /parent.html",
    )


# --- the review gate -------------------------------------------------------------------------


@app.get("/v1/reviews")
async def reviews(request: Request) -> Response:
    parent, refusal = parent_only(request)
    if refusal is not None:
        return refusal
    assert parent is not None
    items = []
    for book in store.reviews_for(parent["uid"]):
        child = store.child(book["child_id"])
        view = book_view(book)
        view["child"] = {
            "child_id": book["child_id"],
            "nickname": child["nickname"] if child else "",
            "avatar": child["avatar"] if child else "otter",
        }
        items.append(view)
    return JSONResponse({"reviews": items})


def _owned_book(request: Request, book_id: str) -> tuple[dict[str, Any] | None, Response | None]:
    parent, refusal = parent_only(request)
    if refusal is not None:
        return None, refusal
    assert parent is not None
    book = store.book(book_id)
    if book is None or child_of(parent, book["child_id"]) is None:
        return None, fail(404, "no_book", "No such book.")
    return book, None


@app.post("/v1/books/{book_id}:approve")
async def approve(book_id: str, request: Request) -> Response:
    book, refusal = _owned_book(request, book_id)
    if refusal is not None:
        return refusal
    assert book is not None
    if book["status"] != "ready":
        return fail(409, "not_ready", "This story is not finished yet.")
    store.approve_book(book_id)
    return JSONResponse({"ok": True, "review_state": "approved"})


@app.post("/v1/books/{book_id}:requestChanges")
async def request_changes(book_id: str, request: Request) -> Response:
    book, refusal = _owned_book(request, book_id)
    if refusal is not None:
        return refusal
    assert book is not None
    # The same rule `finish_book` keeps on the other axis: a refused or failed build never
    # enters review, so there is nothing to ask changes to. Without this, `:requestChanges`
    # moved a refused book to `changes_requested` and started the build thread again.
    if book["status"] != "ready" or book["review_state"] not in (
        "awaiting_review",
        "changes_requested",
    ):
        return fail(409, "not_in_review", "This story is not waiting for you.")
    if book["revision"] >= MAX_REVISIONS:
        # The cap is the point: three rounds, then "start again" rather than an endless loop the
        # child is waiting at the end of.
        return fail(409, "revision_cap", "Three rounds is the limit. Start again instead.")
    body = await request.json()
    feedback = str(body.get("feedback", "")).strip()
    if not feedback:
        return fail(400, "no_feedback", "Say what you would like changed.")
    store.request_changes(book_id, feedback)
    child = store.child(book["child_id"])
    threading.Thread(
        target=build, args=(book_id, child["uid"] if child else ""), daemon=True
    ).start()
    return JSONResponse({"ok": True, "review_state": "changes_requested"})


@app.post("/v1/books/{book_id}:archive")
async def archive(book_id: str, request: Request) -> Response:
    book, refusal = _owned_book(request, book_id)
    if refusal is not None:
        return refusal
    assert book is not None
    if book["review_state"] != "approved":
        return fail(409, "not_approved", "Only a book on the shelf can be archived.")
    store.archive_book(book_id, True)
    return JSONResponse({"ok": True, "review_state": "archived"})


@app.post("/v1/books/{book_id}:unarchive")
async def unarchive(book_id: str, request: Request) -> Response:
    _, refusal = _owned_book(request, book_id)
    if refusal is not None:
        return refusal
    store.archive_book(book_id, False)
    return JSONResponse({"ok": True, "review_state": "approved"})


@app.put("/v1/books/{book_id}/rating")
async def rate(book_id: str, request: Request) -> Response:
    _, refusal = _owned_book(request, book_id)
    if refusal is not None:
        return refusal
    body = await request.json()
    rating = body.get("rating")
    if rating is not None and not (1 <= int(rating) <= 5):
        return fail(400, "bad_rating", "A rating is one to five stars.")
    store.rate_book(book_id, None if rating is None else int(rating))
    return JSONResponse({"ok": True, "rating": rating})


@app.delete("/v1/books/{book_id}")
async def remove_book(book_id: str, request: Request) -> Response:
    _, refusal = _owned_book(request, book_id)
    if refusal is not None:
        return refusal
    # `delete_book` ledgers the drawing, deletes every object the book points at, and takes the
    # drawing with it -- which is what the parent's confirmation says will happen.
    store.delete_book(book_id)
    return JSONResponse({"ok": True})


# --- objects, the dev surface, and the demo's own mailbox -------------------------------------


@app.get("/v1/objects/{prefix}/{name}")
async def read_object(prefix: str, name: str, request: Request) -> Response:
    """Stands in for a signed URL.

    Sign-in is required, which is the property that matters: a book's pages are not world
    readable. It is *not* the real control -- a signed URL is scoped and expires, and this is
    neither.
    """
    if signed_in(request) is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    obj = store.object(f"{prefix}/{name}")
    if obj is None:
        return fail(404, "no_object", "Not found.")
    return Response(content=obj["bytes"], media_type=obj["media_type"])


@app.get("/v1/stages")
async def stages() -> Response:
    """The developer surface's numbers. Still the fixture: these are measured, not invented."""
    return JSONResponse(json.loads((APP_DIR / "fixtures" / "stages.json").read_text("utf-8")))


@app.get("/v1/outbox")
async def outbox(request: Request) -> Response:
    """The demo's entire mail system, and a check on it.

    Every message the product would have sent is readable here, which makes the rule that the
    review email says nothing -- no nickname, no title, no book id -- something a reviewer can
    verify by looking rather than by trusting this file.
    """
    parent = signed_in(request)
    if parent is None:
        return fail(401, "not_signed_in", "Sign in to continue.")
    return JSONResponse({"mail": store.mail_for(parent["uid"])})


@app.get("/healthz")
async def healthz() -> Response:
    return Response("ok", media_type="text/plain")


# --- the static app --------------------------------------------------------------------------
#
# Mounted last so that every /v1 route above wins. In production nginx serves these files and
# this process does not exist.


@app.get("/")
async def root() -> Response:
    return FileResponse(APP_DIR / "account.html")


app.mount("/", StaticFiles(directory=APP_DIR, html=True), name="app")
