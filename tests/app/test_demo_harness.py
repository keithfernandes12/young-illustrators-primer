"""The three rules `tools/demo/README.md` calls enforced, enforced.

The demo is throwaway code and these tests are not. What they pin is not the harness -- it is the
set of claims the harness is used to make while showing the product to somebody: that the parent
gate is a real check, that nothing is processed before consent, and that a refusal never reaches
a parent's inbox. Each of those is easy to break with a one-line change and impossible to notice
by clicking, because the broken version looks exactly the same.

The deletion tests are here for the same reason. `objects` stands in for a bucket and has no
foreign key, so a row cascade leaves the pictures behind and the UI cannot tell.
"""

from __future__ import annotations

import base64
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from primer.serving.sessions import digest

REPO_ROOT = Path(__file__).resolve().parents[2]

fastapi = pytest.importorskip("fastapi", reason="the demo harness needs the `demo` extra")
from fastapi.testclient import TestClient  # noqa: E402

EMAIL = "someone@example.invalid"
PASSWORD = "a-test-password"
PIN = "2468"

PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00"
    b"IEND\xaeB`\x82"
)
IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgAAAAAgAB"
    "eiG8MwAAAABJRU5ErkJggg=="
)

#: The drawing as the store holds it, and as anything derived from it would hold it.
#: Both forms matter: `drawings` keeps the decoded bytes, while the demo's cover inlines
#: the same picture as base64 inside an SVG. A test that looked for only the first found
#: nothing in the second and passed while the copy was still there.
DRAWING_B64 = IMAGE.split(",", 1)[1].encode()
RAW_PNG = base64.b64decode(DRAWING_B64)


def holds_the_drawing(blob: bytes) -> bool:
    return RAW_PNG in blob or DRAWING_B64 in blob


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """A server on a database of its own.

    `PRIMER_DEMO_DB` is read at import, so the module is imported inside the fixture and dropped
    afterwards; otherwise the first test to import it would pin every later one to its file.
    """
    monkeypatch.setenv("PRIMER_DEMO_DB", str(tmp_path / "demo.db"))
    monkeypatch.setenv("PRIMER_DEMO_PACE", "0")
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    for name in [n for n in sys.modules if n.startswith("tools.demo")]:
        del sys.modules[name]
    from tools.demo import server as module

    yield module
    for name in [n for n in sys.modules if n.startswith("tools.demo")]:
        del sys.modules[name]


@pytest.fixture
def client(demo):
    with TestClient(demo.app) as client:
        client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
        parent = demo.store.parent_by_email(EMAIL)
        demo.store.mark_verified(parent["uid"])
        client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
        yield client


def unlock(client):
    """Set a PIN if there is none, then open the gate with it.

    Two steps, because they are two rules: `PUT /v1/gate/pin` needs a session, and
    `/v1/gate:check` is what mints the gate session.

    The real gateway also requires that session to be under ten minutes old
    (`primer.serving.gate.RECENT_SIGN_IN`). This harness does not, which is why `app/js` must
    handle `403 sign_in_again` from a path these tests cannot reach.
    """
    answer = client.post("/v1/gate:check", json={"pin": PIN})
    if answer.status_code == 409:
        assert client.put("/v1/gate/pin", json={"pin": PIN}).status_code == 204
        answer = client.post("/v1/gate:check", json={"pin": PIN})
    assert answer.status_code == 200


def test_signing_up_says_which_instrument_verifies_the_address(client):
    """The page cannot guess: this server issues a code, the real one emails a link."""
    answer = client.post(
        "/v1/accounts", json={"email": "another@example.invalid", "password": PASSWORD}
    )
    assert answer.json()["verification"] == "code"


def test_the_gate_needs_a_pin_before_it_can_be_opened(client):
    """A fresh account has none, so the first answer tells the dialog to ask for one."""
    refusal = client.post("/v1/gate:check", json={"pin": PIN})
    assert refusal.status_code == 409
    assert refusal.json()["error"] == "no_pin"


def test_the_account_password_no_longer_opens_the_gate(client):
    """The instrument is a PIN (owner, 2026-12-07). A tablet autofills the password."""
    client.put("/v1/gate/pin", json={"pin": PIN})
    assert client.post("/v1/gate:check", json={"password": PASSWORD}).status_code == 401


def test_a_wrong_pin_is_refused(client):
    client.put("/v1/gate/pin", json={"pin": PIN})
    assert client.post("/v1/gate:check", json={"pin": "0000"}).status_code == 401


def test_a_pin_is_four_digits(client):
    assert client.put("/v1/gate/pin", json={"pin": "12a4"}).status_code == 400
    assert client.put("/v1/gate/pin", json={"pin": "12345"}).status_code == 400


def test_setting_a_pin_needs_a_session(client):
    client.delete("/v1/sessions")
    assert client.put("/v1/gate/pin", json={"pin": PIN}).status_code == 401


def a_child(client, age=5, theme="moonrise"):
    unlock(client)
    response = client.post("/v1/children", json={"nickname": "Tester", "age": age, "theme": theme})
    return response.json()["child_id"]


def consented(client, child_id):
    unlock(client)
    client.post(f"/v1/children/{child_id}:grantConsent", json={"scopes": ["store_drawings"]})


def a_book(demo, client, child_id, subject="dragon"):
    """Draw, build, and wait for the server's own thread to finish.

    Deliberately not a second call to `build`: the route starts one, and running it twice is a
    race the product cannot have. `PRIMER_DEMO_PACE=0` makes the wait immediate.
    """
    analysis = client.post(f"/v1/drawings?child_id={child_id}", json={"image": IMAGE}).json()
    started = client.post(
        f"/v1/books?child_id={child_id}",
        json={"drawing_id": analysis["drawing_id"], "subject": subject, "character_name": "Ziggy"},
    ).json()
    return settled(demo, started["book_id"])


def settled(demo, book_id, tries=200):
    for _ in range(tries):
        if demo.store.book(book_id)["status"] != "building":
            return book_id
        time.sleep(0.02)
    raise AssertionError(f"book {book_id} never finished building")


# --- rule 1: the gate is an authentication step ----------------------------------------------


def test_every_parent_endpoint_refuses_once_the_gate_closes(client):
    """Hiding `dashboard.html` would protect a route and leave every endpoint behind it open."""
    child_id = a_child(client)
    client.delete("/v1/gate")
    for method, path in [
        ("get", "/v1/reviews"),
        ("get", f"/v1/children/{child_id}/settings"),
        ("get", f"/v1/children/{child_id}/books?all=1"),
        ("post", "/v1/children"),
        ("patch", f"/v1/children/{child_id}"),
        ("delete", f"/v1/children/{child_id}"),
    ]:
        call = getattr(client, method)
        response = call(path) if method in ("get", "delete") else call(path, json={})
        assert response.status_code == 403, f"{method.upper()} {path} answered without the gate"
        assert response.json()["error"] == "gate_closed"


def test_an_unreviewed_book_is_not_readable_from_a_child_surface(demo, client):
    """The child's shelf is handed these ids for its pending tiles.

    If this check lived only in `kid.js`, the thing keeping unreviewed generated text away from a
    child would be a client-side `if`.
    """
    child_id = a_child(client)
    consented(client, child_id)
    book_id = a_book(demo, client, child_id)
    assert demo.store.book(book_id)["review_state"] == "awaiting_review"

    client.delete("/v1/gate")
    refused = client.get(f"/v1/books/{book_id}")
    assert refused.status_code == 403 and refused.json()["error"] == "gate_closed"

    unlock(client)
    assert client.post(f"/v1/books/{book_id}:approve").status_code == 200
    client.delete("/v1/gate")
    assert client.get(f"/v1/books/{book_id}").status_code == 200


def test_the_parents_feedback_is_not_served_to_a_child_surface(demo, client):
    """It is a parent's free text about their child's story, written for nobody else."""
    child_id = a_child(client)
    consented(client, child_id)
    book_id = a_book(demo, client, child_id)
    unlock(client)
    client.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "kinder, please"})
    settled(demo, book_id)
    client.post(f"/v1/books/{book_id}:approve")

    client.delete("/v1/gate")
    assert client.get(f"/v1/books/{book_id}").json()["feedback"] is None


# --- rule 2: consent is checked before the body is read ---------------------------------------


def test_a_drawing_is_refused_before_it_is_read(client):
    """A profile starts `pending_consent`, and proving an address is not consent to anything."""
    child_id = a_child(client)
    response = client.post(f"/v1/drawings?child_id={child_id}", json={"image": IMAGE})
    assert response.status_code == 403
    assert response.json()["error"] == "no_consent"


def test_the_child_id_is_outside_the_body_so_the_check_can_run_first(demo):
    """Buffering a child's drawing and then deleting it is still processing it.

    The route reads `child_id` from the query string for exactly this reason, and the test is
    here so that moving it into the JSON body -- which is the tidier-looking shape -- fails.
    """
    source = (REPO_ROOT / "tools" / "demo" / "server.py").read_text(encoding="utf-8")
    body = source.split("async def analyse(")[1].split("async def ")[0]
    assert body.index("no_consent") < body.index("await request.json()"), (
        "the consent check must run before the drawing is read"
    )
    del demo


# --- rule 3: a refusal never enters review and never sends mail -------------------------------


def test_a_refused_build_sends_no_mail_and_enters_no_queue(demo, client):
    child_id = a_child(client)
    consented(client, child_id)
    before = len(demo.store.mail_for(demo.store.parent_by_email(EMAIL)["uid"]))

    book_id = a_book(demo, client, child_id, subject="a fire knife")
    book = demo.store.book(book_id)
    assert book["status"] == "refused"
    assert book["review_state"] == "draft", "a refused build must never enter review"
    assert book["pages"] == [], "a refused build keeps the verdict, never the text"

    after = demo.store.mail_for(demo.store.parent_by_email(EMAIL)["uid"])
    assert len(after) == before, "a parent must never be emailed to review a safety refusal"

    unlock(client)
    assert client.get("/v1/reviews").json()["reviews"] == []


def test_the_review_email_says_nothing(demo, client):
    """No nickname, no character name, no title, no book id in the link.

    A sent email is permanently outside every deletion this product can perform, so the only safe
    one is the one that carries nothing.
    """
    child_id = a_child(client)
    consented(client, child_id)
    book_id = a_book(demo, client, child_id)
    book = demo.store.book(book_id)

    mail = [m for m in demo.store.mail_for(demo.store.parent_by_email(EMAIL)["uid"]) if m["kind"] == "review"]
    assert mail, "a ready book should tell the parent there is something to read"
    for message in mail:
        text = f"{message['subject']} {message['body']}"
        for secret in ("Tester", "Ziggy", book["title"], book_id, child_id):
            assert secret not in text, f"the review email carries {secret!r}"


# --- deletion actually deletes ----------------------------------------------------------------


def test_deleting_a_child_deletes_the_pictures_not_just_the_rows(demo, client):
    """`objects` stands in for a bucket and has no foreign key: the cascade alone leaves bytes."""
    child_id = a_child(client)
    consented(client, child_id)
    a_book(demo, client, child_id)
    assert demo.store.all("SELECT name FROM objects"), "the fixture should have stored something"

    unlock(client)
    assert client.delete(f"/v1/children/{child_id}").status_code == 200
    assert demo.store.all("SELECT name FROM objects") == []
    assert demo.store.all("SELECT entry_id FROM deletions"), "the drawing should be ledgered"


def test_the_ledger_holds_nothing_about_anyone(demo, client):
    """It outlives everything it refers to, so it has to be safe to keep forever."""
    child_id = a_child(client)
    consented(client, child_id)
    a_book(demo, client, child_id)
    unlock(client)
    client.delete(f"/v1/children/{child_id}")

    columns = {row[1] for row in demo.store.all("PRAGMA table_info(deletions)")[0:0]} or {
        key for key in demo.store.all("SELECT * FROM deletions")[0]
    }
    assert "child_id" not in columns and "uid" not in columns


def test_withdrawing_consent_takes_the_drawings_with_it(demo, client):
    """The consent screen promises this, so it has to be true rather than aspirational."""
    child_id = a_child(client)
    consented(client, child_id)
    book_id = a_book(demo, client, child_id)

    unlock(client)
    assert client.post(f"/v1/children/{child_id}:withdrawConsent").status_code == 200
    assert demo.store.all("SELECT drawing_id FROM drawings WHERE child_id = ?", (child_id,)) == []
    # The book survives, orphaned: it just cannot be rebuilt (the brief's Option C).
    assert demo.store.book(book_id) is not None
    assert demo.store.book(book_id)["drawing_id"] is None


def test_consent_records_outlive_the_child_they_are_about(demo, client):
    """They sit outside the parent subtree precisely so deletion cannot destroy the proof."""
    child_id = a_child(client)
    consented(client, child_id)
    unlock(client)
    client.delete(f"/v1/children/{child_id}")
    assert demo.store.all("SELECT consent_id FROM consents WHERE child_id = ?", (child_id,))


# --- the theme boundary ------------------------------------------------------------------------


def test_the_theme_never_reaches_the_build(demo, client):
    """Two children, two themes, same drawing: the request the pipeline sees must be identical.

    The brief makes this a rule rather than a description, because "render it in the Moonrise
    Observatory style" is by far the most natural way a decoration becomes a conditioning
    variable -- and a parent's choice of wallpaper would then steer what their child reads.
    """
    snapshots = []
    for theme in ("moonrise", "lanternwood"):
        unlock(client)
        child_id = client.post(
            "/v1/children", json={"nickname": "Tester", "age": 5, "theme": theme}
        ).json()["child_id"]
        consented(client, child_id)
        book_id = a_book(demo, client, child_id)
        snapshot = demo.store.book(book_id)["request_snapshot"]
        assert "theme" not in snapshot
        snapshots.append(snapshot)
    assert snapshots[0] == snapshots[1]


# --- rule 4: what is deleted is deleted, including what was made from it ----------------------


def objects_in(demo):
    return demo.store.all("SELECT name, bytes FROM objects")


def dropped(demo, name, tries=200):
    """True once `name` is gone from `objects`, waiting the same way `settled` does."""
    for _ in range(tries):
        if name not in [row["name"] for row in objects_in(demo)]:
            return True
        time.sleep(0.02)
    return False


def test_withdrawal_leaves_no_copy_of_the_drawing_anywhere(demo, client):
    """The promise is "withdrawal takes the drawings with it", and a copy is not an exception.

    The demo's cover is an SVG that inlines the child's own PNG, so deleting the drawing row and
    its object left the cover holding the drawing verbatim -- the one object that survived
    withdrawal *was* the drawing. Brief section 2 names this: a derived thumbnail "would quietly
    outlive its source". `objects_of` could never have found it, because `objects` has no foreign
    key and the walk follows references.

    This asserts on the bytes rather than on the row count, because the row count was already
    right while the bytes were still there.
    """
    child_id = a_child(client)
    consented(client, child_id)
    a_book(demo, client, child_id)
    before = [row["name"] for row in objects_in(demo) if holds_the_drawing(row["bytes"])]
    assert len(before) >= 2, (
        "expected the drawing and at least one thing derived from it, got " + repr(before)
    )

    unlock(client)
    assert client.post(f"/v1/children/{child_id}:withdrawConsent").status_code == 200

    leftovers = [row["name"] for row in objects_in(demo) if holds_the_drawing(row["bytes"])]
    assert leftovers == [], f"the drawing is still in {leftovers}"


def test_a_revision_deletes_the_cover_it_replaced(demo, client):
    """Brief section 5's order: new objects, swap the references, then delete the superseded.

    Only the first two steps existed, so each revision left its previous cover behind with
    nothing pointing at it -- unreachable from `objects_of`, therefore undeletable by
    `delete_child`, and by the test above a copy of the child's drawing.
    """
    child_id = a_child(client)
    consented(client, child_id)
    book_id = a_book(demo, client, child_id)
    first = demo.store.book(book_id)["thumb_object"]
    assert first

    unlock(client)
    client.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "bluer, please"})
    settled(demo, book_id)

    second = demo.store.book(book_id)["thumb_object"]
    assert second and second != first, "the revision reused the cover"

    # `settled` waits for `status`, and `status` flips on the *reference swap* -- the drop of
    # the superseded objects is the statement after it, and `store.run` commits one statement
    # at a time. So there is a real window where a reader sees a finished book and the old
    # cover, and polling for `status` alone made this test fail about one run in seven.
    #
    # The window is the brief's ordering working as intended: swap first, delete second, so a
    # crash leaves bytes without a reference rather than a reference without bytes. Closing it
    # means committing the swap and the drop together, which the store has no transaction
    # helper for. Until it does, wait for the property this test is about instead of for a
    # signal that precedes it -- and fail loudly rather than sleeping a fixed time.
    assert dropped(demo, first), "the superseded cover is still in the store"
    assert second in [row["name"] for row in objects_in(demo)], (
        "the new cover went with the old one"
    )


# --- rule 5: an open gate belongs to one parent ------------------------------------------------


def test_the_gate_belongs_to_the_parent_who_opened_it(demo, client):
    """A gate session proved only that *somebody* had opened a gate.

    On a shared family tablet two parents sign in to the same browser. The second one inherited
    the first one's gate cookie and reached every parent endpoint for their own account without
    ever typing a password -- which is the whole gate, undone. Brief section 7 scopes the session
    to a `uid`.
    """
    unlock(client)
    stolen = client.cookies.get("yip_gate")
    assert stolen

    other = "second@example.invalid"
    client.post("/v1/accounts", json={"email": other, "password": PASSWORD})
    demo.store.mark_verified(demo.store.parent_by_email(other)["uid"])

    with TestClient(demo.app) as second:
        second.post("/v1/sessions", json={"email": other, "password": PASSWORD})
        second.cookies.set("yip_gate", stolen)
        made = second.post("/v1/children", json={"nickname": "Nope", "age": 5})
        assert made.status_code == 403, made.text
        assert made.json()["error"] == "gate_closed"


def test_signing_in_does_not_inherit_the_last_parents_open_gate(demo, client):
    """The same hazard by the other route: the cookie outliving the session that set it."""
    unlock(client)
    other = "third@example.invalid"
    client.post("/v1/accounts", json={"email": other, "password": PASSWORD})
    demo.store.mark_verified(demo.store.parent_by_email(other)["uid"])

    client.post("/v1/sessions", json={"email": other, "password": PASSWORD})
    assert client.post("/v1/children", json={"nickname": "Nope", "age": 5}).status_code == 403


# --- rule 6: a child's rows belong to that child -----------------------------------------------


def test_a_book_cannot_be_built_on_another_childs_drawing(demo, client):
    """`drawing_id` was taken from the body and never checked against `child_id`.

    One parent, two children, so ownership of both passes. The consequence is not abstract: the
    second child's shelf served the first child's drawing, and deleting the second child's book
    called `delete_drawing` on the first child's picture.
    """
    first = a_child(client)
    second = a_child(client)
    consented(client, first)
    consented(client, second)
    drawing = client.post(f"/v1/drawings?child_id={first}", json={"image": IMAGE}).json()

    built = client.post(
        f"/v1/books?child_id={second}",
        json={"drawing_id": drawing["drawing_id"], "subject": "dragon"},
    )
    assert built.status_code == 404, built.text
    assert built.json()["error"] == "no_drawing"


def test_a_refused_build_cannot_be_sent_back_for_changes(demo, client):
    """Rule 3 on the other axis.

    `finish_book` keeps a refused build out of review; `:requestChanges` did not, so a parent
    could move a refusal to `changes_requested` and start the pipeline again on text the safety
    gate had already rejected.
    """
    child_id = a_child(client)
    consented(client, child_id)
    book_id = a_book(demo, client, child_id, subject="knife")
    assert demo.store.book(book_id)["status"] == "refused"

    unlock(client)
    again = client.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "try again"})
    assert again.status_code == 409, again.text
    assert again.json()["error"] == "not_in_review"
    assert demo.store.book(book_id)["review_state"] == "draft"


# --- rule 7: a declared set is a rule, not a comment --------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [("theme", "javascript:alert(1)"), ("avatar", "velociraptor"), ("age_mode", "nonsense")],
)
def test_a_profile_field_outside_its_set_is_refused(client, field, value):
    """`THEMES`, `AVATARS` and `AGE_MODES` were declared and never read.

    The theme is the one that bites: `applyTheme` writes it onto a child's surface, so "an enum,
    never a colour or a URL" has to be enforced somewhere, and the store is the one place every
    caller goes through.
    """
    unlock(client)
    made = client.post("/v1/children", json={"nickname": "Tester", "age": 5, field: value})
    assert made.status_code == 400, made.text
    assert made.json()["error"] == "bad_value"


def test_the_same_sets_hold_on_a_patch(client):
    """`create_child` checked nothing and `update_child` checked nothing; now both do."""
    child_id = a_child(client)
    unlock(client)
    patched = client.patch(f"/v1/children/{child_id}", json={"theme": "not-a-theme"})
    assert patched.status_code == 400, patched.text


def test_a_patched_nickname_is_bounded_like_a_created_one(demo, client):
    """`create_child` truncated to 24 and `update_child` did not, so PATCH stored 200."""
    child_id = a_child(client)
    unlock(client)
    client.patch(f"/v1/children/{child_id}", json={"nickname": "n" * 200})
    assert len(demo.store.child(child_id)["nickname"]) == 24


def test_an_invented_consent_scope_is_refused(client):
    """`consents` is append-only and outlives erasure, so a row written there is permanent.

    An unchecked scope meant a caller could write any string into it -- including one that reads
    like a grant the product never offered.
    """
    child_id = a_child(client)
    unlock(client)
    granted = client.post(
        f"/v1/children/{child_id}:grantConsent", json={"scopes": ["make_me_admin"]}
    )
    assert granted.status_code == 400, granted.text


# --- the demo starts, and what it writes is whole ---------------------------------------------


def test_the_seed_runs_and_leaves_the_states_it_promises(demo):
    """Nothing ran `seed.py`, so enforcing the declared sets broke it and the suite stayed green.

    The seed asked for `grow_vocabulary`, which `AGE_MODES` had just stopped allowing, so it
    raised after creating the parent and one child's books -- a half-seeded database with almost
    none of the states its module docstring says are its reason to exist, and `tools/demo/
    README.md`'s first command is this. The assertions below are that docstring, which is what
    makes this a test of the seed rather than of whether it happens to raise today.
    """
    from tools.demo import seed as seed_module

    # `reset=False` because this fixture's server already holds the database open, and Windows
    # will not unlink a file in use. The tmp database is empty anyway; what `--reset` deletes is
    # the test below.
    seed_module.seed(reset=False)

    parent = demo.store.parent_by_email(seed_module.EMAIL)
    assert parent, "the seed created no parent"
    children = {c["nickname"]: c for c in demo.store.children(parent["uid"])}
    assert set(children) == {"Wren", "Bramble", "Sprig"}

    # The mode is what broke: eight years old and still the one mode with a pipeline behind it.
    assert children["Bramble"]["age_mode"] == "learn_to_read"
    assert children["Wren"]["consent_state"] == "active"
    assert children["Sprig"]["consent_state"] == "pending_consent"

    books = [b for c in children.values() for b in demo.store.books_for(c["child_id"])]
    states = [b["review_state"] for b in books]
    # Per child, not across the shelf. Bramble's rebuilt book is `awaiting_review` too, so a
    # global assertion stayed green with Wren's pending book approved -- and Wren's is the only
    # one that exercises the child-facing pending tile, the branch of `library_entry` that
    # returns no title and no thumbnail. That tile is one of the decisions this demo exists to
    # show, and it could have disappeared without a failure.
    wren = demo.store.books_for(children["Wren"]["child_id"])
    assert any(b["review_state"] == "awaiting_review" for b in wren), (
        "Wren has no book waiting, so the child's pending tile is never shown"
    )
    assert "awaiting_review" in states, "no book is waiting for the parent, so the queue is empty"
    assert "archived" in states, "nothing is archived, so the shelf's filters do nothing"
    assert any(b["status"] == "refused" for b in books), "the calm screen is unreachable"
    assert any(b["revision"] > 0 for b in books), "no book was ever asked to change"


def test_the_seed_resolves_the_same_database_the_store_does(tmp_path, monkeypatch):
    """`--reset` unlinks a file, and it read `DB_PATH` rather than asking where the store is.

    With `PRIMER_DEMO_DB` set -- which is how every test and any second demo runs -- it deleted
    the developer's database and then seeded the temporary one. One resolver, read at the moment
    of use, because the environment can change between import and call.
    """
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    monkeypatch.setenv("PRIMER_DEMO_DB", str(tmp_path / "elsewhere.db"))
    from tools.demo.store import demo_db_path

    assert demo_db_path() == tmp_path / "elsewhere.db"
    monkeypatch.delenv("PRIMER_DEMO_DB")
    assert demo_db_path().name == "primer-demo.db"


def test_a_consent_write_is_all_or_nothing(demo, client):
    """`consents` is append-only and designed to outlive erasure, so a half-written grant stays.

    The check ran inside the insert loop, so a scope before the bad one was already a permanent
    row -- and `server.py` passes a *set*, so which rows landed before the raise was not even the
    same twice. Called on the store directly for that reason: a list pins the order the bug needs.
    """
    child_id = a_child(client)
    parent = demo.store.parent_by_email(EMAIL)
    with pytest.raises(demo.NotAllowed):
        demo.store.record_consent(
            parent["uid"],
            child_id,
            ["store_drawings", "make_me_admin", "core_processing"],
            "granted",
            "a_test",
            "test-policy",
        )
    assert demo.store.granted_scopes(child_id) == set(), "a scope was written before the refusal"
    assert demo.store.child(child_id)["consent_state"] == "pending_consent"


def test_a_failed_second_write_leaves_neither_the_records_nor_the_flag(demo, client, monkeypatch):
    """Validating every scope first covers bad input; it does not cover a write that fails.

    `record_consent` used to commit each INSERT through `run()` and the profile flag in a separate
    commit, so a failure on the last write left permanent consent records -- `consents` is
    append-only -- with `children.consent_state` still saying `pending_consent`. The records are
    authoritative and the flag is only a cache of them, so the two disagreeing is the one state
    the brief says must not exist. The second write is made to fail *after* the inserts landed,
    which is the case a pre-check cannot see.
    """
    child_id = a_child(client)
    parent = demo.store.parent_by_email(EMAIL)

    def fails(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(demo.store, "set_consent_state", fails)
    with pytest.raises(RuntimeError):
        demo.store.record_consent(
            parent["uid"],
            child_id,
            ["store_drawings", "core_processing"],
            "granted",
            "a_test",
            "test-policy",
        )
    monkeypatch.undo()

    assert demo.store.all("SELECT 1 FROM consents WHERE child_id = ?", (child_id,)) == [], (
        "consent records survived a failed profile update"
    )
    assert demo.store.child(child_id)["consent_state"] == "pending_consent"
    # The lock must also have been released and the connection left usable.
    demo.store.record_consent(
        parent["uid"], child_id, ["core_processing"], "granted", "a_test", "test-policy"
    )
    assert demo.store.granted_scopes(child_id) == {"core_processing"}


def test_the_gate_closes_when_a_child_surface_loads_without_being_asked_to(demo, client):
    """Brief section 7 drops the gate the moment a child surface opens.

    That was a `DELETE /v1/gate` from the browser whose failure was swallowed, so one request
    that never arrived left the gate open on a tablet now in a child's hands. This test never
    sends it: loading the shelf is the whole interaction.
    """
    child_id = a_child(client)
    consented(client, child_id)
    a_book(demo, client, child_id)
    unlock(client)
    assert client.get("/v1/reviews").status_code == 200

    assert client.get(f"/v1/children/{child_id}/books").status_code == 200

    assert client.get("/v1/reviews").status_code == 403
    assert client.get(f"/v1/children/{child_id}/books?all=1").status_code == 403
    assert demo.store.gate_session(client.cookies.get(demo.GATE_COOKIE) or "") is None


def test_a_book_being_rewritten_stays_in_the_parents_queue(demo, client):
    """The two axes again, and this time the mistake was mine in the other direction.

    `request_changes` writes `changes_requested` **and** `status = building` together, so a
    filter of `status = 'ready'` -- added to keep a refused build out of the queue -- hid every
    book that was being rewritten. Four GPU-minutes at this product's own numbers, starting the
    moment the parent pressed send: they ask for a change and the item disappears from "what
    needs me". §8's table defines `changes_requested` as exactly that state.

    Set directly rather than driven through the route, because `PRIMER_DEMO_PACE=0` finishes the
    rebuild before an assertion can run -- which is also why the original probe missed it.
    """
    child_id = a_child(client)
    consented(client, child_id)
    book_id = a_book(demo, client, child_id)
    parent = demo.store.parent_by_email(EMAIL)

    def queued():
        return [b["book_id"] for b in demo.store.reviews_for(parent["uid"])]

    for status, review_state, expected in [
        ("ready", "awaiting_review", True),
        ("building", "changes_requested", True),
        ("ready", "approved", False),
    ]:
        demo.store.run(
            "UPDATE books SET status = ?, review_state = ? WHERE book_id = ?",
            (status, review_state, book_id),
        )
        assert (book_id in queued()) is expected, (
            f"{status} + {review_state} should {'' if expected else 'not '}be in the queue"
        )

    # The two remaining probes this test used to run -- `refused` + `changes_requested` and
    # `failed` + `awaiting_review` -- are no longer states a row can hold. Since the demo moved
    # onto the product's schema (S6), `ck_books_review_needs_ready` refuses them outright: brief
    # §8 says a refused or failed book never enters review, and that is now the database's rule
    # rather than something `reviews_for` has to remember to filter.
    #
    # Asserting the refusal is strictly stronger than asserting the query hides it. If the CHECK
    # is ever relaxed, this fails and the filter's defence is needed again.
    for status, review_state in [("refused", "changes_requested"), ("failed", "awaiting_review")]:
        with pytest.raises(sqlite3.IntegrityError, match="review_needs_ready"):
            demo.store.run(
                "UPDATE books SET status = ?, review_state = ? WHERE book_id = ?",
                (status, review_state, book_id),
            )


def test_the_parents_target_word_reaches_every_story(demo):
    """It reached one about three times in four, and nothing could see which.

    The sentence carrying `{target}` was one of eight shuffled shapes, so whether the word the
    parent typed into settings appeared at all depended on the shuffle: measured over 400 builds,
    49% at four pages and 74% at the six-page default. `presets.LEARN_TO_READ` guarantees the
    target word, so "sometimes omits it" is a failure mode the real writer does not have, and a
    stand-in that invents one teaches the wrong thing about the stage it stands in for.

    Every page count, because the shuffle made it a function of how many pages were asked for --
    and **both ways through the function**, because the first version of this test passed
    `feedback=None` every time and could not see that a revision overwrites page one. The fix
    it was written for was still half missing, in the branch the test did not walk; the seed's
    own `revising` book walks it.
    """
    from tools.demo import mocks

    for pages in (2, 4, 5, 6, 8):
        for feedback in (None, "Could it be a bit less sad at the end?"):
            missing = [
                seed
                for seed in range(60)
                if not any(
                    "enormous" in page
                    for page in mocks.write_story(
                        seed=f"seed-{seed}",
                        name="Ziggy",
                        label="dragon",
                        pages=pages,
                        age_mode="learn_to_read",
                        target_words=["enormous"],
                        feedback=feedback,
                    )["pages"]
                )
            ]
            kind = "a revision" if feedback else "a first build"
            assert missing == [], (
                f"{pages} pages, {kind}: {len(missing)} of 60 stories dropped the target word"
            )


# --- S6: one schema, not two -------------------------------------------------------------

#: What the demo keeps outside the product's database: a bucket, a mailbox, the one-time code,
#: and the provider's credential. The sign-in and gate sessions are the product's own tables.
DEMO_ONLY_TABLES = {"demo_credentials", "verifications", "objects", "outbox"}


def _tables(store) -> set[str]:
    return {
        row["name"]
        for row in store.all(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }


def _columns(store, table: str) -> set[str]:
    return {row["name"] for row in store.all(f"PRAGMA table_info({table})")}


def test_the_demo_defines_no_table_the_product_owns(demo):
    """The point of S6, as a test rather than a promise.

    Read from the opened database, not from the text of `SCHEMA`: a table made by any other
    statement, spelled any other way, is still a table. What the demo may define is what the
    product does not keep in its database at all; every other table must be one the migrations
    made, and every table the models declare must exist.
    """
    from primer.serving.models import Base

    tables = _tables(demo.store)
    assert tables == set(Base.metadata.tables) | {"alembic_version"} | DEMO_ONLY_TABLES


def test_the_demo_cannot_store_a_parents_address_or_password(demo):
    """The ban the product's schema enforces, checked on the demo's own database.

    The stand-in lives in `demo_credentials`, whose name says what it is. Asking the opened
    database, not the models, is what catches a later `ALTER TABLE parents ADD COLUMN email`.
    """
    forbidden = {"email", "password_hash", "email_verified_at"}
    assert _columns(demo.store, "parents") & forbidden == set()
    assert _columns(demo.store, "gates") & forbidden == set()


def test_the_demo_schema_is_applied_by_the_real_migrations(demo):
    """The tables exist because the migrations ran, and ran to the head.

    A demo built with `create_all` would pass every test above while a migration that disagreed
    with the models shipped broken. This is the cheap second check that the migrations produce a
    schema the product can actually use.
    """
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config()
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    head = ScriptDirectory.from_config(config).get_current_head()
    version = demo.store.one("SELECT version_num FROM alembic_version")
    assert version is not None
    assert version["version_num"] == head
    assert {"parents", "children", "books", "pages", "drawings", "consents"} <= _tables(
        demo.store
    )


def test_deleting_a_parent_erases_the_credential_and_the_code(demo):
    """The email and password hash live in `demo_credentials`; nothing else removes them.

    `delete_parent` deletes one `parents` row and relies on the cascade, so this is the test that
    the cascade is there.
    """
    store = demo.store
    uid = store.create_parent("gone@example.com", "pw-1234", "v1")
    store.put_code(uid, "123456", 600)
    store.delete_parent(uid)
    assert store.one("SELECT 1 FROM demo_credentials WHERE uid = ?", (uid,)) is None
    assert store.one("SELECT 1 FROM verifications WHERE uid = ?", (uid,)) is None
    assert store.parent_by_email("gone@example.com") is None


def test_a_page_count_outside_the_products_bounds_is_a_400_not_a_500(demo, client):
    child_id = a_child(client)
    for pages in (0, 25, 40, -1):
        response = client.put(f"/v1/children/{child_id}/settings", json={"pages": pages})
        assert response.status_code == 400, pages
        assert response.json()["error"] == "bad_value"
        # Refused before anything is written, not after a partial write.
        assert demo.store.settings(child_id)["pages"] == 6
    for pages in (1, 24):
        assert client.put(f"/v1/children/{child_id}/settings", json={"pages": pages}).status_code == 200


def test_an_age_outside_the_products_bounds_is_a_400_not_a_500(demo, client):
    unlock(client)
    for age in (-1, 19, 40):
        response = client.post("/v1/children", json={"nickname": "Tester", "age": age})
        assert response.status_code == 400, age
        assert response.json()["error"] == "bad_value"
        assert demo.store.all("SELECT child_id FROM children") == [], "a refused child was written"
    assert client.post("/v1/children", json={"nickname": "T", "age": 18}).status_code == 201


def test_opening_a_database_from_before_the_migrations_says_how_to_recover(demo, tmp_path):
    """A file made by main's `Store` has the tables but no `alembic_version`.

    The first migration would die with "table parents already exists"; the demo says what to do
    instead.
    """
    from tools.demo import store as module

    old = tmp_path / "old.db"
    with sqlite3.connect(old) as conn:
        conn.execute("CREATE TABLE parents (uid TEXT PRIMARY KEY)")
    with pytest.raises(RuntimeError, match="--reset"):
        module.migrate(old)


def test_the_demo_stores_a_digest_of_each_session_token_never_the_token(demo, client):
    """The sign-in and gate sessions are the product's tables, minted by the product's code."""
    unlock(client)
    for table, cookie in (("auth_sessions", demo.AUTH_COOKIE), ("gate_sessions", demo.GATE_COOKIE)):
        token = client.cookies.get(cookie)
        assert token, cookie
        stored = [row["sid_hash"] for row in demo.store.all(f"SELECT sid_hash FROM {table}")]
        assert stored and token not in stored
        assert digest(token) in stored
