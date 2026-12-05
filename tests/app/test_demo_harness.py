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

import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

fastapi = pytest.importorskip("fastapi", reason="the demo harness needs the `demo` extra")
from fastapi.testclient import TestClient

EMAIL = "someone@example.invalid"
PASSWORD = "a-test-password"

PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00"
    b"IEND\xaeB`\x82"
)
IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgAAAAAgABeiG8MwAAAABJRU5ErkJggg=="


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
    assert client.post("/v1/gate:check", json={"password": PASSWORD}).status_code == 200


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
