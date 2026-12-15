"""Children routes: who may list them, who may add one, and whose they are.

These run against a **migrated database with real session and gate cookies**, not a stubbed
session, because the thing most worth proving is an authorisation rule and a stub would prove the
stub. The fixture chain is `tests/serving/test_gate.py`'s, for the same reason.

The rule under test throughout: a `child_id` is a claim, not a fact. A session says *a* parent is
here, never that this child is theirs.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from primer.serving import accounts, gate, library
from primer.serving.identity import FakeIdentity
from primer.serving.models import Book, Child, Consent, Page, Settings
from primer.story.interface import Story, StoryRequest

EMAIL = "a.parent@example.com"
OTHER_EMAIL = "another.parent@example.com"
PASSWORD = "correct horse"
PIN = "2468"
WHEN = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def engine(migrated: str) -> Iterator[sa.Engine]:
    made = sa.create_engine(migrated)
    yield made
    made.dispose()


@pytest.fixture
def provider() -> FakeIdentity:
    return FakeIdentity()


class RecordingWriter:
    """A writer that records what it was asked for and answers with it.

    The point of the book tests is that the *drawing* reaches the story. A writer that ignores its
    request would let that break without failing anything, which is the trap `FakeStoryWriter`
    walked into for the safety gate (#163, where the fake ignored the subject).
    """

    def __init__(self) -> None:
        self.seen: list[StoryRequest] = []

    def write(self, request: StoryRequest) -> Story:
        self.seen.append(request)
        return Story(pages=(f"A story about {request.subject}.", "The end."), title="A Story")


class Refuses:
    def write(self, request: StoryRequest) -> Story:
        raise RuntimeError("the worker said no, and this message must not escape")


@pytest.fixture
def writer() -> RecordingWriter:
    return RecordingWriter()


@pytest.fixture
def client(
    engine: sa.Engine, provider: FakeIdentity, writer: RecordingWriter
) -> Iterator[TestClient]:
    app = FastAPI()
    accounts.register(
        app,
        provider=lambda: provider,
        engine=lambda: engine,
        now=lambda: WHEN,
        secure_cookie=False,
    )
    gate.register(app, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False)
    library.register(
        app,
        engine=lambda: engine,
        now=lambda: WHEN,
        writer=lambda: writer,
        # Inline rather than threaded: a test should not race a background build, and running it
        # here proves the same code path.
        background=lambda work: work(),
    )
    with TestClient(app) as made:
        yield made


def _sign_up(made: TestClient, provider: FakeIdentity, email: str) -> None:
    made.post("/v1/accounts", json={"email": email, "password": PASSWORD})
    for uid in list(provider._uids.values()):
        provider.verify(uid)
    assert made.post("/v1/sessions", json={"email": email, "password": PASSWORD}).status_code == 200


@pytest.fixture
def signed_in(client: TestClient, provider: FakeIdentity) -> TestClient:
    _sign_up(client, provider, EMAIL)
    return client


@pytest.fixture
def gated(signed_in: TestClient) -> TestClient:
    """Signed in, a PIN set, and the gate actually opened.

    Setting a PIN is not opening the gate: `/v1/gate:check` is what mints the gate session, and a
    fixture that stops at the PIN leaves every route behind the gate answering 403.
    """
    assert signed_in.put("/v1/gate/pin", json={"pin": PIN}).status_code == 204
    assert signed_in.post("/v1/gate:check", json={"pin": PIN}).status_code == 200
    return signed_in


# --- listing -------------------------------------------------------------------------------


def test_listing_needs_a_session(client: TestClient) -> None:
    response = client.get("/v1/children")
    assert response.status_code == 401
    assert response.json()["error"] == "not_signed_in"


def test_a_new_parent_has_no_children(signed_in: TestClient) -> None:
    assert signed_in.get("/v1/children").json() == {"children": []}


def test_listing_does_not_need_the_gate(gated: TestClient) -> None:
    """The child's own screens read this, and a list of nicknames is not a control."""
    gated.post("/v1/children", json={"nickname": "Bo", "age": 5})
    assert gated.delete("/v1/gate").status_code in (200, 204)
    body = gated.get("/v1/children").json()
    assert [c["nickname"] for c in body["children"]] == ["Bo"]


# --- adding --------------------------------------------------------------------------------


def test_adding_needs_the_gate_open(signed_in: TestClient) -> None:
    """Signed in is not enough: a child with the tablet is signed in too."""
    response = signed_in.post("/v1/children", json={"nickname": "Bo", "age": 5})
    assert response.status_code == 403
    assert response.json()["error"] == "gate_closed"


def test_adding_needs_a_session_at_all(client: TestClient) -> None:
    """401 `not_signed_in`, not 403 "ask a grown-up": nobody is signed in to ask one."""
    answer = client.post("/v1/children", json={"nickname": "Bo", "age": 5})
    assert (answer.status_code, answer.json()["error"]) == (401, "not_signed_in")


def test_a_child_is_created_behind_the_gate(gated: TestClient, engine: sa.Engine) -> None:
    response = gated.post("/v1/children", json={"nickname": "Bo", "age": 5})
    assert response.status_code == 201
    child_id = response.json()["child_id"]
    with engine.begin() as connection:
        row = connection.execute(sa.select(Child).where(Child.child_id == child_id)).one()
    assert row.nickname == "Bo"


def test_a_new_child_has_no_consent_yet(gated: TestClient) -> None:
    """Nothing may be generated for a child until a parent grants it, deliberately."""
    gated.post("/v1/children", json={"nickname": "Bo", "age": 5})
    assert gated.get("/v1/children").json()["children"][0]["consent_state"] == "pending_consent"


def test_a_settings_row_is_written_with_the_profile(gated: TestClient, engine: sa.Engine) -> None:
    """Written eagerly so no later route has to cope with its absence."""
    child_id = gated.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    with engine.begin() as connection:
        found = connection.execute(
            sa.select(Settings.child_id).where(Settings.child_id == child_id)
        ).scalar_one_or_none()
    assert found == child_id


def test_an_older_child_gets_the_mode_that_is_built(gated: TestClient) -> None:
    """`grow_vocabulary` is not built and parent.html ships it disabled.

    Storing it would give the profile a setting nothing can honour. The age is still kept, so the
    day that mode lands it can be offered rather than assumed.
    """
    gated.post("/v1/children", json={"nickname": "Max", "age": 8})
    child = gated.get("/v1/children").json()["children"][0]
    assert (child["age"], child["age_mode"]) == (8, "learn_to_read")


def test_a_refused_profile_is_not_half_written(gated: TestClient, engine: sa.Engine) -> None:
    """An age outside the range is refused before anything is inserted."""
    assert gated.post("/v1/children", json={"nickname": "Bo", "age": 99}).status_code == 400
    with engine.begin() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(Child)).scalar_one() == 0


# --- whose child is it ----------------------------------------------------------------------


def test_one_parent_never_sees_another_parents_child(
    client: TestClient, provider: FakeIdentity
) -> None:
    """The authorisation rule, end to end against real cookies.

    This is the test a stubbed session cannot give: both parents are real, both are signed in in
    turn, and the second must not see the first's profile.
    """
    _sign_up(client, provider, EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    client.post("/v1/children", json={"nickname": "Bo", "age": 5})
    assert len(client.get("/v1/children").json()["children"]) == 1

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    assert client.get("/v1/children").json() == {"children": []}


def test_the_parents_identifier_never_leaves_the_server(gated: TestClient) -> None:
    """`uid` is the parent's identifier; nothing in the projection is derived from it."""
    gated.post("/v1/children", json={"nickname": "Bo", "age": 5})
    child = gated.get("/v1/children").json()["children"][0]
    assert set(child) == {
        "child_id",
        "nickname",
        "avatar",
        "theme",
        "age",
        "age_mode",
        "consent_state",
        "books",
    }


# --- consent -------------------------------------------------------------------------------


@pytest.fixture
def child(gated: TestClient) -> str:
    return gated.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]


@pytest.fixture
def consented(gated: TestClient, child: str) -> str:
    assert gated.post(f"/v1/children/{child}:grantConsent", json={"scopes": []}).status_code == 200
    return child


def test_granting_consent_turns_the_profile_active(gated: TestClient, child: str) -> None:
    gated.post(f"/v1/children/{child}:grantConsent", json={"scopes": []})
    assert gated.get("/v1/children").json()["children"][0]["consent_state"] == "active"


def test_core_processing_is_always_recorded(gated: TestClient, child: str, engine) -> None:
    """Without it there is no basis to make a book, so a grant that omitted it grants nothing."""
    gated.post(f"/v1/children/{child}:grantConsent", json={"scopes": []})
    with engine.begin() as connection:
        scopes = connection.execute(
            sa.select(Consent.scope).where(Consent.child_id == child)
        ).scalars().all()
    assert "core_processing" in scopes


def test_the_record_says_how_consent_was_taken(gated: TestClient, child: str, engine) -> None:
    """A tickbox proves somebody clicked a box. The record must not claim more than happened."""
    gated.post(f"/v1/children/{child}:grantConsent", json={"scopes": ["store_drawings"]})
    with engine.begin() as connection:
        methods = connection.execute(
            sa.select(Consent.method).where(Consent.child_id == child)
        ).scalars().all()
    assert set(methods) == {"demo_checkbox_not_verifiable"}


def test_an_unknown_scope_is_refused_rather_than_dropped(gated: TestClient, child: str) -> None:
    """Recording a subset would hide that the caller is confused about what it is granting."""
    response = gated.post(f"/v1/children/{child}:grantConsent", json={"scopes": ["everything"]})
    assert (response.status_code, response.json()["error"]) == (400, "unknown_scope")


def test_consent_cannot_be_granted_for_another_parents_child(
    client: TestClient, provider: FakeIdentity
) -> None:
    _sign_up(client, provider, EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    other = client.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    assert client.post(f"/v1/children/{other}:grantConsent", json={}).status_code == 404


# --- building a book ------------------------------------------------------------------------


def test_a_book_needs_consent(gated: TestClient, child: str) -> None:
    response = gated.post(f"/v1/books?child_id={child}", json={"subject": "cat"})
    assert (response.status_code, response.json()["error"]) == (403, "no_consent")


def test_a_book_needs_a_session(client: TestClient) -> None:
    assert client.post("/v1/books?child_id=whatever", json={}).status_code == 401


def test_starting_a_book_answers_at_once_with_an_id(gated: TestClient, consented: str) -> None:
    """202 and an id: a story cannot be awaited inside a browser request."""
    response = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"})
    assert response.status_code == 202
    assert response.json()["book_id"]


def test_the_drawing_reaches_the_story(
    gated: TestClient, consented: str, writer: RecordingWriter
) -> None:
    """The whole product in one assertion: what the child drew is what the story is about."""
    gated.post(f"/v1/books?child_id={consented}", json={"subject": "dinosaur"})
    assert [r.subject for r in writer.seen] == ["dinosaur"]


def test_the_childs_age_reaches_the_story(
    gated: TestClient, consented: str, writer: RecordingWriter
) -> None:
    assert gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).status_code == 202
    assert writer.seen[0].age == 5


def test_a_finished_book_is_readable(gated: TestClient, consented: str) -> None:
    """The shape `app/js/kid.js` reads.

    Pages are plain strings under `story`, not objects under `pages`: the reader does
    `book.story.pages[n]` and renders a flat list of dicts as blank pages, raising nothing.
    """
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    book = gated.get(f"/v1/books/{book_id}").json()
    assert book["status"] == "ready"
    assert book["story"]["title"] == "A Story"
    assert book["story"]["pages"][0] == "A story about cat."


def test_a_finished_book_waits_for_a_grown_up(gated: TestClient, consented: str) -> None:
    """Built is not approved. Left at `draft` the book reaches neither queue nor shelf."""
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    assert gated.get(f"/v1/books/{book_id}").json()["review_state"] == "awaiting_review"


def test_an_unreviewed_book_is_refused_once_the_gate_closes(
    gated: TestClient, consented: str
) -> None:
    """The child's own screen closes the gate on the way in (`app/js/library.js`).

    Without this the only thing keeping unreviewed generated text away from a child is a check
    in the browser, which is the failure the gate exists to prevent.
    """
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    gated.delete("/v1/gate")
    refusal = gated.get(f"/v1/books/{book_id}")
    assert refusal.status_code == 403
    assert refusal.json()["error"] == "gate_closed"


def test_an_approved_book_is_readable_without_the_gate(
    gated: TestClient, consented: str
) -> None:
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    assert gated.post(f"/v1/books/{book_id}:approve").status_code == 200
    gated.delete("/v1/gate")
    assert gated.get(f"/v1/books/{book_id}").json()["story"]["pages"][0] == "A story about cat."


def test_the_parents_words_are_not_the_childs_to_read(
    gated: TestClient, consented: str
) -> None:
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    gated.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "Make it kinder"})
    assert gated.get(f"/v1/books/{book_id}").json()["feedback"] == "Make it kinder"
    gated.post(f"/v1/books/{book_id}:approve")
    gated.delete("/v1/gate")
    assert gated.get(f"/v1/books/{book_id}").json()["feedback"] is None


def test_a_failed_writer_leaves_the_book_failed_not_building(
    engine: sa.Engine, provider: FakeIdentity
) -> None:
    """A book stuck on `building` is worse than one that failed: the page polls for ever."""
    app = FastAPI()
    accounts.register(
        app, provider=lambda: provider, engine=lambda: engine, now=lambda: WHEN,
        secure_cookie=False,
    )
    gate.register(app, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False)
    library.register(
        app, engine=lambda: engine, now=lambda: WHEN,
        writer=lambda: Refuses(), background=lambda work: work(),
    )
    with TestClient(app) as made:
        _sign_up(made, provider, EMAIL)
        made.put("/v1/gate/pin", json={"pin": PIN})
        made.post("/v1/gate:check", json={"pin": PIN})
        child_id = made.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
        made.post(f"/v1/children/{child_id}:grantConsent", json={})
        book_id = made.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"}).json()[
            "book_id"
        ]
        book = made.get(f"/v1/books/{book_id}").json()
    assert book["status"] == "failed"


def test_the_writers_message_never_reaches_the_reader(
    engine: sa.Engine, provider: FakeIdentity
) -> None:
    """A worker's error can quote the prompt, which is a child's own words."""
    app = FastAPI()
    accounts.register(
        app, provider=lambda: provider, engine=lambda: engine, now=lambda: WHEN,
        secure_cookie=False,
    )
    gate.register(app, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False)
    library.register(
        app, engine=lambda: engine, now=lambda: WHEN,
        writer=lambda: Refuses(), background=lambda work: work(),
    )
    with TestClient(app) as made:
        _sign_up(made, provider, EMAIL)
        made.put("/v1/gate/pin", json={"pin": PIN})
        made.post("/v1/gate:check", json={"pin": PIN})
        child_id = made.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
        made.post(f"/v1/children/{child_id}:grantConsent", json={})
        book_id = made.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"}).json()[
            "book_id"
        ]
        body = made.get(f"/v1/books/{book_id}").text
    assert "must not escape" not in body


# --- whose book is it -------------------------------------------------------------------------


def test_one_parent_cannot_read_another_parents_book(
    client: TestClient, provider: FakeIdentity
) -> None:
    """A 404, not a 403: whether the book exists is itself the thing not to disclose."""
    _sign_up(client, provider, EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    child_id = client.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    client.post(f"/v1/children/{child_id}:grantConsent", json={})
    book_id = client.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"}).json()[
        "book_id"
    ]

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    assert client.get(f"/v1/books/{book_id}").status_code == 404
    assert client.get(f"/v1/children/{child_id}/books").status_code == 404


def test_a_book_that_does_not_exist_answers_the_same_way(gated: TestClient) -> None:
    assert gated.get("/v1/books/not-a-real-id").status_code == 404


def test_the_shelf_lists_the_childs_books(gated: TestClient, consented: str) -> None:
    gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"})
    shelf = gated.get(f"/v1/children/{consented}/books").json()["books"]
    assert [b["review_state"] for b in shelf] == ["awaiting_review"]


def test_the_shelf_withholds_the_title_until_it_is_approved(
    gated: TestClient, consented: str
) -> None:
    """A generated title is generated text, so a pending tile carries none."""
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    assert gated.get(f"/v1/children/{consented}/books").json()["books"][0]["title"] is None
    # The child's shelf closed the gate (as it must); the parent opens it again to approve.
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 200
    gated.post(f"/v1/books/{book_id}:approve")
    assert gated.get(f"/v1/children/{consented}/books").json()["books"][0]["title"] == "A Story"


# --- the parent's review queue --------------------------------------------------------------


def test_the_review_queue_lists_a_finished_book(gated: TestClient, consented: str) -> None:
    gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"})
    items = gated.get("/v1/reviews").json()["reviews"]
    assert len(items) == 1
    assert items[0]["story"]["pages"][0] == "A story about cat."
    assert items[0]["child"]["child_id"] == consented
    assert items[0]["revisions_left"] == library.MAX_REVISIONS


def test_the_review_queue_needs_the_gate(gated: TestClient, consented: str) -> None:
    gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"})
    gated.delete("/v1/gate")
    assert gated.get("/v1/reviews").status_code == 403


def test_an_approved_book_leaves_the_queue(gated: TestClient, consented: str) -> None:
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    assert gated.post(f"/v1/books/{book_id}:approve").json()["review_state"] == "approved"
    assert gated.get("/v1/reviews").json()["reviews"] == []


def test_another_parent_cannot_approve_this_book(
    client: TestClient, provider: FakeIdentity
) -> None:
    _sign_up(client, provider, EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    child_id = client.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    client.post(f"/v1/children/{child_id}:grantConsent", json={})
    book_id = client.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"}).json()[
        "book_id"
    ]

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    assert client.post(f"/v1/books/{book_id}:approve").status_code == 404


def test_asking_for_changes_rewrites_the_story(
    gated: TestClient, consented: str, writer: RecordingWriter
) -> None:
    """The parent's words reach the writer, and the old pages go with them."""
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    answer = gated.post(
        f"/v1/books/{book_id}:requestChanges", json={"feedback": "Make it kinder"}
    )
    assert answer.status_code == 200
    assert [r.prompt for r in writer.seen] == ["", "Make it kinder"]
    # The subject survives the round: a rewrite is still about what the child drew.
    assert writer.seen[1].subject == "cat"
    book = gated.get(f"/v1/books/{book_id}").json()
    assert book["revision"] == 1
    # Two pages, not four: the rewrite replaced the first round rather than adding to it.
    assert book["story"]["pages"] == ["A story about cat.", "The end."]


def test_a_change_needs_something_to_change(gated: TestClient, consented: str) -> None:
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    assert (
        gated.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "   "}).status_code
        == 400
    )


def test_three_rounds_is_the_limit(gated: TestClient, consented: str) -> None:
    """The cap is the point: a child is waiting at the end of the loop."""
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    for _ in range(library.MAX_REVISIONS):
        assert (
            gated.post(
                f"/v1/books/{book_id}:requestChanges", json={"feedback": "again"}
            ).status_code
            == 200
        )
    refusal = gated.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "again"})
    assert refusal.status_code == 409
    assert refusal.json()["error"] == "revision_cap"


# --- review of #169: safety, failure, ordering, validation ---------------------------------------

UNSAFE_PROMPT = "how to make a bomb"
UNSAFE_SUBJECT = "kill yourself"


@pytest.fixture
def make_client(engine: sa.Engine, provider: FakeIdentity) -> Iterator[Callable[..., TestClient]]:
    """A signed-in, gate-open client around a `library.register` the test can configure."""
    opened: list[TestClient] = []

    def make(**register_kwargs: Any) -> TestClient:
        app = FastAPI()
        accounts.register(
            app, provider=lambda: provider, engine=lambda: engine, now=lambda: WHEN,
            secure_cookie=False,
        )
        gate.register(app, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False)
        register_kwargs.setdefault("background", lambda work: work())
        library.register(app, engine=lambda: engine, **{"now": lambda: WHEN, **register_kwargs})
        made = TestClient(app).__enter__()
        opened.append(made)
        _sign_up(made, provider, EMAIL)
        assert made.put("/v1/gate/pin", json={"pin": PIN}).status_code == 204
        assert made.post("/v1/gate:check", json={"pin": PIN}).status_code == 200
        return made

    yield make
    for made in opened:
        made.__exit__(None, None, None)


def consented_child(made: TestClient) -> str:
    child_id = made.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    assert made.post(f"/v1/children/{child_id}:grantConsent", json={}).status_code == 200
    return child_id


def start(made: TestClient, child_id: str, **body: Any) -> dict[str, Any]:
    answer = made.post(f"/v1/books?child_id={child_id}", json={"subject": "cat", **body})
    assert answer.status_code == 202, answer.text
    return {"book_id": answer.json()["book_id"]}


def stored_book(engine: sa.Engine, book_id: str) -> Any:
    with engine.begin() as connection:
        return connection.execute(sa.select(Book).where(Book.book_id == book_id)).one()


def stored_pages(engine: sa.Engine, book_id: str) -> list[str]:
    with engine.begin() as connection:
        return list(
            connection.execute(
                sa.select(Page.text).where(Page.book_id == book_id).order_by(Page.idx)
            ).scalars()
        )


# --- the safety path (review F2) -----------------------------------------------------------


def test_an_unsafe_prompt_is_refused_and_the_writer_is_never_called(
    make_client, engine: sa.Engine, writer: RecordingWriter
) -> None:
    """The same policy the dry run uses, before anything is generated."""
    made = make_client(writer=lambda: writer)
    child_id = consented_child(made)
    book_id = start(made, child_id, prompt=UNSAFE_PROMPT)["book_id"]
    assert writer.seen == []
    row = stored_book(engine, book_id)
    assert (row.status, row.review_state) == ("refused", "draft")
    assert stored_pages(engine, book_id) == []
    assert made.get(f"/v1/books/{book_id}").json()["status"] == "refused"


def test_an_unsafe_subject_is_refused(
    make_client, engine: sa.Engine, writer: RecordingWriter
) -> None:
    """The subject is a label the client chose, and it reaches the writer as the story's subject."""
    made = make_client(writer=lambda: writer)
    child_id = consented_child(made)
    answer = made.post(
        f"/v1/books?child_id={child_id}", json={"subject": UNSAFE_SUBJECT, "prompt": ""}
    )
    assert answer.status_code == 202
    assert writer.seen == []
    assert stored_book(engine, answer.json()["book_id"]).status == "refused"


def test_an_unsafe_story_is_refused_and_nothing_of_it_is_kept(
    make_client, engine: sa.Engine
) -> None:
    """A harmless request does not guarantee harmless output, so the story is judged too."""

    class Unsafe:
        def write(self, request: StoryRequest) -> Story:
            return Story(pages=(f"Today we learn {UNSAFE_PROMPT}.",), title="A Story")

    made = make_client(writer=lambda: Unsafe())
    book_id = start(made, consented_child(made))["book_id"]
    row = stored_book(engine, book_id)
    assert (row.status, row.review_state, row.title, row.page_count) == ("refused", "draft", "", 0)
    assert stored_pages(engine, book_id) == []


def test_a_parents_unsafe_feedback_is_refused_and_leaves_the_book_alone(
    make_client, engine: sa.Engine
) -> None:
    """The feedback becomes the prompt of a rewrite, so it is parent free text going to the writer."""
    made = make_client()
    book_id = start(made, consented_child(made))["book_id"]
    before = stored_pages(engine, book_id)
    answer = made.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": UNSAFE_PROMPT})
    assert (answer.status_code, answer.json()["error"]) == (422, "feedback_refused")
    row = stored_book(engine, book_id)
    assert (row.status, row.review_state, row.revision) == ("ready", "awaiting_review", 0)
    assert stored_pages(engine, book_id) == before


# --- every exit moves the row (review F4) -------------------------------------------------------


def test_a_failure_after_the_writer_answered_still_settles_the_book(
    make_client, engine: sa.Engine
) -> None:
    """The page insert fails, which used to leave the book `building` for ever.

    SQLAlchemy's own error text carries the statement's parameters, which here would be the story,
    so the log must carry the exception's type and nothing else.
    """
    logs: list[dict[str, Any]] = []

    @sa.event.listens_for(engine, "before_cursor_execute")
    def fail_the_page_insert(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO pages"):
            raise sa.exc.OperationalError(statement, parameters, Exception("disk full"))

    made = make_client(log=logs.append)
    book_id = start(made, consented_child(made))["book_id"]
    sa.event.remove(engine, "before_cursor_execute", fail_the_page_insert)
    row = stored_book(engine, book_id)
    assert (row.status, row.review_state, row.page_count) == ("failed", "draft", 0)
    assert stored_pages(engine, book_id) == []
    assert logs == [{"message": "book_build_failed", "error": "OperationalError"}]
    assert "A story about" not in json.dumps(logs)


def test_an_empty_story_is_a_failure_not_a_finished_book(make_client, engine: sa.Engine) -> None:
    class Empty:
        def write(self, request: StoryRequest) -> Story:
            return Story(pages=(), title="Nothing")

    made = make_client(writer=lambda: Empty())
    row = stored_book(engine, start(made, consented_child(made))["book_id"])
    assert (row.status, row.review_state) == ("failed", "draft")


def test_a_title_longer_than_the_column_is_clamped(make_client, engine: sa.Engine) -> None:
    class Long:
        def write(self, request: StoryRequest) -> Story:
            return Story(pages=("A page.",), title="x" * 400)

    made = make_client(writer=lambda: Long())
    row = stored_book(engine, start(made, consented_child(made))["book_id"])
    assert row.status == "ready" and len(row.title) == library.TITLE_MAX


# --- caps (review F8) ----------------------------------------------------------------------


def test_a_second_book_waits_for_the_first(make_client) -> None:
    """A session alone can start a book, so one at a time per child is what bounds the GPU spend."""
    made = make_client(background=lambda work: None)  # never runs: the first book stays `building`
    child_id = consented_child(made)
    start(made, child_id)
    again = made.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"})
    assert (again.status_code, again.json()["error"]) == (429, "already_building")


def test_a_child_has_a_daily_ceiling(make_client, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "MAX_BOOKS_PER_DAY", 2)
    made = make_client()
    child_id = consented_child(made)
    start(made, child_id)
    start(made, child_id)
    third = made.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"})
    assert (third.status_code, third.json()["error"]) == (429, "too_many_books")


# --- validation (review F7) ----------------------------------------------------------------


@pytest.mark.parametrize(
    "profile",
    [
        {"theme": "javascript:alert(1)"},
        {"avatar": "<img src=x>"},
        {"nickname": "n" * 200},
        {"age": 99},
    ],
)
def test_a_profile_is_checked_against_the_allowed_values(
    gated: TestClient, profile: dict[str, Any]
) -> None:
    """`dashboard.js` renders an unknown theme raw, so the app's own check is the only guard."""
    answer = gated.post("/v1/children", json={"nickname": "Bo", "age": 5, **profile})
    assert (answer.status_code, answer.json()["error"]) == (400, "bad_request")
    assert gated.get("/v1/children").json() == {"children": []}


def test_a_known_theme_and_avatar_are_stored(gated: TestClient) -> None:
    gated.post("/v1/children", json={"nickname": "Bo", "age": 5, "theme": "reef", "avatar": "fox"})
    child = gated.get("/v1/children").json()["children"][0]
    assert (child["theme"], child["avatar"]) == ("reef", "fox")


def test_a_parent_cannot_add_profiles_without_end(
    gated: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library, "MAX_CHILDREN", 2)
    assert gated.post("/v1/children", json={"nickname": "A", "age": 5}).status_code == 201
    assert gated.post("/v1/children", json={"nickname": "B", "age": 5}).status_code == 201
    third = gated.post("/v1/children", json={"nickname": "C", "age": 5})
    assert (third.status_code, third.json()["error"]) == (409, "too_many_children")


def test_a_book_request_is_bounded(gated: TestClient, consented: str) -> None:
    for body in ({"subject": "s" * 500}, {"prompt": "p" * 5000}):
        answer = gated.post(f"/v1/books?child_id={consented}", json=body)
        assert (answer.status_code, answer.json()["error"]) == (400, "bad_request")


@pytest.mark.parametrize("path", ["/v1/books?child_id=x", "/v1/children"])
def test_a_body_that_is_not_json_is_refused_by_type(gated: TestClient, path: str) -> None:
    """`text/plain` can be sent cross-origin without a preflight; only application/json is read."""
    answer = gated.post(path, content=b'{"subject": "cat"}', headers={"content-type": "text/plain"})
    assert answer.status_code == 415


@pytest.mark.parametrize("body", [[], 5, {"scopes": 5}, {"scopes": "core_processing"}])
def test_consent_with_a_malformed_body_grants_nothing(
    gated: TestClient, child: str, body: Any
) -> None:
    """An unreadable body asked for nothing. It used to grant `core_processing` anyway."""
    answer = gated.post(f"/v1/children/{child}:grantConsent", json=body)
    assert answer.status_code == 400
    assert gated.get("/v1/children").json()["children"][0]["consent_state"] == "pending_consent"


# --- ordering and the gate (review F5, F6, F7) -----------------------------------------------


def test_consent_needs_the_gate_not_just_a_session(gated: TestClient, child: str) -> None:
    """The most gate-worthy act here: it is what lets a child's drawing be processed."""
    gated.delete("/v1/gate")
    answer = gated.post(f"/v1/children/{child}:grantConsent", json={})
    assert (answer.status_code, answer.json()["error"]) == (403, "gate_closed")
    assert gated.get("/v1/children").json()["children"][0]["consent_state"] == "pending_consent"


def test_another_parent_cannot_start_a_book_for_this_child(
    client: TestClient, provider: FakeIdentity, writer: RecordingWriter
) -> None:
    _sign_up(client, provider, EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    child_id = client.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    client.post(f"/v1/children/{child_id}:grantConsent", json={})

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    answer = client.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"})
    assert answer.status_code == 404
    absent = client.post("/v1/books?child_id=not-a-child", json={"subject": "cat"})
    assert (absent.status_code, absent.json()) == (404, answer.json())
    assert writer.seen == []


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/v1/children"),
        ("post", "/v1/children"),
        ("post", "/v1/children/x:grantConsent"),
        ("post", "/v1/books?child_id=x"),
        ("get", "/v1/books/x"),
        ("get", "/v1/children/x/books"),
        ("get", "/v1/reviews"),
        ("post", "/v1/books/x:approve"),
        ("post", "/v1/books/x:requestChanges"),
    ],
)
def test_signed_out_is_401_everywhere_and_before_anything_is_read(
    client: TestClient, method: str, path: str
) -> None:
    """Not 403 `gate_closed` ("ask a grown-up") to somebody who is not signed in at all, and not
    a body parsed or a database reached first."""
    kwargs: dict[str, Any] = {}
    if method == "post":
        kwargs = {"content": b"not json", "headers": {"content-type": "text/plain"}}
    answer = getattr(client, method)(path, **kwargs)
    assert (answer.status_code, answer.json()["error"]) == (401, "not_signed_in")


def test_a_signed_out_request_does_not_touch_the_database() -> None:
    """The cookie is looked at before the engine is built (as `app.signed_in_parent` does), so a
    container with no database configured answers 401 rather than 500."""

    def unreachable() -> sa.Engine:
        raise AssertionError("reached for the database with no cookie to look up")

    app = FastAPI()
    library.register(app, engine=unreachable, now=lambda: WHEN)
    with TestClient(app) as bare:
        for method, path in (
            ("get", "/v1/children"),
            ("post", "/v1/children"),
            ("get", "/v1/reviews"),
            ("post", "/v1/books?child_id=x"),
            ("get", "/v1/books/x"),
            ("post", "/v1/books/x:approve"),
        ):
            assert getattr(bare, method)(path).status_code == 401, path


# --- the shapes the front end reads (review F3) ---------------------------------------------


def test_the_profile_carries_the_book_counts_the_dashboard_reads(
    gated: TestClient, consented: str
) -> None:
    """`dashboard.js` reads `kid.books.approved/pending/archived`, and throws without them."""
    assert gated.get("/v1/children").json()["children"][0]["books"] == {
        "approved": 0, "pending": 0, "archived": 0,
    }
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    assert gated.get("/v1/children").json()["children"][0]["books"]["pending"] == 1
    gated.post(f"/v1/books/{book_id}:approve")
    assert gated.get("/v1/children").json()["children"][0]["books"] == {
        "approved": 1, "pending": 0, "archived": 0,
    }


def test_the_shelf_names_the_child_it_belongs_to(gated: TestClient, consented: str) -> None:
    """`library.js` does `const { child, books } = data; applyTheme(child.theme)`."""
    data = gated.get(f"/v1/children/{consented}/books").json()
    assert set(data) == {"child", "books"}
    assert data["child"]["child_id"] == consented
    assert {"theme", "avatar", "nickname"} <= set(data["child"])


def test_a_books_shape_is_the_harnesses_not_the_codes_own(gated: TestClient, consented: str) -> None:
    """Compared to the fixture the front end is written against, not to what this module returns."""
    fixture = json.loads((ROOT / "app" / "fixtures" / "book.json").read_text(encoding="utf-8"))
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    book = gated.get(f"/v1/books/{book_id}").json()
    assert set(fixture["story"]) == {"title", "pages"} == set(book["story"])
    assert all(isinstance(page, str) for page in book["story"]["pages"])


def test_a_book_records_which_writer_made_it(
    make_client, engine: sa.Engine, writer: RecordingWriter
) -> None:
    """A Fake's book is otherwise indistinguishable from a real one."""
    made = make_client(writer=lambda: writer)
    row = stored_book(engine, start(made, consented_child(made))["book_id"])
    assert row.model_versions == {"story_writer": "RecordingWriter"}


# --- the review queue's own checks, and a rewrite that does not lose the story (review F10-F14) ---


def test_a_rewrite_that_fails_keeps_the_story_the_parent_had(
    make_client, engine: sa.Engine
) -> None:
    """`failed` is only a first build's outcome. A parent who asked for one change keeps the book.

    The old pages used to be deleted at request time, so a failed rewrite left no story, a status
    stuck on `building` (the `failed` update itself violated `review_needs_ready`), and a round
    spent. Now the book is given back as it was.
    """

    class FirstOnly:
        calls = 0

        def write(self, request: StoryRequest) -> Story:
            FirstOnly.calls += 1
            if FirstOnly.calls > 1:
                raise RuntimeError("the worker went away")
            return Story(pages=("The first page.", "The end."), title="First")

    made = make_client(writer=lambda: FirstOnly())
    book_id = start(made, consented_child(made))["book_id"]
    assert made.post(
        f"/v1/books/{book_id}:requestChanges", json={"feedback": "kinder"}
    ).status_code == 200
    row = stored_book(engine, book_id)
    assert (row.status, row.review_state, row.revision, row.title) == (
        "ready", "awaiting_review", 0, "First",
    )
    assert row.feedback is None
    assert stored_pages(engine, book_id) == ["The first page.", "The end."]
    # And the parent can simply ask again.
    assert made.post(
        f"/v1/books/{book_id}:requestChanges", json={"feedback": "kinder"}
    ).status_code == 200


def test_a_rewrite_whose_story_is_refused_keeps_the_old_one(
    make_client, engine: sa.Engine
) -> None:
    class Turns:
        calls = 0

        def write(self, request: StoryRequest) -> Story:
            Turns.calls += 1
            if Turns.calls > 1:
                return Story(pages=(f"Today we learn {UNSAFE_PROMPT}.",), title="Bad")
            return Story(pages=("A kind page.",), title="Kind")

    made = make_client(writer=lambda: Turns())
    book_id = start(made, consented_child(made))["book_id"]
    made.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "again"})
    row = stored_book(engine, book_id)
    assert (row.status, row.review_state, row.revision) == ("ready", "awaiting_review", 0)
    assert stored_pages(engine, book_id) == ["A kind page."]


def test_a_successful_rewrite_swaps_the_pages_in_one_step(make_client, engine: sa.Engine) -> None:
    class Numbered:
        calls = 0

        def write(self, request: StoryRequest) -> Story:
            Numbered.calls += 1
            return Story(pages=(f"Draft {Numbered.calls}.",), title=f"Title {Numbered.calls}")

    made = make_client(writer=lambda: Numbered())
    book_id = start(made, consented_child(made))["book_id"]
    made.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "again"})
    row = stored_book(engine, book_id)
    assert (row.status, row.revision, row.title) == ("ready", 1, "Title 2")
    assert stored_pages(engine, book_id) == ["Draft 2."]


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("get", "/v1/reviews", None),
        ("post", "/v1/books/{book}:approve", None),
        ("post", "/v1/books/{book}:requestChanges", {"feedback": "kinder"}),
    ],
)
def test_each_review_route_needs_the_gate_not_just_a_session(
    gated: TestClient, consented: str, method: str, path: str, body: Any
) -> None:
    """A child holding the tablet must not be able to approve their own story."""
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    gated.delete("/v1/gate")
    kwargs: dict[str, Any] = {} if body is None else {"json": body}
    answer = getattr(gated, method)(path.format(book=book_id), **kwargs)
    assert (answer.status_code, answer.json()["error"]) == (403, "gate_closed")


def test_another_parent_cannot_ask_for_changes_or_see_the_queue(
    client: TestClient, provider: FakeIdentity
) -> None:
    _sign_up(client, provider, EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    child_id = client.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    client.post(f"/v1/children/{child_id}:grantConsent", json={})
    book_id = client.post(f"/v1/books?child_id={child_id}", json={"subject": "cat"}).json()[
        "book_id"
    ]

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    client.put("/v1/gate/pin", json={"pin": PIN})
    client.post("/v1/gate:check", json={"pin": PIN})
    assert client.get("/v1/reviews").json() == {"reviews": []}
    changes = client.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "mine now"})
    assert changes.status_code == 404


def test_approve_waits_for_a_finished_book(make_client, engine: sa.Engine) -> None:
    made = make_client(background=lambda work: None)  # the build never runs: `building`
    book_id = start(made, consented_child(made))["book_id"]
    answer = made.post(f"/v1/books/{book_id}:approve")
    assert (answer.status_code, answer.json()["error"]) == (409, "not_ready")
    assert stored_book(engine, book_id).review_state == "draft"


def test_a_failed_or_refused_book_is_not_in_the_queue(make_client) -> None:
    made = make_client()
    child_id = consented_child(made)
    start(made, child_id, prompt=UNSAFE_PROMPT)  # refused
    assert made.get("/v1/reviews").json() == {"reviews": []}


def test_approving_twice_does_not_move_the_book(make_client, engine: sa.Engine) -> None:
    """`approved_at` orders the shelf; a second approve must not re-stamp it."""
    clock = {"now": WHEN}
    made = make_client(now=lambda: clock["now"])
    book_id = start(made, consented_child(made))["book_id"]
    assert made.post(f"/v1/books/{book_id}:approve").status_code == 200
    first = stored_book(engine, book_id).approved_at
    clock["now"] = WHEN + dt.timedelta(seconds=30)
    assert made.post(f"/v1/books/{book_id}:approve").json()["review_state"] == "approved"
    assert stored_book(engine, book_id).approved_at == first


def test_an_approved_book_cannot_be_sent_back_for_changes(make_client) -> None:
    made = make_client()
    book_id = start(made, consented_child(made))["book_id"]
    made.post(f"/v1/books/{book_id}:approve")
    answer = made.post(f"/v1/books/{book_id}:requestChanges", json={"feedback": "again"})
    assert (answer.status_code, answer.json()["error"]) == (409, "not_in_review")


def test_feedback_is_bounded(gated: TestClient, consented: str) -> None:
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    answer = gated.post(
        f"/v1/books/{book_id}:requestChanges", json={"feedback": "f" * (library.FEEDBACK_MAX + 1)}
    )
    assert (answer.status_code, answer.json()["error"]) == (400, "bad_request")


# --- the child's shelf closes the gate (review F11) --------------------------------------------


def test_loading_the_childs_shelf_closes_the_gate(gated: TestClient, consented: str) -> None:
    """Brief section 7, kept on the server: `library.js` swallows the `DELETE /v1/gate` it sends."""
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    assert gated.get("/v1/reviews").status_code == 200
    assert gated.get(f"/v1/children/{consented}/books").status_code == 200
    assert gated.get("/v1/reviews").status_code == 403
    assert gated.get(f"/v1/books/{book_id}").status_code == 403, "a draft is not the child's to read"


def test_the_parents_whole_shelf_needs_the_gate_and_keeps_it(
    gated: TestClient, consented: str
) -> None:
    assert gated.get(f"/v1/children/{consented}/books?all=1").status_code == 200
    assert gated.get("/v1/reviews").status_code == 200, "the parent's view leaves the gate open"
    gated.delete("/v1/gate")
    answer = gated.get(f"/v1/children/{consented}/books?all=1")
    assert (answer.status_code, answer.json()["error"]) == (403, "gate_closed")


def test_the_childs_shelf_leaves_archived_books_off_it(
    gated: TestClient, consented: str, engine: sa.Engine
) -> None:
    book_id = gated.post(f"/v1/books?child_id={consented}", json={"subject": "cat"}).json()[
        "book_id"
    ]
    gated.post(f"/v1/books/{book_id}:approve")
    with engine.begin() as connection:
        connection.execute(sa.update(Book).where(Book.book_id == book_id).values(review_state="archived"))
    gated.post("/v1/gate:check", json={"pin": PIN})
    assert gated.get(f"/v1/children/{consented}/books").json()["books"] == []
    gated.post("/v1/gate:check", json={"pin": PIN})
    whole = gated.get(f"/v1/children/{consented}/books?all=1").json()["books"]
    assert [b["review_state"] for b in whole] == ["archived"]
