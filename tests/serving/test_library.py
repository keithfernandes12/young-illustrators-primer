"""Children routes: who may list them, who may add one, and whose they are.

These run against a **migrated database with real session and gate cookies**, not a stubbed
session, because the thing most worth proving is an authorisation rule and a stub would prove the
stub. The fixture chain is `tests/serving/test_gate.py`'s, for the same reason.

The rule under test throughout: a `child_id` is a claim, not a fact. A session says *a* parent is
here, never that this child is theirs.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from primer.serving import accounts, gate, library
from primer.serving.identity import FakeIdentity
from primer.serving.models import Child, Consent, Settings
from primer.story.interface import Story, StoryRequest

EMAIL = "a.parent@example.com"
OTHER_EMAIL = "another.parent@example.com"
PASSWORD = "correct horse"
PIN = "2468"
WHEN = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)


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
    assert client.post("/v1/children", json={"nickname": "Bo", "age": 5}).status_code == 403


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
