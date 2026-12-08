"""The route that hands a child's own drawing back to their own screen.

Every test here is about one question: **may this caller see these bytes?** The route is the only
one in the product that serves a child's own contribution, so the interesting cases are the
refusals, and a refusal that leaks "this exists" is as much a failure as one that serves the
image.

The database is migrated and the sign-in is real, as in `test_library.py`: the rule under test is
authorisation, and a stubbed session would prove the stub.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from primer.serving import accounts, gate, library, media
from primer.serving.identity import FakeIdentity
from primer.serving.models import Child, Drawing
from primer.serving.objects import FakeObjectStore, StorageFailed

WHEN = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)
EMAIL = "someone@example.invalid"
OTHER_EMAIL = "another@example.invalid"
PASSWORD = "a-good-password"
PIN = "2468"

#: A one-pixel PNG. `media_type_for` recognises it, which is what the route serves it as.
PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00"
    b"IEND\xaeB`\x82"
)


@pytest.fixture
def engine(migrated: str) -> Iterator[sa.Engine]:
    made = sa.create_engine(migrated)
    yield made
    made.dispose()


@pytest.fixture
def provider() -> FakeIdentity:
    return FakeIdentity()


@pytest.fixture
def store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def client(
    engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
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
        background=lambda work: work(),
    )
    media.register(app, engine=lambda: engine, store=lambda: store, now=lambda: WHEN)
    with TestClient(app) as made:
        yield made


def _sign_up(made: TestClient, provider: FakeIdentity, email: str) -> None:
    made.post("/v1/accounts", json={"email": email, "password": PASSWORD})
    for uid in list(provider._uids.values()):
        provider.verify(uid)
    assert made.post("/v1/sessions", json={"email": email, "password": PASSWORD}).status_code == 200
    made.put("/v1/gate/pin", json={"pin": PIN})
    made.post("/v1/gate:check", json={"pin": PIN})


def _a_child(made: TestClient) -> str:
    child_id: str = made.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    made.post(f"/v1/children/{child_id}:grantConsent", json={})
    return child_id


def _a_drawing(engine: sa.Engine, store: FakeObjectStore, child_id: str) -> str:
    """A stored drawing, written the way `/v1/drawings` writes one."""
    drawing_id = uuid.uuid4().hex
    name = store.put("drawings", "image/png", PNG)
    with engine.begin() as connection:
        connection.execute(
            sa.insert(Drawing).values(
                drawing_id=drawing_id,
                child_id=child_id,
                image_object=name,
                content_hash=uuid.uuid4().hex,
                analysis={},
                status="active",
                created_at=WHEN,
            )
        )
    return drawing_id


# --- the happy path -------------------------------------------------------------------------


def test_a_parent_sees_their_own_childs_drawing(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    _sign_up(client, provider, EMAIL)
    drawing_id = _a_drawing(engine, store, _a_child(client))
    answer = client.get(f"/v1/media/drawings/{drawing_id}")
    assert answer.status_code == 200
    assert answer.content == PNG


def test_the_type_is_sniffed_from_the_bytes(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    """Not read back from the object's stored metadata, which a later writer could set."""
    _sign_up(client, provider, EMAIL)
    drawing_id = _a_drawing(engine, store, _a_child(client))
    assert client.get(f"/v1/media/drawings/{drawing_id}").headers["content-type"] == "image/png"


def test_a_childs_drawing_is_never_cached_beyond_the_tab(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    _sign_up(client, provider, EMAIL)
    drawing_id = _a_drawing(engine, store, _a_child(client))
    headers = client.get(f"/v1/media/drawings/{drawing_id}").headers
    assert headers["cache-control"] == "private, no-store"
    assert headers["x-content-type-options"] == "nosniff"


# --- the refusals, which are the point ---------------------------------------------------------


def test_a_drawing_needs_a_session(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    _sign_up(client, provider, EMAIL)
    drawing_id = _a_drawing(engine, store, _a_child(client))
    client.delete("/v1/sessions")
    assert client.get(f"/v1/media/drawings/{drawing_id}").status_code == 401


def test_one_parent_never_sees_another_parents_childs_drawing(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    """The whole reason this module exists as its own file.

    404, not 403: a caller who may not read a drawing must not learn that it exists.
    """
    _sign_up(client, provider, EMAIL)
    drawing_id = _a_drawing(engine, store, _a_child(client))

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    refusal = client.get(f"/v1/media/drawings/{drawing_id}")
    assert refusal.status_code == 404
    assert refusal.json()["error"] == "no_drawing"


def test_a_drawing_that_does_not_exist_answers_the_same_way(
    client: TestClient, provider: FakeIdentity
) -> None:
    _sign_up(client, provider, EMAIL)
    assert client.get(f"/v1/media/drawings/{uuid.uuid4().hex}").status_code == 404


def test_a_row_whose_object_is_gone_is_not_an_error(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    """A withdrawn drawing leaves the book standing; the page simply has no picture."""
    _sign_up(client, provider, EMAIL)
    drawing_id = _a_drawing(engine, store, _a_child(client))
    store.objects.clear()
    assert client.get(f"/v1/media/drawings/{drawing_id}").status_code == 404


def test_a_store_that_will_not_answer_is_a_502(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    _sign_up(client, provider, EMAIL)
    drawing_id = _a_drawing(engine, store, _a_child(client))
    store.get_fails = StorageFailed("nope")
    answer = client.get(f"/v1/media/drawings/{drawing_id}")
    assert answer.status_code == 502
    assert answer.json()["error"] == "media_error"


def test_the_route_is_off_without_a_bucket(
    engine: sa.Engine, provider: FakeIdentity
) -> None:
    app = FastAPI()
    accounts.register(
        app,
        provider=lambda: provider,
        engine=lambda: engine,
        now=lambda: WHEN,
        secure_cookie=False,
    )
    gate.register(app, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False)
    media.register(app, engine=lambda: engine, store=lambda: None, now=lambda: WHEN)
    with TestClient(app) as made:
        _sign_up(made, provider, EMAIL)
        answer = made.get(f"/v1/media/drawings/{uuid.uuid4().hex}")
    assert answer.status_code == 503
    assert answer.json()["error"] == "media_unavailable"


# --- the book carries its drawing ----------------------------------------------------------


def test_a_book_points_at_the_drawing_it_was_made_from(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    """The link that was missing: every book was written with `drawing_id=None`."""
    _sign_up(client, provider, EMAIL)
    child_id = _a_child(client)
    drawing_id = _a_drawing(engine, store, child_id)
    book_id = client.post(
        f"/v1/books?child_id={child_id}", json={"subject": "apple", "drawing_id": drawing_id}
    ).json()["book_id"]
    assert client.get(f"/v1/books/{book_id}").json()["drawing_ref"] == (
        f"/v1/media/drawings/{drawing_id}"
    )


def test_the_shelf_carries_it_too(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    """A pending tile shows the child's own drawing, which is all it may show."""
    _sign_up(client, provider, EMAIL)
    child_id = _a_child(client)
    drawing_id = _a_drawing(engine, store, child_id)
    client.post(
        f"/v1/books?child_id={child_id}", json={"subject": "apple", "drawing_id": drawing_id}
    )
    shelf = client.get(f"/v1/children/{child_id}/books").json()["books"]
    assert shelf[0]["drawing_ref"] == f"/v1/media/drawings/{drawing_id}"


def test_a_book_may_still_be_made_without_a_drawing(
    client: TestClient, provider: FakeIdentity
) -> None:
    _sign_up(client, provider, EMAIL)
    child_id = _a_child(client)
    book_id = client.post(f"/v1/books?child_id={child_id}", json={"subject": "apple"}).json()[
        "book_id"
    ]
    assert client.get(f"/v1/books/{book_id}").json()["drawing_ref"] is None


def test_a_book_cannot_claim_another_childs_drawing(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    """The id is a claim in a request body, so it is checked before it is written.

    Without this a parent could attach another child's drawing to their own child's book, and
    the media route would then serve it to them -- the ownership check defeated by one write.
    """
    _sign_up(client, provider, EMAIL)
    theirs = _a_drawing(engine, store, _a_child(client))

    client.delete("/v1/sessions")
    _sign_up(client, provider, OTHER_EMAIL)
    mine = _a_child(client)
    refusal = client.post(
        f"/v1/books?child_id={mine}", json={"subject": "apple", "drawing_id": theirs}
    )
    assert refusal.status_code == 404
    assert refusal.json()["error"] == "no_drawing"


def test_a_book_cannot_claim_a_sibling_drawing_either(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, store: FakeObjectStore
) -> None:
    """Both children are this parent's, and it is still refused.

    The rule is the drawing belongs to *this child*, not to this household: a book's pictures
    are the pictures its own child drew.
    """
    _sign_up(client, provider, EMAIL)
    first = _a_child(client)
    drawing_id = _a_drawing(engine, store, first)
    second = client.post("/v1/children", json={"nickname": "Kit", "age": 5}).json()["child_id"]
    client.post(f"/v1/children/{second}:grantConsent", json={})

    refusal = client.post(
        f"/v1/books?child_id={second}", json={"subject": "apple", "drawing_id": drawing_id}
    )
    assert refusal.status_code == 404


def test_the_drawing_outlives_nothing_it_should_not(engine: sa.Engine) -> None:
    """`Child` is imported for this: the join is on the child, so the rule follows the profile.

    A sanity check on the schema rather than the route: if `drawings.child_id` ever stopped
    being a foreign key to `children`, every ownership check above would still pass while
    meaning nothing.
    """
    assert Drawing.__table__.c.child_id.foreign_keys
    assert {fk.column.table.name for fk in Drawing.__table__.c.child_id.foreign_keys} == {
        Child.__table__.name
    }
