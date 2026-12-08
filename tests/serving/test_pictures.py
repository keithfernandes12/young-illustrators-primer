"""A book's pictures: made page by page behind the gate, seen by a child only once approved.

The rule under test is the owner's decision of 2026-12-08 (`mvp-cloud-deploy` Decisions): with
KAN-94 unbuilt, no generated picture reaches a child before a parent has seen it, and approving a
book approves its pictures with it. So most of these tests are refusals, and the ones that matter
most are the races -- a picture that lands after the parent approved, or after a rewrite.

As in `test_media.py`, the database is migrated and the sign-in and gate are real; only the worker
and the bucket are fakes.
"""

from __future__ import annotations

import datetime as dt
import email.message
import io
import urllib.error
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from primer.illustration.client import PageClient
from primer.illustration.interface import Illustration
from primer.serving import accounts, gate, library, media, pictures
from primer.serving.identity import FakeIdentity
from primer.serving.models import Book, Drawing, Page
from primer.serving.objects import FakeObjectStore

WHEN = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)
EMAIL = "someone@example.invalid"
OTHER_EMAIL = "another@example.invalid"
PASSWORD = "a-good-password"
PIN = "2468"
DRAWINGS = "drawings-bucket"
PAGES = "pages-bucket"
SHA = "a" * 64

PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00"
    b"IEND\xaeB`\x82"
)


@dataclass
class FakePainter:
    """Stands in for `PageClient`: stores a page in the pages bucket and answers its reference."""

    store: FakeObjectStore
    bucket: str = PAGES
    calls: list[dict[str, Any]] = field(default_factory=list)
    fails: Exception | None = None
    #: Runs during the call, to stage what happens while a page is being drawn.
    meanwhile: Callable[[], None] | None = None

    def illustrate(
        self, page_index: int, page_text: str, style: str, *, drawing_ref: str, subject: str | None = None
    ) -> Illustration:
        self.calls.append(
            {"page_index": page_index, "page_text": page_text, "style": style,
             "drawing_ref": drawing_ref, "subject": subject}
        )
        if self.meanwhile is not None:
            self.meanwhile()
        if self.fails is not None:
            raise self.fails
        name = f"pages/{uuid.uuid4().hex}.png"
        self.store.objects[name] = ("image/png", PNG)
        return Illustration(
            page_index=page_index,
            image_ref=f"gs://{self.bucket}/{name}",
            alt_text="a picture",
            conditioned_on_sketch=True,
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
def drawings() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def pages() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def painter(pages: FakeObjectStore) -> FakePainter:
    return FakePainter(pages)


def _app(
    engine: sa.Engine,
    provider: FakeIdentity,
    drawings: FakeObjectStore,
    pages: FakeObjectStore,
    painter: FakePainter | None,
) -> FastAPI:
    app = FastAPI()
    accounts.register(
        app, provider=lambda: provider, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False
    )
    gate.register(app, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False)
    library.register(app, engine=lambda: engine, now=lambda: WHEN, background=lambda work: work())
    media.register(app, engine=lambda: engine, store=lambda: drawings, now=lambda: WHEN)
    pictures.register(
        app,
        environ={"DRAWINGS_BUCKET": DRAWINGS, "ILLUSTRATIONS_BUCKET": PAGES},
        engine=lambda: engine,
        painter=lambda: painter,
        pages=lambda: pages,
        now=lambda: WHEN,
    )
    return app


@pytest.fixture
def client(
    engine: sa.Engine,
    provider: FakeIdentity,
    drawings: FakeObjectStore,
    pages: FakeObjectStore,
    painter: FakePainter,
) -> Iterator[TestClient]:
    with TestClient(_app(engine, provider, drawings, pages, painter)) as made:
        yield made


def _sign_up(made: TestClient, provider: FakeIdentity, email: str) -> None:
    made.post("/v1/accounts", json={"email": email, "password": PASSWORD})
    for uid in list(provider._uids.values()):
        provider.verify(uid)
    assert made.post("/v1/sessions", json={"email": email, "password": PASSWORD}).status_code == 200
    made.put("/v1/gate/pin", json={"pin": PIN})
    made.post("/v1/gate:check", json={"pin": PIN})


def _drawing(engine: sa.Engine, store: FakeObjectStore, child_id: str) -> tuple[str, str]:
    """A stored drawing, written as `/v1/drawings` writes one: its id and its object name."""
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
    return drawing_id, name


def _book(
    made: TestClient, engine: sa.Engine, store: FakeObjectStore, *, drawing: bool = True
) -> tuple[str, str]:
    """A finished book awaiting review, made from a drawing: its id and the drawing's name."""
    child_id: str = made.post("/v1/children", json={"nickname": "Bo", "age": 5}).json()["child_id"]
    made.post(f"/v1/children/{child_id}:grantConsent", json={})
    body: dict[str, str] = {"subject": "apple"}
    name = ""
    if drawing:
        body["drawing_id"], name = _drawing(engine, store, child_id)
    book_id: str = made.post(f"/v1/books?child_id={child_id}", json=body).json()["book_id"]
    assert made.get(f"/v1/books/{book_id}").json()["review_state"] == "awaiting_review"
    return book_id, name


def _illustrate(made: TestClient, book_id: str, idx: int = 0) -> Any:
    return made.post(f"/v1/books/{book_id}/pages/{idx}:illustrate")


def _stored(engine: sa.Engine, book_id: str, idx: int = 0) -> str | None:
    with engine.begin() as connection:
        return connection.execute(
            sa.select(Page.illustration_object).where(Page.book_id == book_id, Page.idx == idx)
        ).scalar_one()


# --- making a picture -----------------------------------------------------------------------


def test_a_parent_reviewing_a_book_gets_a_picture_for_a_page(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    answer = _illustrate(client, book_id)
    assert answer.status_code == 200
    assert answer.json() == {
        "page_index": 0,
        "image_ref": f"/v1/media/pages/{book_id}/0",
        "alt_text": "a picture",
    }
    picture = client.get(f"/v1/media/pages/{book_id}/0")
    assert picture.status_code == 200
    assert picture.content == PNG
    assert picture.headers["cache-control"] == "private, no-store"


def test_the_worker_is_asked_for_this_page_from_this_childs_drawing(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, drawing_name = _book(client, engine, drawings)
    first_page = client.get(f"/v1/books/{book_id}").json()["story"]["pages"][0]
    _illustrate(client, book_id)
    assert painter.calls == [
        {
            "page_index": 0,
            "page_text": first_page,
            "style": "crayon",
            "drawing_ref": f"gs://{DRAWINGS}/{drawing_name}",
            "subject": "apple",
        }
    ]


def test_a_page_already_drawn_costs_nothing_the_second_time(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    first = _illustrate(client, book_id).json()
    assert _illustrate(client, book_id).json() == first
    assert len(painter.calls) == 1


def test_the_book_and_the_review_queue_list_the_pictures(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    assert client.get(f"/v1/books/{book_id}").json()["illustrations"] == []
    _illustrate(client, book_id)
    expected = [{"page_index": 0, "image_ref": f"/v1/media/pages/{book_id}/0", "alt_text": "a picture"}]
    assert client.get(f"/v1/books/{book_id}").json()["illustrations"] == expected
    assert client.get("/v1/reviews").json()["reviews"][0]["illustrations"] == expected


# --- who may make one -------------------------------------------------------------------------


def test_signed_out_is_refused_before_anything_is_read(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    client.cookies.clear()
    assert _illustrate(client, book_id).status_code == 401
    assert painter.calls == []


def test_the_childs_side_of_the_gate_cannot_make_a_picture(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    """Signed in with the gate shut is the child holding the tablet."""
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    client.delete("/v1/gate")
    refusal = _illustrate(client, book_id)
    assert refusal.status_code == 403
    assert refusal.json()["error"] == "gate_closed"
    assert painter.calls == []


def test_another_parents_book_is_a_404(
    engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore, pages: FakeObjectStore,
    painter: FakePainter,
) -> None:
    app = _app(engine, provider, drawings, pages, painter)
    with TestClient(app) as mine, TestClient(app) as theirs:
        _sign_up(mine, provider, EMAIL)
        book_id, _ = _book(mine, engine, drawings)
        _sign_up(theirs, provider, OTHER_EMAIL)
        assert _illustrate(theirs, book_id).status_code == 404
        _illustrate(mine, book_id)
        assert theirs.get(f"/v1/media/pages/{book_id}/0").status_code == 404
    assert len(painter.calls) == 1


def test_an_approved_books_pictures_are_not_changed(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    """What the parent approved is what the child sees; nothing is drawn after."""
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    client.post(f"/v1/books/{book_id}:approve")
    refusal = _illustrate(client, book_id)
    assert refusal.status_code == 409
    assert refusal.json()["error"] == "not_in_review"
    assert painter.calls == []


def test_a_book_with_no_drawing_has_nothing_to_draw_from(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings, drawing=False)
    refusal = _illustrate(client, book_id)
    assert refusal.status_code == 409
    assert refusal.json()["error"] == "no_drawing"
    assert painter.calls == []


def test_a_page_past_the_end_is_a_404(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    assert _illustrate(client, book_id, 999).status_code == 404
    assert painter.calls == []


def test_switched_off_without_a_worker(
    engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore, pages: FakeObjectStore,
) -> None:
    with TestClient(_app(engine, provider, drawings, pages, None)) as made:
        _sign_up(made, provider, EMAIL)
        book_id, _ = _book(made, engine, drawings)
        refusal = _illustrate(made, book_id)
    assert refusal.status_code == 503
    assert refusal.json()["error"] == "illustrator_unavailable"


# --- who may see one --------------------------------------------------------------------------


def test_the_child_sees_a_picture_only_once_the_book_is_approved(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
) -> None:
    """KAN-94 is not built, so the parent's approval is what stands between a child and a picture."""
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    _illustrate(client, book_id)
    client.delete("/v1/gate")
    refusal = client.get(f"/v1/media/pages/{book_id}/0")
    assert refusal.status_code == 403
    assert refusal.json()["error"] == "gate_closed"

    client.post("/v1/gate:check", json={"pin": PIN})
    client.post(f"/v1/books/{book_id}:approve")
    client.delete("/v1/gate")
    assert client.get(f"/v1/media/pages/{book_id}/0").content == PNG


def test_a_page_with_no_picture_is_a_404(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    assert client.get(f"/v1/media/pages/{book_id}/0").status_code == 404


# --- the races --------------------------------------------------------------------------------


def test_a_picture_that_lands_after_approval_is_not_attached(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    """The parent approved without this picture, so the child must never see it."""
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)

    def approve() -> None:
        with engine.begin() as connection:
            connection.execute(
                sa.update(Book).where(Book.book_id == book_id).values(review_state="approved")
            )

    painter.meanwhile = approve
    refusal = _illustrate(client, book_id)
    assert refusal.status_code == 409
    assert refusal.json()["error"] == "book_changed"
    assert _stored(engine, book_id) is None


def test_a_picture_drawn_for_words_a_rewrite_replaced_is_not_attached(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)

    def rewrite() -> None:
        with engine.begin() as connection:
            connection.execute(
                sa.update(Page).where(Page.book_id == book_id, Page.idx == 0).values(text="new words")
            )

    painter.meanwhile = rewrite
    assert _illustrate(client, book_id).json()["error"] == "book_changed"
    assert _stored(engine, book_id) is None


def test_a_rewrite_that_bumps_the_revision_also_drops_the_picture(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)

    def bump() -> None:
        with engine.begin() as connection:
            connection.execute(sa.update(Book).where(Book.book_id == book_id).values(revision=1))

    painter.meanwhile = bump
    assert _illustrate(client, book_id).json()["error"] == "book_changed"
    assert _stored(engine, book_id) is None


def test_when_two_requests_draw_one_page_the_first_stands(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)

    def other_request_wins() -> None:
        with engine.begin() as connection:
            connection.execute(
                sa.update(Page)
                .where(Page.book_id == book_id, Page.idx == 0)
                .values(illustration_object="pages/first.png", alt_text="first")
            )

    painter.meanwhile = other_request_wins
    answer = _illustrate(client, book_id)
    assert answer.status_code == 200
    assert answer.json()["alt_text"] == "first"
    assert _stored(engine, book_id) == "pages/first.png"


# --- what the worker says -------------------------------------------------------------------


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://worker", code, "refused", email.message.Message(), io.BytesIO())


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (_http_error(503), 503, "illustrator_unavailable"),
        (_http_error(401), 502, "illustrator_denied"),
        (_http_error(500), 502, "illustrator_error"),
        (TimeoutError(), 504, "illustrator_timeout"),
        (urllib.error.URLError(ConnectionRefusedError()), 503, "illustrator_unavailable"),
        (ValueError("worker returned a different model version"), 502, "illustrator_error"),
    ],
)
def test_a_worker_failure_is_a_fixed_answer_and_leaves_the_book_as_it_was(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter, error: Exception, status: int, code: str,
) -> None:
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    painter.fails = error
    answer = _illustrate(client, book_id)
    assert answer.status_code == status
    assert answer.json()["error"] == code
    assert _stored(engine, book_id) is None
    assert client.get(f"/v1/books/{book_id}").json()["review_state"] == "awaiting_review"


def test_a_page_stored_outside_the_pages_bucket_is_refused(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, drawings: FakeObjectStore,
    painter: FakePainter,
) -> None:
    """A worker pointed at the wrong bucket must not make this service read from it."""
    _sign_up(client, provider, EMAIL)
    book_id, _ = _book(client, engine, drawings)
    painter.bucket = "yip-models"
    answer = _illustrate(client, book_id)
    assert answer.status_code == 502
    assert _stored(engine, book_id) is None


# --- settings ---------------------------------------------------------------------------------


def test_no_worker_url_means_no_client() -> None:
    assert pictures.page_client_from({}) is None


def test_a_configured_worker_gets_the_canonical_audience_and_the_timeout() -> None:
    client = pictures.page_client_from(
        {
            "ILLUSTRATION_WORKER_URL": "https://tag---yip-illustrate-x-uc.a.run.app",
            "ILLUSTRATION_WORKER_AUDIENCE": "https://yip-illustrate-x-uc.a.run.app",
            "ILLUSTRATION_CONFIG_SHA256": SHA,
            "ILLUSTRATION_TIMEOUT_S": "120",
        }
    )
    assert isinstance(client, PageClient)
    assert client.audience == "https://yip-illustrate-x-uc.a.run.app"
    assert client.timeout == 120
    default = pictures.page_client_from(
        {
            "ILLUSTRATION_WORKER_URL": "https://yip-illustrate-x-uc.a.run.app",
            "ILLUSTRATION_CONFIG_SHA256": SHA,
        }
    )
    assert isinstance(default, PageClient)
    assert default.timeout == 240


@pytest.mark.parametrize(
    "overrides",
    [
        {"ILLUSTRATION_CONFIG_SHA256": "not-a-hash"},
        {"ILLUSTRATION_TIMEOUT_S": "300"},
        {"ILLUSTRATION_TIMEOUT_S": "soon"},
        {"ILLUSTRATION_WORKER_URL": "https://tag---yip-illustrate-x-uc.a.run.app"},
    ],
)
def test_a_malformed_setting_fails_at_startup(overrides: dict[str, str]) -> None:
    settings = {
        "ILLUSTRATION_WORKER_URL": "https://yip-illustrate-x-uc.a.run.app",
        "ILLUSTRATION_CONFIG_SHA256": SHA,
        **overrides,
    }
    with pytest.raises(ValueError):
        pictures.page_client_from(settings)

