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
from primer.serving.models import Child, Settings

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


@pytest.fixture
def client(engine: sa.Engine, provider: FakeIdentity) -> Iterator[TestClient]:
    app = FastAPI()
    accounts.register(
        app,
        provider=lambda: provider,
        engine=lambda: engine,
        now=lambda: WHEN,
        secure_cookie=False,
    )
    gate.register(app, engine=lambda: engine, now=lambda: WHEN, secure_cookie=False)
    library.register(app, engine=lambda: engine, now=lambda: WHEN)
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
