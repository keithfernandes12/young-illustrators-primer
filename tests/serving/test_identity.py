"""The identity client: the calls it makes, the refusals it translates, and what it never says.

Three groups, and the third is the one that matters most. The first checks that each method builds
the request the provider documents. The second checks that every documented error code becomes a
type the product can act on. The third checks the promises this module makes about secrets: the
key is in a header and not a URL, a token is not in a `repr`, and nothing the provider says about
an address is ever repeated back in an exception.

No test here reaches the network. `Recorder` stands in for the transport, so the REST calls are
checked by reading what they would have sent; `HttpsTransport` itself is checked separately against
a stubbed `urlopen`. There is no tenant to measure against yet, so every string the provider is
expected to send comes from its REST reference, read on 2026-12-06.
"""

from __future__ import annotations

import datetime as dt
import http.client
import io
import json
import traceback
import urllib.error
from collections.abc import Mapping
from typing import Any, Self

import pytest

from primer.serving.identity import (
    API_KEY_ENV,
    BASE_URL,
    TENANT_ENV,
    Account,
    AccountDisabled,
    AccountNotFound,
    Credential,
    EmailAlreadyRegistered,
    FakeIdentity,
    HttpsTransport,
    Identity,
    IdentityError,
    IdentityNotConfigured,
    IdentityUnavailable,
    InvalidCredentials,
    InvalidEmail,
    InvalidToken,
    RestIdentity,
    SignUpNotAllowed,
    TooManyAttempts,
    UnknownIdentityError,
    WeakPassword,
    identity,
)

EMAIL = "a.parent@example.com"
PASSWORD = "correct horse battery staple"
KEY = "AIzaSyTESTKEYTESTKEYTESTKEY"

SIGNED_IN = {"localId": "uid-1", "idToken": "id-tok", "refreshToken": "ref-tok", "expiresIn": "1800"}


class Recorder:
    """A transport that answers with a canned payload and keeps every request it was given."""

    def __init__(self, status: int = 200, payload: Mapping[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self._status = status
        self.answer = payload if payload is not None else SIGNED_IN

    def post(
        self, url: str, body: Mapping[str, Any], headers: Mapping[str, str]
    ) -> tuple[int, Mapping[str, Any]]:
        self.calls.append((url, dict(body), dict(headers)))
        return self._status, self.answer

    @property
    def url(self) -> str:
        return self.calls[-1][0]

    @property
    def body(self) -> dict[str, Any]:
        return self.calls[-1][1]

    @property
    def headers(self) -> dict[str, str]:
        return self.calls[-1][2]


def refusing(code: str) -> Recorder:
    """A transport that refuses with the provider's documented error shape."""
    return Recorder(400, {"error": {"code": 400, "message": code, "errors": [{"message": code}]}})


def client(recorder: Recorder, **kwargs: Any) -> RestIdentity:
    return RestIdentity(KEY, transport=recorder, **kwargs)


# --- the requests the provider documents -------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "method"),
    [
        (lambda c: c.sign_up(EMAIL, PASSWORD), "signUp"),
        (lambda c: c.sign_in(EMAIL, PASSWORD), "signInWithPassword"),
    ],
)
def test_sign_up_and_sign_in_post_where_the_reference_says(call: Any, method: str) -> None:
    recorder = Recorder()
    call(client(recorder))
    assert recorder.url == f"{BASE_URL}/accounts:{method}"
    assert recorder.body == {"email": EMAIL, "password": PASSWORD, "returnSecureToken": True}


def test_the_verification_link_is_the_providers_own() -> None:
    """`VERIFY_EMAIL`, not a code this product invented: that is the whole point of the route."""
    recorder = Recorder(200, {"email": EMAIL})
    client(recorder).send_verification_link("id-tok")
    assert recorder.url == f"{BASE_URL}/accounts:sendOobCode"
    assert recorder.body == {"requestType": "VERIFY_EMAIL", "idToken": "id-tok"}


def test_reading_an_account_asks_for_it_by_token() -> None:
    recorder = Recorder(
        200, {"users": [{"localId": "uid-1", "emailVerified": True, "createdAt": "1484124142000"}]}
    )
    account = client(recorder).account("id-tok")
    assert recorder.url == f"{BASE_URL}/accounts:lookup"
    assert recorder.body == {"idToken": "id-tok"}
    assert account == Account(
        uid="uid-1",
        email_verified=True,
        created_at=dt.datetime(2017, 1, 11, 8, 42, 22, tzinfo=dt.UTC),
    )


@pytest.mark.parametrize(
    "sent",
    [
        {},
        {"emailVerified": False},
        {"emailVerified": "false"},
        {"emailVerified": "no"},
        {"emailVerified": None},
    ],
)
def test_only_a_real_boolean_true_counts_as_verified(sent: dict[str, Any]) -> None:
    """This flag decides whether an unverified parent reaches anything, so it fails closed.

    `bool("false")` is `True`, and the provider omitting the field is the documented case. Either
    one read as "verified" would admit exactly the person it is there to keep out.
    """
    recorder = Recorder(200, {"users": [{"localId": "uid-1", "createdAt": "1484124142000"} | sent]})
    assert client(recorder).account("id-tok").email_verified is False


def test_a_credential_carries_what_a_session_will_need() -> None:
    credential = client(Recorder()).sign_in(EMAIL, PASSWORD)
    assert credential == Credential(
        uid="uid-1", id_token="id-tok", refresh_token="ref-tok", expires_in_s=1800
    )


def test_an_expiry_that_is_not_a_number_is_refused() -> None:
    with pytest.raises(IdentityError, match="documented shape"):
        client(Recorder(200, SIGNED_IN | {"expiresIn": "soon"})).sign_in(EMAIL, PASSWORD)


@pytest.mark.parametrize("users", [{"a": 1}, "abc", 7])
def test_a_users_value_that_is_not_a_list_is_no_account(users: object) -> None:
    with pytest.raises(AccountNotFound):
        client(Recorder(200, {"users": users})).account("id-tok")


def test_the_fake_stamps_accounts_from_its_clock() -> None:
    moment = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC)
    fake = FakeIdentity(now=lambda: moment)
    credential = fake.sign_up(EMAIL, PASSWORD)
    assert fake.account(credential.id_token).created_at == moment


def test_no_tenant_is_sent_unless_one_is_configured() -> None:
    """A `tenantId` on a project that has no tenants is a refusal, so it is absent by default."""
    recorder = Recorder()
    client(recorder).sign_in(EMAIL, PASSWORD)
    assert "tenantId" not in recorder.body


def test_a_configured_tenant_reaches_every_call() -> None:
    recorder = Recorder(200, {"users": [{"localId": "uid-1", "createdAt": "1484124142000"}]})
    tenanted = client(recorder, tenant_id="dev-tenant-1")
    tenanted.send_verification_link("id-tok")
    tenanted.account("id-tok")
    recorder.answer = SIGNED_IN  # the same recorder, two shapes of answer
    tenanted.sign_up(EMAIL, PASSWORD)
    tenanted.sign_in(EMAIL, PASSWORD)
    assert [call[1].get("tenantId") for call in recorder.calls] == ["dev-tenant-1"] * 4


# --- what the key does and does not touch ------------------------------------------------------


def test_the_api_key_travels_in_a_header_and_never_in_the_url() -> None:
    """Google's API-key guidance: a key in `?key=` is a key in every log that records a URL.

    The provider's own examples use the query string. This is the deliberate departure, and it is
    the test that would catch anyone quietly putting it back.
    """
    recorder = Recorder()
    client(recorder).sign_in(EMAIL, PASSWORD)
    assert recorder.headers["x-goog-api-key"] == KEY
    assert KEY not in recorder.url
    assert "key=" not in recorder.url


@pytest.mark.parametrize("base_url", ["http://identitytoolkit.googleapis.com/v1", "ftp://x/v1", "//x/v1"])
def test_the_provider_cannot_be_reached_in_the_clear(base_url: str) -> None:
    """`base_url` is an argument, so the scheme is a caller's choice; a plaintext POST here would
    carry the password and the key."""
    with pytest.raises(IdentityNotConfigured, match="https"):
        RestIdentity(KEY, base_url=base_url, transport=Recorder())


@pytest.mark.parametrize("base_url", ["http://localhost:9099/v1", "http://127.0.0.1:9099/v1"])
def test_an_emulator_on_loopback_is_allowed(base_url: str) -> None:
    """What a provider emulator binds to, and it never leaves the machine."""
    RestIdentity(KEY, base_url=base_url, transport=Recorder())


# --- refusals ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("EMAIL_EXISTS", EmailAlreadyRegistered),
        ("OPERATION_NOT_ALLOWED", SignUpNotAllowed),
        ("TOO_MANY_ATTEMPTS_TRY_LATER", TooManyAttempts),
        ("EMAIL_NOT_FOUND", InvalidCredentials),
        ("INVALID_PASSWORD", InvalidCredentials),
        ("INVALID_LOGIN_CREDENTIALS", InvalidCredentials),
        ("USER_DISABLED", AccountDisabled),
        ("INVALID_ID_TOKEN", InvalidToken),
        ("TOKEN_EXPIRED", InvalidToken),
        ("USER_NOT_FOUND", AccountNotFound),
        ("WEAK_PASSWORD", WeakPassword),
        ("INVALID_EMAIL", InvalidEmail),
    ],
)
def test_every_documented_code_becomes_a_type_the_product_can_act_on(
    code: str, expected: type[IdentityError]
) -> None:
    with pytest.raises(expected):
        client(refusing(code)).sign_in(EMAIL, PASSWORD)


def test_a_missing_address_is_indistinguishable_from_a_wrong_password() -> None:
    """Both are `InvalidCredentials`, so no caller can turn this into an address checker."""
    raised: list[IdentityError] = []
    for code in ("EMAIL_NOT_FOUND", "INVALID_PASSWORD"):
        with pytest.raises(InvalidCredentials) as caught:
            client(refusing(code)).sign_in(EMAIL, PASSWORD)
        raised.append(caught.value)
    missing, wrong = raised
    assert type(missing) is type(wrong)
    # The type alone is not enough. A caller that logs the exception -- which this module invites,
    # because an `IdentityError` is meant to be safe to report -- would otherwise write
    # `EMAIL_NOT_FOUND` for an address with no account and `INVALID_PASSWORD` for one that has it,
    # and one request per candidate address turns the log into an address-confirmation oracle.
    assert str(missing) == str(wrong)
    for rendering in (str(missing), repr(missing), str(wrong), repr(wrong)):
        assert "EMAIL_NOT_FOUND" not in rendering
        assert "INVALID_PASSWORD" not in rendering


def test_a_code_with_detail_appended_still_maps() -> None:
    """`WEAK_PASSWORD : Password should be at least 6 characters` has been this API's shape for
    years, though the reference documents only the bare code. Splitting costs nothing; not
    splitting would turn a known refusal into an unknown one."""
    with pytest.raises(EmailAlreadyRegistered):
        client(refusing("EMAIL_EXISTS : the address is already in use")).sign_up(EMAIL, PASSWORD)


def test_an_unknown_code_is_passed_through_by_name() -> None:
    with pytest.raises(UnknownIdentityError, match="SOMETHING_NEW"):
        client(refusing("SOMETHING_NEW")).sign_in(EMAIL, PASSWORD)


def test_a_refusal_that_is_prose_rather_than_a_code_is_not_repeated() -> None:
    """The message field is the provider's, and prose in it may quote what the parent typed."""
    prose = f"The account for {EMAIL} could not be signed in"
    with pytest.raises(UnknownIdentityError) as raised:
        client(refusing(prose)).sign_in(EMAIL, PASSWORD)
    assert EMAIL not in str(raised.value)
    assert "named no code" in str(raised.value)


def test_a_refusal_with_no_error_object_at_all_still_raises_identity_error() -> None:
    with pytest.raises(UnknownIdentityError):
        client(Recorder(400, {})).sign_in(EMAIL, PASSWORD)


@pytest.mark.parametrize("status", [500, 502, 503])
def test_an_outage_is_unavailable_rather_than_an_unknown_refusal(status: int) -> None:
    """There is nothing about the call to fix, so a caller that backs off and retries should."""
    with pytest.raises(IdentityUnavailable, match=str(status)):
        client(Recorder(status, {"error": {"message": "Internal error encountered."}})).sign_in(
            EMAIL, PASSWORD
        )


def test_a_rejected_api_key_names_itself_through_the_status_field() -> None:
    """The header departure is justified by failing loudly; "named no code" is not loud enough.

    A refusal about the *call* rather than the account carries prose in `message` and a name in
    `status`, which is Google's standard error shape rather than this API's documented one.
    """
    payload = {"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}}
    with pytest.raises(UnknownIdentityError, match="INVALID_ARGUMENT"):
        client(Recorder(400, payload)).sign_in(EMAIL, PASSWORD)


def test_an_unknown_code_cannot_fill_a_log_line() -> None:
    with pytest.raises(UnknownIdentityError) as raised:
        client(refusing("A" * 500)).sign_in(EMAIL, PASSWORD)
    assert len(str(raised.value)) <= 64


def test_an_answer_that_is_not_the_documented_shape_is_an_identity_error() -> None:
    """A `KeyError` escaping this module would be an unhandled crash in whatever called it."""
    with pytest.raises(IdentityError, match="documented shape"):
        client(Recorder(200, {"localId": "uid-1"})).sign_in(EMAIL, PASSWORD)


def test_a_lookup_that_returns_no_users_is_not_an_index_error() -> None:
    with pytest.raises(AccountNotFound):
        client(Recorder(200, {"users": []})).account("id-tok")


@pytest.mark.parametrize("missing", ["localId", "idToken", "refreshToken"])
def test_a_null_where_a_string_belongs_is_refused(missing: str) -> None:
    """`str(None)` is `"None"` -- a uid that looks like a uid, keys a `parents` row, and is the
    same for every account unlucky enough to get it."""
    with pytest.raises(IdentityError, match="documented shape"):
        client(Recorder(200, SIGNED_IN | {missing: None})).sign_in(EMAIL, PASSWORD)


def test_an_empty_uid_is_refused_too() -> None:
    with pytest.raises(IdentityError, match="documented shape"):
        client(Recorder(200, {"users": [{"localId": "", "createdAt": "1484124142000"}]})).account(
            "id-tok"
        )


# --- what an exception may never carry ---------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.sign_up(EMAIL, PASSWORD),
        lambda c: c.sign_in(EMAIL, PASSWORD),
        lambda c: c.send_verification_link("id-tok"),
        lambda c: c.account("id-tok"),
    ],
)
def test_no_refusal_ever_carries_the_address_or_the_password(call: Any) -> None:
    """Whatever the provider says, what comes out of here is safe to log. That is the contract
    that lets the rest of the product treat an `IdentityError` as something it can report."""
    noisy = refusing(f"NOPE: {EMAIL} with password {PASSWORD} was refused")
    with pytest.raises(IdentityError) as raised:
        call(client(noisy))
    for rendering in (str(raised.value), repr(raised.value)):
        assert EMAIL not in rendering
        assert PASSWORD not in rendering


def test_a_credential_does_not_print_its_tokens() -> None:
    """A dataclass prints its fields, and a traceback prints a dataclass."""
    rendering = repr(client(Recorder()).sign_in(EMAIL, PASSWORD))
    assert "id-tok" not in rendering
    assert "ref-tok" not in rendering
    assert "uid-1" in rendering


# --- the transport -----------------------------------------------------------------------------


class _Response:
    def __init__(self, status: int, raw: bytes) -> None:
        self.status = status
        self._raw = raw

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def test_the_transport_sends_json_and_decodes_json(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)
        seen["type"] = request.get_header("Content-type")
        seen["key"] = request.get_header("X-goog-api-key")
        seen["timeout"] = timeout
        return _Response(200, json.dumps(SIGNED_IN).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    status, payload = HttpsTransport(timeout_s=3.0).post(
        f"{BASE_URL}/accounts:signUp", {"email": EMAIL}, {"x-goog-api-key": KEY}
    )
    assert (status, payload) == (200, SIGNED_IN)
    assert seen["type"] == "application/json"
    assert seen["key"] == KEY
    assert seen["timeout"] == 3.0
    assert seen["body"] == {"email": EMAIL}
    # The end of the journey for the header choice: the key reaches the socket in a header and the
    # URL that `urllib` would put in a log or an `HTTPError` carries neither the key nor the address.
    assert KEY not in seen["url"]
    assert EMAIL not in seen["url"]


def test_a_refusal_is_read_rather_than_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """`urllib` raises on a 400; the provider puts the reason in that response's body."""
    body = json.dumps({"error": {"message": "EMAIL_EXISTS"}}).encode()

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        raise urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", http.client.HTTPMessage(), io.BytesIO(body)
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    status, payload = HttpsTransport().post(f"{BASE_URL}/accounts:signUp", {}, {})
    assert status == 400
    assert payload["error"]["message"] == "EMAIL_EXISTS"


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("nodename nor servname provided"),
        TimeoutError("timed out"),
        http.client.RemoteDisconnected("closed without a response"),
        http.client.IncompleteRead(b'{"idToken":"SECRET'),
        ConnectionResetError("reset by peer"),
    ],
    ids=["dns", "timeout", "disconnected", "truncated", "reset"],
)
def test_every_way_the_network_fails_is_an_identity_error(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Callers handle `IdentityError`; anything else reaching them is an unhandled crash.

    `URLError` alone is not enough. `urllib` wraps only the sending of the request, so a timeout
    waiting for the answer, a dropped connection and a truncated body -- the three most ordinary
    ways a cloud service fails -- all escape a caller that catches only what this layer promises.
    """

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        raise failure

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(IdentityUnavailable):
        HttpsTransport().post(f"{BASE_URL}/accounts:signUp", {}, {})


def test_a_truncated_answer_keeps_no_token_on_the_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bytes of a half-read answer can hold an ID token, so they are not kept as `__context__`."""

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        raise http.client.IncompleteRead(b'{"idToken":"SECRET-TOKEN')

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(IdentityUnavailable) as raised:
        HttpsTransport().post(f"{BASE_URL}/accounts:signUp", {}, {})
    assert raised.value.__context__ is None
    assert "SECRET-TOKEN" not in "".join(
        traceback.format_exception(type(raised.value), raised.value, raised.value.__traceback__)
    )


def test_an_answer_that_is_not_json_is_an_identity_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A proxy or a captive portal answers HTML with a 200, which must not become a `ValueError`."""

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        return _Response(200, b"<html>signed in</html>")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(IdentityUnavailable):
        HttpsTransport().post(f"{BASE_URL}/accounts:signUp", {}, {})


@pytest.mark.parametrize(
    "raw", [b'{"idToken":"SECRET-TOKEN-ABC" oops', b"\xff\xfe{}", b'["a list"]']
)
def test_an_undecodable_answer_keeps_no_body_on_the_exception(
    monkeypatch: pytest.MonkeyPatch, raw: bytes
) -> None:
    """Truncated JSON, invalid UTF-8 and a non-object are all `IdentityUnavailable`, and none keeps
    the body (which can hold a token) as `__context__`."""
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: _Response(200, raw))
    with pytest.raises(IdentityUnavailable) as raised:
        HttpsTransport().post(f"{BASE_URL}/accounts:signUp", {}, {})
    assert raised.value.__context__ is None


# --- the factory -------------------------------------------------------------------------------


def test_the_factory_refuses_to_start_without_a_key() -> None:
    with pytest.raises(IdentityNotConfigured, match=API_KEY_ENV):
        identity()


def test_a_blank_key_is_a_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exported-but-empty variable is what a half-finished `.env` leaves behind."""
    monkeypatch.setenv(API_KEY_ENV, "   ")
    with pytest.raises(IdentityNotConfigured):
        identity()


def test_the_factory_never_hands_back_a_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    """`db.py` falls back to a local database; the equivalent here would accept any password."""
    monkeypatch.setenv(API_KEY_ENV, KEY)
    assert isinstance(identity(), RestIdentity)


def test_the_factory_passes_a_configured_tenant_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEY_ENV, KEY)
    monkeypatch.setenv(TENANT_ENV, "dev-tenant-1")
    recorder = Recorder()
    identity(transport=recorder).sign_in(EMAIL, PASSWORD)
    assert recorder.body["tenantId"] == "dev-tenant-1"


# --- the fake ----------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [lambda: RestIdentity(KEY, transport=Recorder()), FakeIdentity])
def test_both_implementations_satisfy_the_protocol(make: Any) -> None:
    """The fake is only useful above this layer if it is substitutable for the real one.

    This checks only that the four names exist and are callable: `runtime_checkable` cannot see a
    signature, so a class whose `account()` took no token would pass. The signatures are checked
    by the two annotated assignments under `if TYPE_CHECKING` in `identity.py`, which `mypy src`
    runs and a test could not -- CI type-checks `src`, not `tests`.
    """
    assert isinstance(make(), Identity)


@pytest.mark.parametrize(
    ("email", "password", "expected"),
    [
        ("not-an-address", PASSWORD, InvalidEmail),
        ("no-dot@example", PASSWORD, InvalidEmail),
        (EMAIL, "short", WeakPassword),
    ],
)
def test_the_fake_refuses_what_the_provider_would_refuse(
    email: str, password: str, expected: type[IdentityError]
) -> None:
    """A fake that accepts what production rejects is worse than no fake: a sign-up test above
    this layer would pass on an address and a password the provider would never have taken."""
    with pytest.raises(expected):
        FakeIdentity().sign_up(email, password)


def test_the_fake_refuses_a_second_account_for_one_address() -> None:
    fake = FakeIdentity()
    fake.sign_up(EMAIL, PASSWORD)
    with pytest.raises(EmailAlreadyRegistered):
        fake.sign_up(EMAIL, "another password")


def test_the_fake_refuses_the_wrong_password() -> None:
    fake = FakeIdentity()
    fake.sign_up(EMAIL, PASSWORD)
    with pytest.raises(InvalidCredentials):
        fake.sign_in(EMAIL, "not it")


def test_the_fake_starts_an_account_unverified_and_verifies_on_the_click() -> None:
    """The two states S3b has to tell apart, without a tenant or a mailbox."""
    fake = FakeIdentity()
    credential = fake.sign_up(EMAIL, PASSWORD)
    fake.send_verification_link(credential.id_token)
    assert fake.links_sent == [EMAIL]
    assert fake.account(credential.id_token).email_verified is False
    fake.verify(credential.uid)
    assert fake.account(credential.id_token).email_verified is True


def test_the_fake_rejects_a_token_it_never_issued() -> None:
    with pytest.raises(InvalidToken):
        FakeIdentity().account("made up")


def test_the_fake_gives_each_sign_in_its_own_token() -> None:
    """Two sessions for one parent, which is what signing in on a second device looks like."""
    fake = FakeIdentity()
    first = fake.sign_up(EMAIL, PASSWORD)
    second = fake.sign_in(EMAIL, PASSWORD)
    assert first.id_token != second.id_token
    assert fake.account(first.id_token).uid == fake.account(second.id_token).uid
