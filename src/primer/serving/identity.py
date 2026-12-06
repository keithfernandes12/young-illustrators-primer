"""Talking to the identity provider, which is the only holder of a parent's credential.

`app-store-postgres-and-identity-platform` decided that no password, no password hash and no email
address lives in this product's schema; `src/primer/serving/models.py` is where that absence is
enforced. This module is the other half: the one place that *does* handle an address and a
password, for as long as it takes to hand them to Google and forget them.

**Why the server makes these calls and not the browser.** The alternative was the web SDK, which
reaches Google's own origins from the page. The app's CSP is `connect-src 'self'`, and `app/js/api.js`
asserts in as many words that there is no second origin on a child's screen; there is also no npm in
this repo, so the SDK would have to be vendored by hand and re-vendored on every update. The product
owner chose the server-side route on 2026-12-06. The cost is real and is stated here rather than
hidden: a password now crosses this process on its way to Google. It is never written down — not to
a log, not to the database, not into an exception — but it is in memory for the length of a call,
which is one more place than the SDK route would have put it.

**What is deliberately not here.** No JWT verification, and so no `google-auth` and no
`firebase-admin`. On this route an ID token is handed to us by Google over TLS in the body of a call
we made; it never arrives from a browser claiming to have one. Verifying a signature on a token we
just received from its issuer proves nothing that TLS has not already proved. The day a token does
arrive from a browser -- a mobile client, say -- that changes, and this docstring is the thing to
come back to.

**Errors never name the person.** A provider error is re-raised as one of the types below carrying
the provider's own code and nothing else: no address, no password, no token. `_failure` drops any
detail the provider appends to a code, and refuses to pass through a "code" that is not shaped like
one, because the message field is the provider's and this product cannot promise what it contains.

One limit worth knowing: a password lives in a local variable while a call is in flight, so a
crash reporter configured to dump frame locals would see it. Nothing in this repo does that, and
`logging.exception` does not. It is the residue of the route the owner chose.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import secrets
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

#: The Identity Toolkit v1 REST surface, which is what Identity Platform exposes.
BASE_URL = "https://identitytoolkit.googleapis.com/v1"

#: The browser API key for the Identity Platform project. It identifies the project; it is not a
#: secret in the sense a password is (a web app ships it), but it is still kept out of URLs.
API_KEY_ENV = "PRIMER_IDENTITY_API_KEY"

#: Optional. Set only when the project uses Identity Platform *tenants* and this environment is
#: one of them; unset, every call is against the project itself.
TENANT_ENV = "PRIMER_IDENTITY_TENANT"

#: Long enough for a mail-sending call on a slow day, short enough that a parent waiting on a
#: sign-in is not left staring at a page.
TIMEOUT_S = 10.0

#: A provider error code: capitals, digits and underscores. Anything else in the message field is
#: not a code, so it is not repeated back -- see `_failure`.
CODE = re.compile(r"^[A-Z][A-Z0-9_]*$")


class IdentityError(Exception):
    """Something the identity provider refused or could not do.

    Carries a provider error code at most. Never an address, a password or a token: several tests
    in `tests/serving/test_identity.py` exist only to keep that true.
    """


class IdentityNotConfigured(IdentityError):
    """No API key in the environment, so there is no provider to talk to."""


class EmailAlreadyRegistered(IdentityError):
    """That address already has an account."""


class SignUpNotAllowed(IdentityError):
    """The project has email/password sign-up turned off."""


class InvalidCredentials(IdentityError):
    """The address and password together did not sign anybody in.

    One type for "no such address" and for "wrong password" on purpose. Telling the two apart is
    how an address list gets confirmed, and the caller has no use for the difference.
    """


class AccountDisabled(IdentityError):
    """An administrator disabled this account at the provider."""


class TooManyAttempts(IdentityError):
    """The provider is rate-limiting this caller."""


class InvalidToken(IdentityError):
    """The ID token was rejected: wrong, expired, or for another project."""


class AccountNotFound(IdentityError):
    """The token was readable but names no account the provider still has."""


class IdentityUnavailable(IdentityError):
    """The provider could not be reached, or answered something that was not JSON."""


class UnknownIdentityError(IdentityError):
    """A refusal whose code this module does not know. The code is in the message."""


#: Documented on the provider's REST reference, read 2026-12-06. Taken from documentation and not
#: measured: no tenant exists yet to measure against (`docs/plans/app-database.md`, S3a).
#: `INVALID_LOGIN_CREDENTIALS` is the exception -- it is *not* on that page, but it is what a
#: project with email-enumeration protection returns in place of `EMAIL_NOT_FOUND` and
#: `INVALID_PASSWORD`, so leaving it out would turn the protected setting into an unknown error.
ERRORS: dict[str, type[IdentityError]] = {
    "EMAIL_EXISTS": EmailAlreadyRegistered,
    "OPERATION_NOT_ALLOWED": SignUpNotAllowed,
    "TOO_MANY_ATTEMPTS_TRY_LATER": TooManyAttempts,
    "EMAIL_NOT_FOUND": InvalidCredentials,
    "INVALID_PASSWORD": InvalidCredentials,
    "INVALID_LOGIN_CREDENTIALS": InvalidCredentials,
    "USER_DISABLED": AccountDisabled,
    "INVALID_ID_TOKEN": InvalidToken,
    "USER_NOT_FOUND": AccountNotFound,
}


@dataclass(frozen=True)
class Credential:
    """What a successful sign-up or sign-in returns.

    Both tokens are bearer secrets, so both are kept out of `repr`: a dataclass prints its fields,
    and the one place this would surface is a log line or a traceback, which is exactly where a
    token must not be.
    """

    uid: str
    id_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_in_s: int


@dataclass(frozen=True)
class Account:
    """What the provider knows about an account, as far as this product needs it.

    No email address: reading one here would put it a short step from a log line, and the product
    has no use for it that the provider cannot serve directly.
    """

    uid: str
    email_verified: bool
    #: When the provider created the account. Not what the unverified-account sweep runs on -- that
    #: needs to enumerate accounts nobody is signed in to, which an API key cannot do.
    created_at: dt.datetime


@runtime_checkable
class Identity(Protocol):
    """The provider, as the rest of the product sees it.

    A Protocol rather than a class so that `FakeIdentity` can stand in without inheriting, and so
    that every test above this layer is hermetic while the real tenant does not exist yet.
    """

    def sign_up(self, email: str, password: str) -> Credential:
        """Create an account. Raises `EmailAlreadyRegistered` if the address is taken."""
        ...

    def sign_in(self, email: str, password: str) -> Credential:
        """Raises `InvalidCredentials` whichever half was wrong."""
        ...

    def send_verification_link(self, id_token: str) -> None:
        """Ask the provider to mail its own verification link to the token's account."""
        ...

    def account(self, id_token: str) -> Account:
        """Read the account behind a token, which is the only way to learn it is verified."""
        ...


class Transport(Protocol):
    """One POST. Separated from `RestIdentity` so the REST calls can be tested without a network."""

    def post(
        self, url: str, body: Mapping[str, Any], headers: Mapping[str, str]
    ) -> tuple[int, Mapping[str, Any]]:
        """Return the status and the decoded JSON body, for a refusal as much as for a success."""
        ...


class HttpsTransport:
    """`urllib` from the standard library.

    No `requests` and no `httpx`: this is four POSTs with a JSON body, and both would have to
    become declared dependencies of the whole project to serve them. PR #104 adds `httpx` in a
    `story-serve` extra, but that extra belongs to the story service and installing it to reach
    the identity provider would tie two services together for no gain.
    """

    def __init__(self, timeout_s: float = TIMEOUT_S) -> None:
        self._timeout_s = timeout_s

    def post(
        self, url: str, body: Mapping[str, Any], headers: Mapping[str, str]
    ) -> tuple[int, Mapping[str, Any]]:
        # `url` is always built from `BASE_URL` by `RestIdentity._call`, so the scheme is https and
        # the host is the provider's; nothing a caller passes chooses either.
        request = urllib.request.Request(
            url,
            data=json.dumps(dict(body)).encode("utf-8"),
            headers={**dict(headers), "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                return int(response.status), _decode(response.read())
        except urllib.error.HTTPError as error:
            # A refusal carries the reason in its body, so a 4xx is an answer, not a failure.
            return int(error.code), _decode(error.read())
        except urllib.error.URLError:
            # `from None`: a resolver or TLS error can quote the host, and there is nothing in it
            # for a caller that a plain "could not reach the provider" does not already say.
            raise IdentityUnavailable("could not reach the identity provider") from None


def _decode(raw: bytes) -> Mapping[str, Any]:
    try:
        decoded = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        raise IdentityUnavailable("the identity provider answered with something other than JSON") from None
    if not isinstance(decoded, dict):
        raise IdentityUnavailable("the identity provider answered with JSON that was not an object")
    return decoded


def _failure(payload: Mapping[str, Any]) -> IdentityError:
    """Turn a refusal body into one of the types above, keeping nothing but the code.

    The provider documents the code as the whole of the `message` field, and documents no suffix.
    It is split on a colon anyway, because a suffix is the long-standing behaviour of this API for
    at least `WEAK_PASSWORD`, and because splitting costs nothing while not splitting would turn a
    known refusal into an unknown one. What survives the split is then checked against `CODE`:
    that field belongs to the provider, and if what comes back is prose rather than a code it is
    dropped rather than repeated, in case the prose quotes the address someone just typed.
    """
    error = payload.get("error")
    message = str(error.get("message", "")) if isinstance(error, Mapping) else ""
    code = message.split(":", 1)[0].strip()
    known = ERRORS.get(code)
    if known is not None:
        return known(code)
    if CODE.match(code):
        return UnknownIdentityError(code)
    return UnknownIdentityError("the identity provider refused the call and named no code")


class RestIdentity:
    """The real client: Identity Toolkit over HTTPS, one POST per call."""

    def __init__(
        self,
        api_key: str,
        *,
        tenant_id: str | None = None,
        base_url: str = BASE_URL,
        transport: Transport | None = None,
    ) -> None:
        if not api_key:
            raise IdentityNotConfigured("an identity API key is required and none was given")
        self._api_key = api_key
        self._tenant_id = tenant_id
        self._base_url = base_url.rstrip("/")
        self._transport = transport or HttpsTransport()

    def _call(self, method: str, body: dict[str, Any]) -> Mapping[str, Any]:
        """POST to `accounts:<method>`, with the key in a header rather than the query string.

        The provider's own examples put the key in `?key=`; Google's API-key guidance says to use
        the `x-goog-api-key` header instead, because a key in a URL is a key in every access log
        and every exception that quotes the URL. The header is what is sent here. That choice is
        from documentation and has never been run against a tenant -- there is none yet -- and if
        the service turns out to refuse it, every call fails at once with a key error rather than
        failing quietly, which is why it was the safe way round to be wrong.
        """
        if self._tenant_id:
            body = {**body, "tenantId": self._tenant_id}
        status, payload = self._transport.post(
            f"{self._base_url}/accounts:{method}", body, {"x-goog-api-key": self._api_key}
        )
        if status != 200:
            raise _failure(payload)
        return payload

    def sign_up(self, email: str, password: str) -> Credential:
        body = {"email": email, "password": password, "returnSecureToken": True}
        return _credential(self._call("signUp", body))

    def sign_in(self, email: str, password: str) -> Credential:
        body = {"email": email, "password": password, "returnSecureToken": True}
        return _credential(self._call("signInWithPassword", body))

    def send_verification_link(self, id_token: str) -> None:
        self._call("sendOobCode", {"requestType": "VERIFY_EMAIL", "idToken": id_token})

    def account(self, id_token: str) -> Account:
        payload = self._call("lookup", {"idToken": id_token})
        users = payload.get("users") or []
        if not isinstance(users, list) or not users:
            raise AccountNotFound("the identity provider returned no account for that token")
        return _account(users[0])


def _credential(payload: Mapping[str, Any]) -> Credential:
    try:
        return Credential(
            uid=str(payload["localId"]),
            id_token=str(payload["idToken"]),
            refresh_token=str(payload["refreshToken"]),
            expires_in_s=int(payload["expiresIn"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise IdentityError("the identity provider's answer was not the documented shape") from error


def _account(user: Mapping[str, Any]) -> Account:
    try:
        return Account(
            uid=str(user["localId"]),
            email_verified=bool(user.get("emailVerified", False)),
            created_at=dt.datetime.fromtimestamp(int(user["createdAt"]) / 1000, tz=dt.UTC),
        )
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        raise IdentityError("the identity provider's answer was not the documented shape") from error


class FakeIdentity:
    """An in-memory stand-in, so that everything above this layer can be tested with no network.

    It is a fake and reads like one: it keeps the passwords it is given in a plain dictionary and
    hands out tokens that are random strings with no structure. That is the point -- nothing here
    should ever be mistaken for the real client, and `identity()` cannot return it. The test
    `test_the_factory_never_hands_back_a_fake` is what holds that line.

    `verify(uid)` is the part no real provider exposes: it stands in for a parent clicking the
    link in their mail.
    """

    def __init__(self) -> None:
        self._passwords: dict[str, str] = {}
        self._uids: dict[str, str] = {}
        self._verified: set[str] = set()
        self._tokens: dict[str, str] = {}
        self._created: dict[str, dt.datetime] = {}
        #: Every address the provider was asked to mail a link to, in order, for tests to read.
        self.links_sent: list[str] = []

    def sign_up(self, email: str, password: str) -> Credential:
        if email in self._uids:
            raise EmailAlreadyRegistered("EMAIL_EXISTS")
        uid = f"fake-{len(self._uids) + 1:04d}"
        self._uids[email] = uid
        self._passwords[email] = password
        self._created[uid] = dt.datetime.now(tz=dt.UTC)
        return self._issue(uid)

    def sign_in(self, email: str, password: str) -> Credential:
        if self._passwords.get(email) != password:
            raise InvalidCredentials("INVALID_LOGIN_CREDENTIALS")
        return self._issue(self._uids[email])

    def send_verification_link(self, id_token: str) -> None:
        uid = self._tokens.get(id_token)
        if uid is None:
            raise InvalidToken("INVALID_ID_TOKEN")
        self.links_sent.append(next(email for email, known in self._uids.items() if known == uid))

    def account(self, id_token: str) -> Account:
        uid = self._tokens.get(id_token)
        if uid is None:
            raise InvalidToken("INVALID_ID_TOKEN")
        return Account(uid=uid, email_verified=uid in self._verified, created_at=self._created[uid])

    def verify(self, uid: str) -> None:
        """Stand in for the parent clicking the link. No provider API does this."""
        self._verified.add(uid)

    def _issue(self, uid: str) -> Credential:
        token = secrets.token_urlsafe(16)
        self._tokens[token] = uid
        return Credential(uid=uid, id_token=token, refresh_token=secrets.token_urlsafe(16), expires_in_s=3600)


def identity(*, transport: Transport | None = None) -> Identity:
    """The real client, configured from the environment.

    **There is no fallback, unlike `db.py`.** That module assumes the local compose database when
    `PRIMER_DATABASE_URL` is unset, and can afford to: a wrong answer there refuses to connect. The
    equivalent here would be returning `FakeIdentity`, which accepts whatever password it is handed
    and would turn a missing environment variable into an open door. So this raises instead.
    """
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise IdentityNotConfigured(
            f"set {API_KEY_ENV} to the Identity Platform browser API key for this environment "
            "(see .env.example); there is no local fallback for the identity provider"
        )
    tenant_id = os.environ.get(TENANT_ENV, "").strip() or None
    return RestIdentity(api_key, tenant_id=tenant_id, transport=transport)
