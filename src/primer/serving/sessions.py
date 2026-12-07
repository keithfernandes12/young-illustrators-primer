"""Bearer tokens for this product's own sessions: how one is minted, and what is stored.

Two session kinds exist and both are bearer tokens — the sign-in session that says which parent is
here, and the gate session that says the grown-up proved it recently (brief §7). The product owner
decided on 2026-12-06 how both are stored: **issue a 256-bit random token, store its SHA-256, and
look the row up by that digest.** `docs/plans/app-database.md`, Question 3.

**Why plain SHA-256 and not Argon2.** Argon2 exists to make guessing expensive when the secret is
weak — a PIN, a password, anything a person chose. These tokens are 256 bits from the system's
cryptographic source, so guessing is not the attack: there is nothing to slow down. What matters
is that a stolen *database* cannot be replayed against the API, and a one-way digest gives that for
the price of a hash per request. Argon2 here would add real latency to every authenticated request
and buy nothing. (`gates.pin_hash` is the opposite case and uses Argon2id: a four-digit PIN is
exactly the weak secret Argon2 is for.)

**Why the column is `sid_hash` and not `sid`.** A column called `sid` invites somebody to store the
value they were handed, and nothing in a type system distinguishes a token from its digest. The
name is the guard: `tests/serving/test_models.py` fails if a `sid` column reappears anywhere.

**What this module must never do.** Log a token, return one in an error, or accept one it did not
mint. It has no logger for the same reason `primer.serving.identity` has none.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field

#: Bytes of entropy in a session token. 32 bytes is 256 bits — the owner's figure, and the point
#: below which the "guessing is not the attack" argument above stops holding.
TOKEN_BYTES = 32

#: Length of the hex digest a SHA-256 produces, and so the width of every `sid_hash` column.
DIGEST_CHARS = 64


@dataclass(frozen=True)
class MintedSession:
    """A freshly minted token and the digest to store for it.

    Two fields rather than one return value, because the caller has to do two different things
    with them: `token` goes to the browser in a cookie and is never written down here, and
    `sid_hash` goes in the row and is never sent anywhere.

    **`token` is left out of `repr()`**, and so out of `str()`, an f-string, a log line that formats
    the object and a traceback that shows locals. A `NamedTuple` printed it, which is how a bearer
    token ends up in a log nobody meant to put one in. (Named `MintedSession` so it cannot be
    mistaken for `sqlalchemy.orm.Session`, which every module beside it imports.)
    """

    token: str = field(repr=False)
    sid_hash: str


def new_session() -> MintedSession:
    """Mint a token and the digest that will stand for it.

    `secrets.token_urlsafe` rather than `uuid4`: a UUID is 122 bits with structure, and it is
    generated for uniqueness rather than for unguessability. The result is URL-safe so it can
    travel in a cookie without further encoding.
    """
    token = secrets.token_urlsafe(TOKEN_BYTES)
    return MintedSession(token=token, sid_hash=digest(token))


def digest(token: str) -> str:
    """The stored form of a token: lowercase hex SHA-256 of its UTF-8 bytes.

    Deterministic and unsalted, deliberately. A salt would mean the lookup could not be a primary
    key read — the server would have to scan rows to find which one matched — and a salt protects
    against precomputation, which is not a threat to 256 random bits.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def matches(token: str, sid_hash: str) -> bool:
    """Whether `token` is the one `sid_hash` was made from.

    Lookup is normally by primary key and never calls this. It exists for the case where a row is
    already in hand, and it compares with `secrets.compare_digest` so that a caller which loops
    over candidate rows cannot leak which prefix was right through timing. Both arguments are
    digests by the time they are compared: the token itself is never the thing compared.
    """
    return secrets.compare_digest(digest(token), sid_hash)
