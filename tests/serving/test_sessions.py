"""`primer.serving.sessions`: how a bearer token is minted and what is stored for it.

Every function is pure, so none of this needs a database. What is proved here is the part a
mistake would be silent in: a token that prints itself, a digest that is not the one stored, and a
mint that is not as long as the decision says.
"""

from __future__ import annotations

import base64
import hashlib

from primer.serving.sessions import DIGEST_CHARS, TOKEN_BYTES, digest, matches, new_session


def test_a_token_carries_256_bits() -> None:
    """The owner's figure: below it, the argument for plain SHA-256 stops holding."""
    token = new_session().token
    padded = token + "=" * (-len(token) % 4)
    assert len(base64.urlsafe_b64decode(padded)) == TOKEN_BYTES == 32


def test_the_stored_value_is_the_sha256_of_the_token() -> None:
    minted = new_session()
    assert minted.sid_hash == hashlib.sha256(minted.token.encode("utf-8")).hexdigest()
    assert len(minted.sid_hash) == DIGEST_CHARS
    assert minted.sid_hash != minted.token


def test_two_mints_do_not_collide() -> None:
    assert len({new_session().token for _ in range(50)}) == 50


def test_a_token_matches_its_own_digest_and_nothing_else() -> None:
    minted = new_session()
    assert matches(minted.token, minted.sid_hash)
    assert not matches(minted.token, digest("another token"))
    assert not matches("another token", minted.sid_hash)


def test_the_token_never_appears_when_the_object_is_printed() -> None:
    """A `repr` is what a log line, an f-string in an error and a traceback with locals all use.

    Reverting `field(repr=False)` on `token` must fail this: the first version was a `NamedTuple`,
    which printed `Session(token='...', sid_hash='...')`.
    """
    minted = new_session()
    for rendering in (repr(minted), str(minted), f"{minted}", f"{minted!r}", f"{minted:}"):
        assert minted.token not in rendering
    assert minted.sid_hash in repr(minted)
