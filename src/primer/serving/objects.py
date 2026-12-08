"""The object store behind `/v1/drawings`: where a child's drawing becomes a durable object.

The gateway holds **no image bytes in the database**. `drawings.image_object` is a name in the
drawings bucket, and this module is the only thing in `primer.serving` that knows how to put bytes
under such a name or take them away again.

Three rules shape everything here, and none of them is a style preference:

- **An object name says nothing about the child.** `name_under` is the single place that builds
  one, so the rule is kept in one place rather than at every call site. Not the nickname, not the
  label, not the character name, not an upload's filename, and not a hash of the bytes either --
  a content hash is derived from the drawing, so it *is* child data (`models.Drawing`).
- **The bucket is never public.** `public_access_prevention` is enforced on `gs://yip-user-content`
  and nothing here hands out a signed URL. The bytes come back through the gateway's own media
  route, because the app's CSP is `img-src 'self' data:` and a `storage.googleapis.com` URL would
  not render (`app/nginx.conf.template`).
- **`google.cloud.storage` is imported lazily**, inside `GcsObjectStore`, never at module level,
  for two reasons. `tests/serving/test_db.py` has an AST test that fails if anything in this
  package imports `google` at the top, and the client is built on the first request, so a
  container with no credentials answers 503 instead of failing its startup probe. (The package
  *is* installed wherever the tests run -- `gcsfs` is a core dependency and requires it -- so
  `tests/serving/test_objects.py` exercises the adapter against a fake client and the real
  exception classes.) `db.py`'s `_connector` is the same pattern.

`FakeObjectStore` is not a test helper that happens to live here: `create_app` takes the store as
a seam exactly as it takes `session` and `recognizer`, so the route can be exercised with no
credentials and no network.
"""

from __future__ import annotations

import contextlib
import threading
import uuid
from collections.abc import Callable
from typing import Any, Protocol

#: What `/v1/drawings` will accept, by magic bytes rather than by anything the caller claims, as
#: one table: each entry is a test on the leading bytes and the type it earns.
#:
#: The app draws on a canvas and sends PNG (`app/js/kid.js`); JPEG and WebP are here because a
#: photographed drawing is the obvious next source and refusing it would be a surprise.
#:
#: The media route serves what was sniffed here, so an entry in this table is also a promise about
#: what a browser will be told an object is. Keep it to image types a browser renders inertly:
#: SVG is **deliberately absent**, because it is a document that can carry script. WebP needs a
#: second look -- the magic is `RIFF....WEBP`, so the four size bytes sit in the middle and a plain
#: prefix match cannot see it -- which is why entries are predicates rather than prefixes.
MEDIA_TYPES: tuple[tuple[Callable[[bytes], bool], str], ...] = (
    (lambda data: data.startswith(b"\x89PNG\r\n\x1a\n"), "image/png"),
    (lambda data: data.startswith(b"\xff\xd8\xff"), "image/jpeg"),
    (lambda data: len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP", "image/webp"),
)

#: `drawings.image_object` is `String(255)`; a prefix plus a uuid is nowhere near it, but a name
#: is refused rather than truncated if that ever stops being true.
NAME_MAX = 255


def media_type_for(data: bytes) -> str | None:
    """The media type of `data` by its magic bytes, or None if it is not one we accept."""
    for matches, media_type in MEDIA_TYPES:
        if matches(data):
            return media_type
    return None


def name_under(prefix: str) -> str:
    """A fresh object name: a prefix and a uuid4, and nothing else.

    The uuid is random, not derived from the bytes or from any id, so two uploads of the same
    drawing get different names. That is wanted: `content_hash` is how a duplicate is recognised,
    and it lives in the row where the deletion walk can reach it, not in the object name where it
    would publish a fingerprint of a child's drawing to anyone who can list the bucket.
    """
    name = f"{prefix}/{uuid.uuid4()}"
    if len(name) > NAME_MAX:
        raise ValueError("object name is too long for drawings.image_object")
    return name


class StorageFailed(Exception):
    """The store could not do what was asked. Raised **by the store**, not by its client.

    This exists so that `app.py` can catch something it can name: the Google client's exceptions
    live under `google.api_core` and `google.auth`, which are imported lazily here, so a caller that
    wanted them by name would have to import them at module level. Translating here keeps the
    vendor's exception types inside the one class that knows about the vendor.

    It is raised for everything `GcsObjectStore` is known to let out -- the API's errors, the
    credential errors, socket faults, a corrupted upload and a missing client library -- and the
    message never carries the object name or the client's own text, which includes the request URL
    and so the name. A fault outside that list is a bug and surfaces as one.
    """


class ObjectStore(Protocol):
    """Put bytes under a generated name, read them back, and take them away again.

    `put` generates the name rather than accepting one, so no caller can pass something derived
    from the child. `delete` is not an afterthought: it is how the route cleans up an object whose
    row never got written, which would otherwise be child data no deletion walk could ever find.

    `get` takes a name the **caller already proved** it may read. Nothing here checks ownership:
    a store cannot know whose drawing this is. `media.py` answers that question against the
    database first and only then asks for the bytes, which is why this takes a plain name.
    """

    def put(self, prefix: str, media_type: str, data: bytes) -> str:
        """Store `data` under a fresh name below `prefix`, and return the name.

        Raises `StorageFailed` and nothing else the caller is expected to handle. When it raises,
        it has already made a best effort to leave nothing behind under the name it generated, so
        the caller, which never learns that name, has nothing to clean up.
        """
        ...

    def get(self, name: str) -> bytes | None:
        """The bytes stored under `name`, or None when there is no such object.

        None rather than an exception, because "the row says there is a drawing and the bucket
        says there is not" is a state the product has on purpose: a withdrawn drawing leaves the
        book standing. Raises `StorageFailed` for a store that is there and will not answer.
        """
        ...

    def delete(self, name: str) -> None:
        """Remove `name`. Succeeds, and stays quiet, when it is already gone.

        Raises `StorageFailed` if it is there and cannot be removed.
        """
        ...


class FakeObjectStore:
    """An in-memory store, for tests and for anything that must not touch a bucket.

    `put` and `delete` can each be made to fail, because the two failures the route has to survive
    are a bucket that refuses a write and a row that cannot be written after one succeeded.
    """

    def __init__(self) -> None:
        self.objects: dict[str, tuple[str, bytes]] = {}
        #: Set to a `StorageFailed` to make the next call fail, as the real store would.
        self.put_fails: Exception | None = None
        self.get_fails: Exception | None = None
        self.delete_fails: Exception | None = None
        self.deleted: list[str] = []

    def put(self, prefix: str, media_type: str, data: bytes) -> str:
        if self.put_fails is not None:
            raise self.put_fails
        name = name_under(prefix)
        self.objects[name] = (media_type, data)
        return name

    def get(self, name: str) -> bytes | None:
        if self.get_fails is not None:
            raise self.get_fails
        found = self.objects.get(name)
        return None if found is None else found[1]

    def delete(self, name: str) -> None:
        self.deleted.append(name)
        if self.delete_fails is not None:
            raise self.delete_fails
        self.objects.pop(name, None)


class GcsObjectStore:
    """`ObjectStore` over one Google Cloud Storage bucket.

    The client is built on first use, not in `__init__`: `create_app` builds the store while the
    revision is starting, and a container with no credentials should fail on the first drawing
    with a 503 rather than fail its startup probe. (The recogniser is the other way round on
    purpose -- a malformed `DRAWING_WORKER_URL` is a configuration fault that should stop the
    revision, while absent credentials are an environment fault the route reports.)
    """

    def __init__(self, bucket: str, client: Any | None = None) -> None:
        self.bucket_name = bucket
        self._client = client
        # Two first requests can arrive together; one client is enough (`db.py` does the same for
        # the engine, review of #152).
        self._lock = threading.Lock()

    def _bucket(self) -> Any:
        with self._lock:
            if self._client is None:
                # Lazy, and never at module level: see this module's docstring.
                from google.cloud import storage

                self._client = storage.Client()
            client = self._client
        return client.bucket(self.bucket_name)

    @staticmethod
    def _vendor_errors() -> tuple[type[BaseException], ...]:
        """What the client is known to raise, imported here for the reason above.

        `DataCorruption` is a plain `Exception` (the upload's checksum is verified), so neither
        `GoogleAPIError` nor `OSError` would catch it. A missing client library is the same kind of
        fault as missing credentials -- the environment, not the request -- so it is translated too.
        """
        try:
            from google.api_core import exceptions
            from google.auth import exceptions as auth
            from google.resumable_media import DataCorruption
        except ImportError as error:  # pragma: no cover - the package is a core dependency
            raise StorageFailed("the storage client is not installed") from error
        return (exceptions.GoogleAPIError, auth.GoogleAuthError, DataCorruption, OSError)

    def put(self, prefix: str, media_type: str, data: bytes) -> str:
        name = name_under(prefix)
        failed = False
        try:
            blob = self._bucket().blob(name)
            # `if_generation_match=0` makes the write fail rather than overwrite, should a uuid
            # ever repeat. Nothing is lost if it does: the caller sees the failure and no row is
            # written, where a silent overwrite would replace one child's drawing with another's.
            blob.upload_from_string(data, content_type=media_type, if_generation_match=0)
        except self._vendor_errors():
            failed = True
        if failed:
            # An upload can land server-side while the client times out, and the caller never
            # learns the name, so the object is taken back out here, where the name is known.
            # Best effort: the failure being reported is the upload's. If this fails too, the
            # object stays, which is the one case nothing here can fix.
            with contextlib.suppress(StorageFailed):
                self.delete(name)
            # Raised **outside** the `except` above, so it carries no `__cause__`: the client's
            # exception text includes the request URL, and the URL includes the object name, the
            # one string that must never reach a log (`illustration/sketch.py:load_drawing` does
            # the same for the same reason).
            raise StorageFailed("the drawing could not be stored")
        return name

    def get(self, name: str) -> bytes | None:
        from google.api_core import exceptions

        failed = False
        try:
            return bytes(self._bucket().blob(name).download_as_bytes())
        except exceptions.NotFound:
            # The row outlives the object by design (`Drawing.image_object`, and a book survives
            # the withdrawal of its drawing), so this is an answer, not a fault.
            return None
        except self._vendor_errors():
            failed = True
        if failed:
            # Raised outside the `except`, so it carries no `__cause__`: the client's message
            # includes the request URL, and the URL includes the object name. Same reason as
            # `put` above.
            raise StorageFailed("the drawing could not be read")
        return None  # pragma: no cover - unreachable; `failed` is the only way out of the try

    def delete(self, name: str) -> None:
        from google.api_core import exceptions

        failed = False
        try:
            self._bucket().blob(name).delete()
        except exceptions.NotFound:
            # Already gone is the outcome this method is for.
            return
        except self._vendor_errors():
            failed = True
        if failed:
            raise StorageFailed("the drawing could not be removed")


def store_from(environ: Any, prefix_var: str = "DRAWINGS_BUCKET") -> GcsObjectStore | None:
    """A `GcsObjectStore` for the bucket named in the environment, or None when it is unset.

    None means the route answers 503, the way an unset `DRAWING_WORKER_URL` does. It must never
    mean "carry on without storing": a gateway that recognises a drawing and quietly keeps no copy
    would look healthy while losing every child's picture.
    """
    bucket = str(environ.get(prefix_var, "")).strip()
    return GcsObjectStore(bucket) if bucket else None
