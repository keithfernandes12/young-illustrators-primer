"""`GcsObjectStore` against a fake client and the real Google exception classes.

No network and no credentials: the adapter takes its client as an argument, and the exceptions are
the library's own, so what is checked is the translation the route depends on, not a mock of it.
`google-cloud-storage` is installed wherever this runs (`gcsfs`, a core dependency, requires it).
"""

from __future__ import annotations

from urllib.parse import urlparse

import pytest
from google.api_core import exceptions as gexc
from google.auth import exceptions as auth

from primer.serving.objects import GcsObjectStore, StorageFailed

#: Text a client puts in its own exception: a request URL, which includes the object name.
LEAKY = "PUT https://storage.googleapis.com/upload/b/yip/o?name=drawings%2FSECRET-OBJECT-NAME"


class FakeBlob:
    def __init__(self, bucket: FakeBucket, name: str) -> None:
        self.bucket = bucket
        self.name = name

    def upload_from_string(
        self, data: bytes, content_type: str, if_generation_match: int | None = None
    ) -> None:
        self.bucket.uploads.append((self.name, data, content_type, if_generation_match))
        if self.bucket.upload_error is not None:
            raise self.bucket.upload_error
        self.bucket.stored[self.name] = data

    def delete(self) -> None:
        self.bucket.delete_calls.append(self.name)
        if self.bucket.delete_error is not None:
            raise self.bucket.delete_error
        if self.name not in self.bucket.stored:
            raise gexc.NotFound("no such object")
        del self.bucket.stored[self.name]


class FakeBucket:
    def __init__(self) -> None:
        self.stored: dict[str, bytes] = {}
        self.uploads: list[tuple[str, bytes, str, int | None]] = []
        self.delete_calls: list[str] = []
        self.upload_error: Exception | None = None
        self.delete_error: Exception | None = None

    def blob(self, name: str) -> FakeBlob:
        return FakeBlob(self, name)


class FakeClient:
    def __init__(self, bucket: FakeBucket) -> None:
        self._bucket = bucket
        self.asked_for: list[str] = []

    def bucket(self, name: str) -> FakeBucket:
        self.asked_for.append(name)
        return self._bucket


def store_with(bucket: FakeBucket) -> GcsObjectStore:
    return GcsObjectStore("yip-test-bucket", client=FakeClient(bucket))


def test_an_upload_refuses_to_overwrite_and_says_what_it_is():
    """`if_generation_match=0`: should a uuid ever repeat, the write fails instead of replacing."""
    bucket = FakeBucket()
    name = store_with(bucket).put("drawings", "image/png", b"png-bytes")
    assert bucket.uploads == [(name, b"png-bytes", "image/png", 0)]
    assert bucket.stored == {name: b"png-bytes"}
    assert name.startswith("drawings/")


@pytest.mark.parametrize(
    "error",
    [
        gexc.ServiceUnavailable("backend error"),
        gexc.PreconditionFailed("object exists"),
        auth.DefaultCredentialsError("no credentials"),
        TimeoutError("timed out"),
        ConnectionResetError("reset"),
    ],
)
def test_an_upload_failure_becomes_storage_failed(error):
    bucket = FakeBucket()
    bucket.upload_error = error
    with pytest.raises(StorageFailed):
        store_with(bucket).put("drawings", "image/png", b"x")


def test_a_corrupted_upload_is_storage_failed_too():
    """`DataCorruption` is a plain `Exception`, so neither `GoogleAPIError` nor `OSError` catches it."""
    from google.resumable_media import DataCorruption

    bucket = FakeBucket()
    bucket.upload_error = DataCorruption(None, "checksum mismatch")
    with pytest.raises(StorageFailed):
        store_with(bucket).put("drawings", "image/png", b"x")


def test_a_failed_upload_takes_its_own_name_back_out():
    """An upload can land server-side while the client times out, and the caller never learns the name."""
    bucket = FakeBucket()
    bucket.upload_error = TimeoutError("timed out after the object landed")
    with pytest.raises(StorageFailed):
        store_with(bucket).put("drawings", "image/png", b"x")
    assert len(bucket.delete_calls) == 1, "one best-effort delete of the name it generated"
    assert bucket.delete_calls[0] == bucket.uploads[0][0]


def test_a_failed_upload_whose_cleanup_also_fails_still_reports_the_upload():
    bucket = FakeBucket()
    bucket.upload_error = gexc.ServiceUnavailable("backend error")
    bucket.delete_error = gexc.ServiceUnavailable("backend error again")
    with pytest.raises(StorageFailed, match="could not be stored"):
        store_with(bucket).put("drawings", "image/png", b"x")


def test_the_error_carries_neither_the_object_name_nor_the_clients_text():
    """The client's message includes the request URL and so the name; it must not reach a log."""
    bucket = FakeBucket()
    bucket.upload_error = gexc.ServiceUnavailable(LEAKY)
    with pytest.raises(StorageFailed) as raised:
        store_with(bucket).put("drawings", "image/png", b"x")
    error = raised.value
    assert "SECRET-OBJECT-NAME" not in str(error)
    assert error.__cause__ is None, "raised outside the except block"
    assert error.__suppress_context__ is False and error.__context__ is None
    assert bucket.uploads[0][0] not in str(error)


def test_deleting_a_name_that_is_already_gone_is_quiet():
    store_with(FakeBucket()).delete("drawings/not-there")


def test_deleting_removes_the_object():
    bucket = FakeBucket()
    bucket.stored["drawings/x"] = b"bytes"
    store_with(bucket).delete("drawings/x")
    assert bucket.stored == {}


def test_a_delete_that_fails_becomes_storage_failed_without_the_name():
    bucket = FakeBucket()
    bucket.delete_error = gexc.ServiceUnavailable(LEAKY)
    with pytest.raises(StorageFailed) as raised:
        store_with(bucket).delete("drawings/some-name")
    assert "some-name" not in str(raised.value) and "SECRET-OBJECT-NAME" not in str(raised.value)
    assert raised.value.__cause__ is None


def test_the_client_is_built_once_and_not_before_it_is_needed(monkeypatch):
    """No credentials are touched at construction; the first request builds the client, once."""
    built: list[FakeClient] = []
    bucket = FakeBucket()

    from google.cloud import storage

    def make() -> FakeClient:
        built.append(FakeClient(bucket))
        return built[-1]

    monkeypatch.setattr(storage, "Client", make)
    store = GcsObjectStore("yip-test-bucket")
    assert built == []
    store.put("drawings", "image/png", b"x")
    store.put("drawings", "image/png", b"y")
    assert len(built) == 1
    assert built[0].asked_for == ["yip-test-bucket", "yip-test-bucket"]


def test_the_stored_name_composes_a_handle_the_illustrator_accepts():
    """S9b composes `gs://$DRAWINGS_BUCKET/<name>`; `RemoteIllustrator` refuses anything else."""
    bucket = FakeBucket()
    name = store_with(bucket).put("drawings", "image/png", b"x")
    handle = f"gs://yip-test-bucket/{name}"
    ref = urlparse(handle)
    assert ref.scheme == "gs" and ref.netloc == "yip-test-bucket"
    assert ref.path.strip("/") == name
    assert not ref.query and not ref.fragment


def test_two_first_requests_build_one_client(monkeypatch):
    """The lazy build is under a lock: without it, simultaneous first requests each build a client."""
    import threading
    import time

    from google.cloud import storage

    built: list[int] = []
    bucket = FakeBucket()

    def slow() -> FakeClient:
        time.sleep(0.05)
        built.append(1)
        return FakeClient(bucket)

    monkeypatch.setattr(storage, "Client", slow)
    store = GcsObjectStore("yip-test-bucket")
    workers = [
        threading.Thread(target=store.put, args=("drawings", "image/png", b"x")) for _ in range(4)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert len(built) == 1
