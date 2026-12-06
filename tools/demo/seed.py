"""Fill the demo database with obviously fictional data.

    .venv/Scripts/python.exe -m tools.demo.seed [--reset]

Everything here is invented and is meant to look invented. The nicknames are words, not names;
the address is on `.invalid`, which RFC 2606 reserves so that it can never resolve; the password
is written down in `README.md` because it guards nothing. **No real child's drawing, name or age
belongs in this file**, and nothing seeded here should ever be mistaken for a measurement.

The seed covers the states that are easy to leave untested, which is most of its value:

* a child whose consent is **granted**, with books on the shelf
* a child still **`pending_consent`**, so the locked drawing page is visible without waiting
* a book **awaiting review**, so the parent's queue is not empty on first load
* a book the parent **asked to change**, so the revision counter is not always zero
* an **archived** book, so the shelf's filters do something
* a **refused** build, so the calm screen is reachable
"""

from __future__ import annotations

import argparse
import struct
import sys
import zlib

from tools.demo import mocks
from tools.demo.store import demo_db_path

EMAIL = "grown-up@example.invalid"
#: Guards a local demo database and nothing else. Written down in `README.md` on purpose:
#: a secret that protects nothing is better read than guessed at.
PASSWORD = "primer-demo-2026"


def png(width: int, height: int, strokes: list[tuple[int, int, int, tuple[int, int, int]]]) -> bytes:
    """A tiny PNG encoder, so the seed needs no image library.

    `strokes` are (cx, cy, radius, rgb) blobs on a white field -- crayon-ish marks rather than
    anything representational. The recogniser's answer is a hash of these bytes, so what they look
    like does not matter; that they differ per child does, because two identical drawings would
    produce two identical stories.
    """
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0
        for x in range(width):
            pixel = (255, 255, 255)
            for cx, cy, radius, rgb in strokes:
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius**2:
                    pixel = rgb
            rows.extend(pixel)

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
        + chunk(b"IEND", b"")
    )


#: Three distinct scribbles. Deliberately crude: these stand in for a four-year-old's crayon.
SCRIBBLES = {
    "wren": [(60, 70, 34, (76, 150, 90)), (92, 52, 12, (76, 150, 90)), (42, 104, 9, (40, 40, 60))],
    "bramble": [(64, 64, 40, (210, 120, 60)), (46, 52, 7, (30, 30, 40)), (82, 52, 7, (30, 30, 40))],
    "sprig": [(50, 90, 26, (90, 120, 200)), (78, 56, 20, (90, 120, 200))],
}


def build_now(book_id: str, uid: str) -> None:
    """Run a build synchronously.

    `server.build` does this on a thread so the UI can show its waiting state; the seed wants the
    books to exist the moment it finishes, so it calls the same function and waits. Calling the
    real one rather than a copy is the point: a seeded book and a book made in the browser come
    out of the same code, so the seed cannot drift into showing states the product cannot reach.
    """
    from tools.demo.server import build

    build(book_id, uid)


def seed(reset: bool) -> None:
    path = demo_db_path()
    if reset and path.exists():
        path.unlink()
        print(f"removed {path}")

    # The server module's own connection, not a second one: the seed writes the same rows the
    # running server would, through the same object.
    from tools.demo.server import store

    if store.parent_by_email(EMAIL):
        print("already seeded; pass --reset to start over")
        return

    uid = store.create_parent(EMAIL, PASSWORD, "demo-2026-12-05")
    store.mark_verified(uid)
    print("parent account created")

    # --- Wren: consented, a shelf with history ------------------------------------------------
    wren = store.create_child(uid, "Wren", "otter", "moonrise", 5, "learn_to_read")
    store.record_consent(
        uid, wren, mocks_scopes(), "granted", "demo_checkbox_not_verifiable", "demo-2026-12-05"
    )
    store.save_settings(wren, {"pages": 6, "target_words": ["enormous", "share"]})

    first = make_book(uid, wren, "wren", "Ziggy", pages=6)
    store.approve_book(first)
    store.rate_book(first, 5)

    second = make_book(uid, wren, "wren", "Thimble", pages=4)
    store.approve_book(second)
    store.archive_book(second, True)

    # Waiting for the parent: the child sees a pending tile, the dashboard sees a queue of one.
    make_book(uid, wren, "wren", "Marmalade", pages=5)

    # --- Bramble: older, mid-revision ---------------------------------------------------------
    # Eight years old and still `learn_to_read`: it is the only mode with a pipeline behind it
    # (`story/interface.py`), which is why `store.AGE_MODES` holds one value and `parent.html`
    # ships the other radio disabled. Asking for `grow_vocabulary` here raised `NotAllowed` and
    # left the database half-seeded -- no Bramble, no revision, no refusal -- from the commit
    # that made the declared sets real. Nothing ran the seed, so nothing said so.
    bramble = store.create_child(uid, "Bramble", "fox", "comicboom", 8, "learn_to_read")
    store.record_consent(
        uid, bramble, mocks_scopes(), "granted", "demo_checkbox_not_verifiable", "demo-2026-12-05"
    )
    store.save_settings(bramble, {"pages": 8, "target_words": ["peculiar", "lantern"]})

    kept = make_book(uid, bramble, "bramble", "Quill", pages=8)
    store.approve_book(kept)

    revising = make_book(uid, bramble, "bramble", "Pennywhistle", pages=8)
    store.request_changes(revising, "Could it be a bit less sad at the end?")
    build_now(revising, uid)

    # A refusal, so the calm screen is reachable without anyone having to draw something awful.
    refused = make_book(uid, bramble, "bramble", "the fire knife", pages=4)
    print(f"  refused build: {store.book(refused)['status']}")

    # --- Sprig: added but not yet consented ---------------------------------------------------
    sprig = store.create_child(uid, "Sprig", "moth", "puddleday", 4, "learn_to_read")
    print(f"children: Wren {wren[:8]}, Bramble {bramble[:8]}, Sprig {sprig[:8]} (pending consent)")

    # The address and the password are in `tools/demo/README.md` rather than printed here.
    # `privacy_lint` flags a print that carries an address, and it is right to: the rule is about
    # the shape of the call, not about whether today's value happens to be invented.
    print("\nSign in with the account in tools/demo/README.md.")
    print("The one-time codes and the review mail are at /mailbox.html.")


def mocks_scopes() -> list[str]:
    """What a parent is asked for in the demo: the two that make the product work.

    `train_on_contributions` is **not** granted, which is the brief's default and the reason the
    deletion ledger has anything to be right about.
    """
    return ["core_processing", "store_drawings"]


def make_book(uid: str, child_id: str, scribble: str, name: str, pages: int) -> str:
    from tools.demo.server import store

    image = png(128, 128, SCRIBBLES[scribble])
    analysis = mocks.recognise(image)
    object_name = store.put_object("drawings", "image/png", image)
    drawing_id = store.create_drawing(child_id, object_name, image, analysis)
    child = store.child(child_id)
    assert child is not None
    settings = store.settings(child_id)
    book_id = store.create_book(
        child_id,
        drawing_id,
        {
            "subject": analysis["characters"][0]["label"],
            "character_name": name,
            "age_mode": child["age_mode"],
            "pages": pages,
            "target_words": settings["target_words"],
            "avoid": settings["avoid"],
        },
    )
    build_now(book_id, uid)
    return book_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="delete the database first")
    args = parser.parse_args(argv)
    demo_db_path().parent.mkdir(parents=True, exist_ok=True)
    seed(args.reset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
