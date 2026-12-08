# The demo harness

The whole product, walkable, before any of the models exist.

`app/` is the real front end. This directory is a throwaway back end behind it: a FastAPI server,
a SQLite file, and four functions that stand in for the four model stages. It exists so that the
flow in `docs/briefs/app-database-and-bookshelf.md` can be clicked through — account, one-time
code, dashboard, consent, several children, a theme each, drawing, review, approval, shelf,
reader — instead of read.

## Run it

```bash
.venv/Scripts/python.exe -m tools.demo.seed --reset
.venv/Scripts/python.exe -m uvicorn tools.demo.server:app --port 8099
```

Then open <http://127.0.0.1:8099/account.html> and sign in:

| | |
|---|---|
| Address | `grown-up@example.invalid` |
| Password | `primer-demo-2026` |
| Parent-gate PIN | none yet — the dashboard asks you to choose one |

The password guards a database file on your own machine and nothing else, which is why it is
written down here. `example.invalid` is reserved by RFC 2606 and can never resolve.

No email is sent. Every message the product would have sent is at `/mailbox.html`, which is also
how you read the one-time code when creating a second account.

The database is `.local-data/demo/primer-demo.db` (git-ignored). Delete it, or re-run the seed
with `--reset`, to start over.

## What it is not

**It is not `yip-api`.** The serving API is S9 / KAN-136 and belongs in `src/primer/serving/`.
Nothing here is deployed, nothing here is production code, and the shortcuts below would each be
a defect there:

| Here | There |
|---|---|
| `scrypt` password hashes in a `demo_credentials` table (`parents` is the product's, with no address or hash) | Firebase Auth holds the credential; the schema has no password hash at all (brief §7) |
| A tickbox grants consent, and the record says `demo_checkbox_not_verifiable` | A signed form or a card check, with `evidence_ref` to the evidence |
| `DELETE FROM`, and a ledger nothing reads | Expiring buckets, propagation, exclusion from future dataset versions (brief §5) |
| An opaque session id in a cookie stands in for a signed URL | Short-lived signed URLs, scoped per object |
| One SQLite file, one process, one lock | Firestore, with the access rules the subtree design relies on |
| Four stand-ins for four models | The trained models, behind a queue, measured |

The route names are the brief's (§11), deliberately: when S9 lands it implements this list, and
`app/js/api.js` does not change again.

## The four stand-ins

`mocks.py`. None of them is a model; each is a deterministic function of its inputs, written to
have the right *shape* and the right *failure modes*:

- **Recogniser.** A hash of the PNG bytes picks a label and a plausible ranked list, with top-1
  confidence usually below 0.5 — which is what makes the confirm step's chips the point. The real
  number does not transfer anyway: top-5 0.9249 on Quick, Draw! measured 0.5679 on real
  children's drawings (KAN-111).
- **Writer.** Sentence templates per age mode. A parent's feedback rotates the template set, so a
  revision is visibly a different story; a parent who asks for a change and gets the same text
  back has no reason to trust the gate.
- **Illustrator.** An SVG compositing the child's own drawing onto a flat backdrop — the cover
  only. Pages carry no illustration, because stage 5 is not deployed and the reader already says
  so. A mock page image would make the reader look finished while hiding that it is not.
- **Narrator.** Nothing. Stage 7 has no owner (KAN-43), and the reader uses the browser's own
  local voice, which never leaves the device.

A build is refused when the subject or the parent's avoid list trips a word, so the refusal
screen is reachable without anyone having to draw something awful.

## What is real

Three rules from the brief are enforced here rather than described, and all three are worth
checking when reading the code:

1. **The gate is an authentication step, not a navigation step.** Every parent endpoint requires
   an unexpired gate session, checked server-side, with a 15-minute TTL and exponential backoff.
   Opening a child's surface drops it. Hiding `dashboard.html` would protect a route and leave
   every endpoint behind it open.
2. **Consent is checked before the request body is read.** `child_id` rides in the query string
   on `POST /v1/drawings` for exactly this reason. Buffering a child's drawing and then deleting
   it is still processing it.
3. **A refused or failed build never enters review and never sends mail.** Emailing a parent to
   review a safety refusal would be the worst notice this product could send.

And one that is checkable by looking: the review email says nothing — no nickname, no title, no
book id in the link. Read it at `/mailbox.html`.

## The parent gate: a four-digit PIN

`POST /v1/gate:check` reads `{"pin": "1234"}`, and `PUT /v1/gate/pin` sets one. The owner chose
this on 2026-12-07 over password re-entry, and the reason is worth repeating where someone will
see it: **a family tablet autofills the password**, so a saved password plus one tap is a button
a six-year-old can press. Typing a full password in front of a child several times a day also
teaches them the password.

Four digits are weak on their own, which is what the backoff is for. The gate session, the TTL
and every endpoint that requires one are unchanged.

A fresh account has no PIN, so `/v1/gate:check` answers `409 no_pin` until one is set; the
dashboard's gate dialog turns into "choose a PIN" on that answer. `src/primer/serving/gate.py`
is the real implementation of the same rule, and this harness matches it so the web app can be
developed against either.

## Known gaps

- **The child does not name their character.** The brief gives the naming to the child (option B)
  and forbids wiring the nickname to it. A naming step for a pre-reader cannot be a text field,
  so until there is a tappable one the demo picks from a list of nonsense words seeded by the
  drawing.
- **No word jar.** `children/{cid}/words` is in the brief and no screen reads it yet, so there is
  no table for it.
- **Target and sight words are not marked in the reader.** They would come from `StoryRequest`,
  which the `Book` response does not carry — one of the three request-side gaps the brief lists.
- **Settings are per child and the shelf is per child, but `display_order` is unused**: children
  are listed by creation date.
