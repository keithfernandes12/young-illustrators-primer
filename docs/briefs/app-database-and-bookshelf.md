---
title: The app database — books, consent, deletion, and the bookshelf
type: brief
created: 2026-12-05
status: draft
author: rishiparekh
jira: [KAN-164]
tags: [serving, persistence, firestore, privacy, coppa, deletion]
related: [mvp-cloud-deploy, model-stages-and-data-coverage]
---

# The app database — books, consent, deletion, and the bookshelf

## Problem

Nothing in this product is persisted. `app/js/api.js` answers from fixtures, parent settings live in
one `localStorage` key (`api.js:93`), and `forgetEverything()` clears that key and `sessionStorage`
and nothing else (`api.js:115`). A child who closes the tab loses the book. The immediate driver is
a **bookshelf** — come back tomorrow and the story is still there — but a bookshelf is the easy
half. The hard half is that the moment anything is stored, four commitments in
`docs/project_scoping.md` §2.4 become schema problems rather than policy statements: parent-owned
accounts, verifiable consent *before any processing*, pseudonymous storage, and a right to delete
that **"also covers the training data"**.

`docs/plans/mvp-cloud-deploy.md` S9 already says "Firestore for books and settings" in one clause,
with no access patterns behind it. S9 has not been built; `yip-api` does not exist; `infra/` holds
no Terraform (only `infra/airflow/` and `infra/mlflow/`), so nothing has been provisioned and every
decision here is still free.

Solved when: a person can read this and build S9's persistence without re-deriving the privacy
consequences; the bookshelf query, the deletion path and the consent gate each have a named index
or a named refusal; and the things that cannot be changed later (Firestore location, bucket
versioning, the deletion ledger, the pre-consent refusal) are decided before the first write.

This brief is **design only**. No schema, migration or endpoint was written for it.

## Sources

**Read**

- `docs/project_scoping.md` §2.2 (the "User data (production)" row of the data card), §2.4 (Data
  Rights and Privacy — binding), §5.3–5.4 (what the product does, MVP vs stretch), §6 (the flow
  chart, including the learner-profile loop), §9 (deployment table and architecture diagram).
- `docs/plans/mvp-cloud-deploy.md` — S1 (the shared/compute project topology, which is where
  Firestore would be provisioned), S9, S13, S14, and the status table (S1, S9, S13, S14 all **not
  started**).
- `src/primer/serving/book.py` — `Book`, `build_book`, the two safety checks and the refusal path.
- `src/primer/drawing/interface.py` — `Character`, `DrawingAnalysis`, `Keypoint`, `identity_key`.
- `src/primer/story/interface.py` — `StoryRequest`, `Story`.
- `src/primer/illustration/interface.py` — `Illustration`, and the `Illustrator` docstring on
  `drawing_ref`, `sketch`, crop vs reference.
- `src/primer/speech/interface.py` — `Audio`, `SpeechSynthesizer`, and the ASR types below them.
- `src/primer/data/schemas.py`, `src/primer/data/README.md` — the processed schemas, the bucket
  layout, how a version is frozen, and the rules about `raw/` and `metadata/versions/`.
- `app/js/api.js` (whole file), `app/js/kid.js` (header comment), `app/fixtures/book.json`,
  `app/fixtures/analysis.json`, `app/DESIGN.md`.
- `configs/sources.yaml` — the source keys only (`grep`), to confirm what is registered: ten
  sources, all public corpora, none of them user data.
- `.claude/skills/privacy-guard/SKILL.md`, `.claude/skills/kids-ux/SKILL.md`, `AGENTS.md`,
  `scripts/check_docs.py`.

**Not read**

- `app/js/kid.js` and `app/js/parent.js` in full — only their imports, header comments and the
  `grep` results quoted here. If either keeps state this brief does not know about, that is a gap.
- Any Jira issue (KAN-136, KAN-64, KAN-71, KAN-92) — titles only, from code comments.
- `docs/engineering/documentation.md`, `docs/engineering/review-checklist.md`.
- Terraform: there is none to read. `infra/` contains `airflow/` and `mlflow/` only.
- The GCP console. No bucket, database or IAM binding was inspected.

**Inferred, not read or measured**

- Every GCP behaviour named below (Firestore 1 MiB document limit, PITR window, automatic
  single-field indexes, database-level IAM, immutable location; GCS soft-delete defaults; Cloud
  Logging and BigQuery retention) is recalled, not verified. Each is marked *(verify)* where it
  carries a decision. Do not build on one without checking it.
- That a 768-float embedding is a few KB and fits comfortably in a document. Arithmetic, not a
  measurement.
- That the parent pilot obtains consent on paper (scoping §2.4 Plan A implies signed forms, but
  does not say what the system records).
- **That Firebase Auth is the identity provider.** No source in this repo says so; "parent account"
  and "UID" below assume it. Question 13.
- That the browser talks only to `yip-api` and never to Firestore directly — `api.js:16` says
  "there is no other origin", and S9 describes an API, so this design assumes a server-side client
  library throughout. It changes the store argument (§3) if it is wrong.

## Vocabulary

- **Parent account** — the only account there is. Keyed by a Firebase Auth UID. Owns everything.
- **Child profile** — a *pseudonym*, not a person: an opaque `child_id` plus the few settings a
  story needs. Deliberately not called "user"; a child is never a user of this system.
- **`child_id`** — a random UUIDv4. See "What the pseudonymous ID may be derived from" below.
- **Consent scope** — one named permission (`core_processing`, `store_drawings`, `store_narration`,
  `read_aloud_audio`, `train_on_contributions`). Consent is per scope, never a single boolean.
- **Contribution** — a drawing a parent has allowed into training. A drawing is *not* a
  contribution by default; the two words are kept apart on purpose.
- **Deletion ledger** — an append-only list of opaque record IDs that must be excluded from every
  future dataset version. It is the one artefact that **outlives** the data it describes.
- **Projection** — the subset of a stored entity that may cross the API boundary. The stored
  `Character` and the served character are not the same shape, and the word marks the difference.
- **Tombstone** — a ledger entry. Not a soft-deleted row; nothing user-visible survives a delete.
- Words to avoid: "user data" (say parent data or child data — they have different rules);
  "soft delete" (it reads as "recoverable", which is exactly what we are not promising); "profile"
  unqualified (child profile and learner profile are different things).

## Design

### 0. What the code and the scoping doc disagree about

These are findings, not decisions. Each one changes the schema.

1. **`Book.subject` is a whole `Character`** (`serving/book.py:24`), and `Character` carries
   `embedding` (`drawing/interface.py:127`), `crop_ref` (`:133`), `mask_ref` (`:135`) and
   `keypoints` (`:137`). Its own docstring (`:121`) says: *"Never log them, never put them in a
   URL or an object name, and do not persist them outside the paths the parent opted into."*
   Meanwhile `app/js/api.js:11` mirrors only `{label, confidence, candidates, body_type}`.
   **Consequence:** a `Book` must never be serialised as-is, to the database or to the wire. What
   is stored is a projection plus a separate private document. The good news is that the wire shape
   the frontend already expects *is* the privacy-safe subset — the seam is on our side.
2. **`Illustration.identity` is child-derived and is written onto every page**
   (`illustration/interface.py:32`). It is `Character.identity_key` (`drawing/interface.py:171`):
   the label plus an unsalted SHA-256 of the embedding. It is stable across books, so it links a
   child's books to each other and is not anonymous. It is a build-time cache key; after the book
   is built nothing reads it. **Recommendation: do not persist it.**
3. **`Audio`'s docstring applies the read-aloud rule to narration.** `speech/interface.py:17–21`
   says audio *"is discarded by default … and nothing writes one without a parent opt-in"*, citing
   `docs/adrs/`. There is no such ADR — `docs/adrs/` holds three unrelated documents. Scoping §2.4
   is about **read-aloud audio** (the child's own voice); narration is **synthesised output** and is
   a different risk. The two must be separated in the schema, because the bookshelf has to decide
   whether to keep narration or re-synthesise it on open — and narration may speak the
   character's name.
4. **Three sources disagree about whether drawings are stored at all.** `build_book` *requires* a
   durable `drawing_ref` for every book (`serving/book.py:59`), and the `Illustrator` docstring
   says it is "a `gs://` object in the drawings bucket". `privacy-guard` says drawings are "stored
   only where the parent opted in". Scoping §2.4 says drawings are stored under a pseudonymous ID
   as a matter of course. Resolved below by making `store_drawings` its own consent scope and
   letting a book outlive its drawing.
5. **The request half of the seam does not map to `StoryRequest`.** `api.js:65` sends
   `{subject, characterName, likes, ageMode, pages, avoid}`. `StoryRequest`
   (`story/interface.py:14`) has none of `pages`, `likes`, `avoid`; `api.js:78` asserts
   `StoryRequest.pages` exists, and it does not. The saved settings (`api.js:98`) also have no
   `target_words`, which scoping §5.3 P2/P3 calls the parent's main control. **The Book *response*
   can be served unchanged; the Book *request* cannot be, today.**
6. **`character_name` may be the child's own name** (`story/interface.py:32`), it is substituted
   into the title and every page (`api.js:73–75`), and §2.4 says no child names are needed. So the
   *content* of a stored book can be child PII even though the book is filed under a pseudonym.
   Filing a book under a pseudonymous ID does not make the book pseudonymous. See Option B.

### 1. Entities and fields

Collection paths are written Firestore-style; the field tables hold regardless of store.

**`parents/{uid}` — parent account.** Not child data.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `uid` | string (doc id) | no | Firebase Auth UID. The only identity in the system; everything hangs off it. |
| `created_at` | timestamp | no | Retention and the "pending consent for 30 days" sweep. |
| `status` | enum `active \| deletion_requested \| deleted` | no | A deletion that spans many documents needs a state to be resumable. |
| `policy_version` | string | no | Which privacy text this parent agreed to, so a change can force re-consent. |

The parent's **email is not copied here**. It lives in Firebase Auth, which is the thing that
deletes it. A second copy is a second thing to delete and a second thing to leak.

**`parents/{uid}/children/{child_id}` — child profile.** Pseudonym.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `child_id` | string (doc id) | identifier | Random UUIDv4. Everything about the child is filed under it. |
| `avatar` | enum from a fixed set | no | A parent with two children must tell them apart on the dashboard. A fixed set, not free text, so a name cannot be typed in (Question 5). |
| `age` | int (years) | yes | `StoryRequest.age` is required (`story/interface.py:23`) and drives the age mode. Years only — **never a date of birth**, which would be an identifier. |
| `age_mode` | enum `learn_to_read \| grow_vocabulary` | yes | The pipeline preset (scoping §1). Derivable from `age`, stored because a parent may override it. |
| `consent_state` | enum (see §6) | no | Denormalised from the consent records so the request-path gate is one read, not a subcollection query. The records remain authoritative. |
| `created_at` | timestamp | no | The pre-consent sweep. |

**`parents/{uid}/children/{child_id}/settings` — one document.** Parent-authored.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `pages` | int | no | Parent sets book length (scoping §5.3 P3). Mirrors `api.js:98`. |
| `target_words` | string[] | no | The words to teach. Drawn from the public Dolch/Fry/Kuperman lists, so not child data. **Missing from today's settings** (finding 5). |
| `avoid` | string[] | treat as yes | Themes to keep out (`api.js:100`). Parent free text, and "no stories about hospitals" can be about the child. Never logged, never exported. |
| `read_aloud` | bool | no | The ASR opt-in. Default false (`api.js:101`). Mirrors a consent scope; the consent record is authoritative, this is the UI's copy. |
| `store_narration` | bool | no | Whether synthesised narration is kept (Option E). |
| `voice` | string | no | `kids-ux` makes the voice list a privacy decision; the chosen voice must be recorded, not guessed. |

**`consents/{consent_id}` — append-only, and deliberately *outside* the parent subtree.** Never
updated; not reached by the erasure walk (Question 3). It sits at the top level precisely because
deleting a child or an account must not destroy the proof that consent was given — a record nested
under `children/{cid}` would be swept away by access pattern 10, which is the opposite of what
Question 3 asks for. **The price is explicit:** a surviving record keeps `uid` and `child_id`
linked after everything else about that child is gone. That linkage *is* the COPPA-versus-GDPR
tension, made concrete rather than designed away.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `uid`, `child_id` | string | identifiers | Which parent, for which child. Kept because the record is useless without them, and retained after erasure — see above. |
| `scope` | enum | no | Consent is per scope. A single boolean cannot express "books yes, training no". |
| `state` | enum `granted \| withdrawn` | no | Withdrawal is a new record, not an edit, so the history is intact. |
| `method` | enum `signed_form \| card_verification \| …` | no | COPPA verifiable parental consent requires knowing *how* it was verified. |
| `evidence_ref` | string (object name) | **see §7** | The signed form, in a parent-only bucket. Not the form itself. A consent form normally names the child, so this is the one place a child's name can legitimately exist — Question 2. |
| `actor_uid` | string | no | Which parent granted it. |
| `occurred_at` | timestamp | no | "Before any processing" is a claim about ordering; without this it cannot be shown. |
| `policy_version` | string | no | What they agreed to. |

No IP address, no device fingerprint, no user agent. They are the parent's personal data, they are
not required to make the record meaningful here, and keeping them means keeping them for years
(Question 3b).

**`…/children/{child_id}/drawings/{drawing_id}` — the drawing.**

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `drawing_id` | string (doc id) | identifier | Random UUIDv4. |
| `image_object` | string | ref to child data | Object name in the user-content bucket. Not a URL, not a path containing anything meaningful. |
| `content_hash` | sha256 hex | derived | The ledger's join key, and duplicate detection. Not reversible, carries nothing on its own. |
| `analysis` | map | yes | The **projection** of `DrawingAnalysis`: `description`, and per character `{label, confidence, candidates, body_type}`. This is what the parent and the shelf see. |
| `created_at` | timestamp | no | Ordering, retention. |
| `status` | enum `active \| orphaned` | no | `orphaned` = the bytes are gone but books still point here (Option C). |

**`…/drawings/{drawing_id}/private/sheet` — one document, read by the pipeline only.**

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `characters[].embedding` | float[] | **yes** | Page four must look like page one (`identity_key`, KAN-71). Nothing else needs it. |
| `characters[].keypoints` | array | **yes** | Reposing humanoids (KAN-42). |
| `characters[].crop_object` / `mask_object` | string | ref to child data | The character cut out of the child's own lines. |
| `characters[].reference_object` | string | ref | The storybook-style render; set by the stylise step, not the recogniser. |
| `characters[].approved` | bool | no | KAN-64's parent sign-off. `has_approved_reference` gates IP-Adapter. |

Split out as its own document for one reason: **least privilege and accidental serialisation.** A
handler that fetches the drawing document cannot leak the embedding, because it does not have it.

**`…/children/{child_id}/books/{book_id}` — the book.**

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `book_id` | string (doc id) | identifier | Random UUIDv4. |
| `created_at` | timestamp | no | **The bookshelf's sort key.** |
| `status` | enum `building \| ready \| refused \| failed` | no | The reader polls this; a refusal is a `Book`, not an error (`book.py` refusal path, `api.js:62`). |
| `title` | string | yes (may hold the name) | `Story.title`. |
| `cover_object` | string | ref | One image for the shelf, so the shelf is one read and one signed URL per book rather than a page fetch each. |
| `subject` | map `{label, confidence, candidates, body_type}` | yes | The projection of `Book.subject`. **Not** the `Character`. |
| `description` | string | yes | `Book.description` — what the recogniser said the drawing shows. |
| `drawing_id` | string \| null | ref | Null once the drawing is deleted (Option C). |
| `reading_level`, `consistency` | float | no | `Book` carries them and the parent dashboard shows them. |
| `safety` | map `{flagged, reasons}` | no | Served as-is. For a refused book the **verdict only** is kept; see §7. |
| `page_count` | int | no | The shelf shows it without reading the pages subcollection. |
| `request_snapshot` | map | yes (`character_name`) | `age_mode`, `target_words`, `pages`, `avoid`, and the name handling flag. Why: the parent dashboard must show what was asked for, and a rebuild must be reproducible. |

**`…/books/{book_id}/pages/{index}` — one document per page.**

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `index` | int (doc id, zero-padded) | no | Page order; `Illustration.page_index` and `Audio.page_index` key off it. |
| `text` | string | **yes** | The page. May contain `character_name` (finding 6). |
| `illustration_object` | string | ref | `Illustration.image_ref` resolves from this. |
| `alt_text` | string | no | Accessibility; `Illustration.alt_text`. |
| `conditioned_on_sketch` | bool | no | Provenance: did the child's drawing actually reach this page. |
| `narration_object`, `duration_s` | string, float | ref | Only if `store_narration` (Option E). |
| `word_timings` | array `{word, start, end}` | yes | Word-by-word highlighting and tap-to-hear are the teaching mechanism (`kids-ux`). Derived from `text`, so it inherits its sensitivity. |

`Illustration.identity` is **not** stored (finding 2). `Illustration.subject` is redundant with the
book's `subject.label` and is not stored either.

**`…/children/{child_id}/words/{word}` — the word jar.**

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `word` | string (doc id) | no | **Constrained to the Dolch/Fry/Kuperman lists and the parent's target words.** A word the child typed or spoke is never admitted, so the jar can never accidentally hold a name. |
| `list_name` | string | no | Which list it came from, mirroring `WORD_LISTS.list_name`. |
| `first_seen_at`, `times_seen`, `times_tapped` | timestamp, int | yes (behavioural) | Scoping §5.3 P2, §6 "words mastered / struggling". A tap means "did not know it". |
| `mastered_at` | timestamp \| null | yes | The learner-profile loop feeds the next story's target words. |

Counts, not events. No per-tap event rows, so there is no behavioural timeline to leak or to delete.

**`deletions/{entry_id}` — the deletion ledger. Top-level, outside the parent tree.**

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `record_id` | string | opaque | The `drawing_id` of a deleted contribution. |
| `content_hash` | sha256 hex | derived | So exclusion still works if the same bytes were admitted under another id. |
| `deleted_at` | timestamp | no | Which freezes must honour it. |
| `reason` | enum `parent_delete \| account_delete \| consent_withdrawn \| retention` | no | Audit, and it distinguishes "they asked" from "it expired". |

**It holds no `child_id`, no `uid`, and nothing about a parent.** It must survive the deletion of
everything it refers to, so it must be safe to keep forever. Put another way: the ledger is the
only place where keeping data *is* the privacy measure.

**Dropped on purpose.** Fields that looked useful and are not here: `books_count` (derivable),
`last_opened_at` per book (a behavioural timeline nobody reads), `device`/`platform`, the parent's
display name, any `child_name`, `Illustration.identity`, per-page `subject`, and any event log
keyed to a child.

### 2. Where the bytes live

| Thing | Where | Why |
|---|---|---|
| Structured documents above | Firestore | Small, queried by key path, needs a listener for build progress. |
| Drawings, crops, masks, references, page illustrations, narration (if kept), consent evidence | **A new bucket, `gs://yip-user-content`** | Blobs. Never in the database. |
| Embeddings, keypoints | Firestore (private document) | A few KB of floats *(verify the 1 MiB document limit)*; putting them in GCS would mean a second object to delete for no gain. |
| Training corpus (public datasets) | `gs://young-illustrators-primer-data` | Existing, and unchanged. **No production child data ever enters it** — see §5. |
| Contributed drawings, if Question 4 says yes | **a new bucket, `gs://yip-contributions`** | Versioning off, lifecycle TTL, its own manifests. §5 explains why it cannot be a zone of the training bucket. |
| Model artefacts | the models bucket from S1 | Unchanged. |

**Separate buckets, and that is the point.** The user-content bucket has
**object versioning OFF** (the training bucket has it ON, by design, which makes deletion
impossible there), the shortest soft-delete window the service allows *(verify — the GCS
soft-delete default changed and is not zero)*, uniform bucket-level access, and its own service
account. `src/primer/data/README.md` states the rules that make the training bucket unsuitable:
*"Versions can't be overwritten"*, *"never modify or delete anything under `raw/` or
`metadata/versions/`"*, and old dataset copies are kept.

**Object naming.** Every object is `<kind>/<random-uuid>` and nothing else:
`drawings/8f3c…`, `pages/1a7b…`. Not the `child_id`, not the label, not the uploaded filename, not
a date. A prefixed layout (`drawings/{child_id}/…`) would make deletion a single prefix sweep, and
it is tempting; it is rejected because the object name travels into signed URLs, access logs and
the browser's network panel, and it would make every object belonging to one child enumerable from
one leaked URL. **The cost of rejecting it:** deletion becomes index-driven (walk the documents,
delete each named object), so a crashed delete can leave an orphan, so §5 adds a sweeper.

**How they reference each other.** The reference points one way: a Firestore document holds an
object *name* (not a URL, not a signed URL — those expire and would be stale on read). The object
holds no back-reference and **no custom metadata** identifying the child; GCS object metadata is
visible wherever the object listing is. To serve an image the API mints a short-lived V4 signed URL
per request (Option G) and returns it as `Illustration.image_ref` — which is exactly what
`image_ref`'s docstring already allows: *"a URI or cache key, never image bytes"*.

**Encryption and transport** (§2.4 requires both). Firestore and GCS encrypt at rest by default
with Google-managed keys; CMEK on `yip-user-content` and `yip-contributions` is available and is
the S1 owner's call *(verify CMEK support for the Firestore edition chosen)*. In transit: HTTPS
only, `yip-api` behind Cloud Run's managed TLS, signed URLs are `https://` and short-lived, and
nothing child-derived crosses an origin boundary — `api.js:16` already states there is no other
origin. IAM: one service account per consumer (API, pipeline, sweeper, analytics), each with the
narrowest role that works, which is the reason the ledger is kept apart from the books (§3, §5).

**What the pseudonymous ID may and may not be derived from.** `child_id` is a **random UUIDv4**,
generated server-side.

- May be derived from: nothing. Randomness is the whole property.
- **May not** be: a hash of the parent's email or UID (a hash of an identifier is still an
  identifier, and a known email can be tested against it); a hash of a child's name or birthday
  (same, and the input space is small enough to enumerate); a device id; a sequence number (leaks
  how many children exist and their order); **UUIDv7 or ULID**, which embed a creation timestamp —
  a child_id would then disclose when the profile was made, and timestamps correlate across
  systems. The privacy-guard human checklist already says "random UUID"; this spells out what that
  rules out.

### 3. The store

**Confirmed: Firestore in Native mode**, conditional on the nesting below and on Question 1.

The whole access pattern set is "one parent's subtree, by key path". The bookshelf is a single
subcollection ordered by one field. There is no join, no cross-child query, no aggregation in the
request path. Firestore's weaknesses — no joins, no `GROUP BY`, weak ad-hoc querying — fall
entirely outside it. What carries the verdict: **key-path reads**, **no instance to pay for while
the project is idle** (this is a course project that sits unused for days), **a recursive subtree
delete**, and **S1 already provisioning it**, so choosing it costs no new infrastructure decision.

Two things often listed as Firestore advantages **do not apply here** and are not claimed:
per-document security rules keyed on the signed-in UID are bypassed by the server-side client
library, and `yip-api` is the only thing that talks to the database (`api.js:16`: "there is no
other origin"); and a realtime listener inside `yip-api` still reaches the browser as SSE or
polling, which is exactly the cost charged against Cloud SQL below. The long build — illustration
alone is 39–44 s a page (`api.js:26`) — makes "is it ready yet" a real problem either way, and the
answer is a status field plus polling, in both stores.

Layout: `parents/{uid}/children/{child_id}/{books,drawings,words}/…`, with `consents/` and
`deletions/` at the top level because both must outlive the subtree. The nesting is not
cosmetic — it is what makes "delete this child" a single subtree operation and what lets a security
rule say "the signed-in UID must equal the first path segment" once, for everything.

**What it costs, stated honestly:**

- **No referential integrity.** `books.drawing_id` is a string. There is no `ON DELETE SET NULL`;
  Option C's orphaning is application code, and it needs a test that fails without it.
- **Deletion is code we write.** A recursive delete is a client-side walk. It can fail halfway.
  §5 orders the steps so that a half-finished delete is still *correct*, only incomplete.
- **IAM is coarse.** Firestore IAM is roughly database-wide *(verify whether named databases plus
  IAM conditions can isolate child data from the analytics and pipeline service accounts)*. This is
  the single biggest argument against Firestore here, and it is why the deletion ledger lives
  somewhere the pipeline can read **without** any access to books (§5).
- **The location is permanent** *(verify)*. It cannot be changed after creation, which makes it a
  GDPR-K decision taken once, before the first write. It belongs in the first slice.
- **No analytics.** Scoping §10 wants learning KPIs. They must come from an export of
  **aggregates only** (§5), not from per-child rows in BigQuery.

**Rejected: Cloud SQL (Postgres).** It wins on exactly the costs above — real foreign keys,
`ON DELETE CASCADE` doing the orphaning for us, SQL for the dashboard, row-level security, and
grant-level isolation of the ledger. It loses on: an always-on instance billed whether or not
anyone reads a book; a connection pool in front of Cloud Run's scale-to-zero; and schema
migrations, which is a whole tool this project does not have. For a project whose request
path is a key-path read, that is a large bill for a feature set used once. **If Question 4 is
answered "yes, we train on production data", revisit this** — a relational store makes the
exclusion join far easier to get right.

**Not a store, but needed:** the ledger (§5) and the aggregate export.

### 4. Access patterns

| # | Pattern | Query | Index |
|---|---|---|---|
| 1 | **The bookshelf**: this child's books, newest first | `children/{cid}/books` `orderBy(created_at, desc)` `limit(20)` | Automatic single-field descending index. **No composite index** — this is the payoff of the subcollection layout. |
| 2 | The bookshelf, finished books only | add `where(status == "ready")` | Composite `(status asc, created_at desc)`. Needed **only** if we filter; prefer filtering client-side at 20 docs. |
| 3 | Open a book | `get(books/{bid})` + `books/{bid}/pages` `orderBy(index)` | Key lookup; automatic. |
| 4 | "Is it ready yet" | `get(books/{bid})`, polled; or a listener inside `yip-api` fronted by SSE | None. |
| 5 | Parent dashboard: my children | `parents/{uid}/children` | Automatic. |
| 6 | Settings, on every build | `get(children/{cid}/settings)` | Key lookup. |
| 7 | **Consent gate, on every request** | `get(children/{cid})` → `consent_state` | Key lookup. One read, which is why it is denormalised. |
| 8 | Word jar | `children/{cid}/words` `where(mastered_at == null)` `orderBy(times_seen, desc)` | Composite `(mastered_at asc, times_seen desc)`. |
| 9 | Pick the next target words | same as 8, `limit(n)` | Same. |
| 10 | **Delete a child** | collect every object name — `drawings[].image_object`, each `drawings/*/private/sheet` crop, mask and reference, `books[].cover_object`, `books/*/pages[].illustration_object` and `narration_object` — then recursive delete of `children/{cid}`. `consents/` is top-level and is **not** touched. | None. Sequential walk. |
| 11 | Delete the account | repeat 10 per child, then `parents/{uid}` | None. |
| 12 | Pre-consent sweep (nightly) | collection group `children` `where(consent_state == "pending_consent")` `where(created_at < now-30d)` | Collection-group composite `(consent_state asc, created_at asc)`. The one query that crosses parents, and it reads no content. |
| 13 | Orphan sweep (weekly) | list bucket; for each object, is it referenced | None in Firestore; a bucket listing. |
| 14 | Training export | **not a Firestore query** — see §5 | — |
| 15 | Learning KPIs | scheduled job writes aggregate rows to BigQuery | None. No per-child row ever reaches BigQuery. |

Pattern 1 is the brief's reason for existing and it needs no index that does not already exist.
Pattern 12 is the only cross-parent query in the design, and it was added because "a profile that
never got consent must not linger" is itself a privacy requirement.

### 5. Deletion and retention

**Scopes.** A page is never deleted alone. The three real operations are: delete one book, delete
one child, delete the account.

**Order of operations — this order is the design.**

1. **Write the ledger entries first.** If the delete crashes after this, the item is already
   excluded from every future dataset version. Exclusion is the promise that is hardest to repair
   later, so it is made first.
2. Mark `status = deletion_requested` so a resumed run knows what it was doing.
3. Delete the GCS objects, by name, from the documents.
4. Delete the Firestore documents (deepest first).
5. Verify: the subtree is empty, and the sweeper will catch any object step 3 missed.

Idempotent throughout. A retry re-walks and finds less to do.

**A book whose drawing has been deleted.** Recommended (Option C): the book survives, the drawing
does not. `books.drawing_id` becomes null, `source_deleted_at` is set, the crop, mask, reference,
embedding and keypoints go with the drawing, and the book is marked not-rebuildable (there is
nothing left to condition on, so "make another one like this" must be hidden rather than fail).
**The residual risk, stated:** the page illustrations are derived from the child's drawing and
still carry the character's design. Deleting the drawing does not unmake them. A parent who meant
"remove my child's artwork" may reasonably expect it to; the UI must say which one it is doing.

**Propagation into the training corpus — the hard requirement.**

The existing frozen-version world (`src/primer/data/README.md`) is built to make deletion
impossible: versions record exact GCS object generations, the bucket has object versioning on so
a version "reads back identically even if files are later replaced", `metadata/versions/` and
`raw/` are never modified, and old copies of datasets are kept. That is correct for public
CC-BY corpora and wrong for a child's drawing.

So the design rule is: **production child data never enters `gs://young-illustrators-primer-data`
at all** — not `raw/`, not `processed/`, not `metadata/versions/`. The existing bucket keeps exactly
the guarantee it has today, and every rule in `AGENTS.md` about not touching `raw/` or
`metadata/versions/` stays literally true because there is nothing of a child's in there to touch.

Contributions live in a **bucket of their own**, `gs://yip-contributions`: object versioning off, its own
service account, its own lifecycle TTL, and its own version manifests (`versions/<tag>.json`) that
are *not* under the data bucket's `metadata/versions/` and are therefore deletable without breaking
any rule or any existing version. A contribution reaches a training run only through a job that:

1. reads the **deletion ledger** and the per-child `train_on_contributions` consent;
2. copies the eligible, non-deleted, consented items into `gs://yip-contributions` in the house
   schema from `schemas.py`, with `license` and `attribution` set to the consent record's id — so
   `AGENTS.md`'s "every processed record carries `license` and `attribution`" is satisfied with the
   parent's grant standing as the licence;
3. writes its own manifest there, so a training run cites *two* data versions: the immutable public
   `primer-data` version and a disposable contribution version.

**This does not exist in the tooling and will not work by accident.** `primer-data version` freezes
*everything in `processed/`* as one tag, in one bucket, and tags cannot be overwritten — there is
no notion of a second, expiring version family today. Supporting the above is a code change to
`primer.data` (a second store root, or a `--scope` on `version`), and it is the data-area owner's
call, not S9's. Question 14.

The ledger is stored where **the pipeline's service account can read it without any access to
books, pages or profiles** — it carries only opaque ids. With Firestore's coarse IAM, that likely
means a separate database or a small GCS/BigQuery table rather than a collection beside the books
*(verify what named databases + IAM conditions allow)*.

**Today the propagation set is empty.** No production ingest exists: `configs/sources.yaml`
registers ten sources and every one is a public corpus. That is the best possible moment to build
the ledger and the consent flag,
because **consent cannot be gathered retroactively**: a drawing collected before
`train_on_contributions` existed was never licensed for training, and no later checkbox fixes it.

**What cannot be undone. Say this to parents in these words, not softer ones.**

1. **A frozen version that already contains the item.** Once a version has been frozen, it cannot
   be edited — the README's whole guarantee is that it cannot. Deletion excludes the item from
   **future** versions only. Two ways out, and a third that is better: (i) leave past versions
   intact — reproducible, but the bytes survive; (ii) delete the copy out of the frozen version,
   which makes `read_dataset(version=…)` unreproducible and contradicts the README's "reads back
   identically"; (iii) **recommended (Option D):** contributions are frozen only into contribution
   versions in `gs://yip-contributions`, retained for a bounded window (propose 90 days) and then
   deleted wholesale. Those manifests are not under the data bucket's `metadata/versions/`, so
   deleting them breaks no rule and no existing version; the public corpus stays immutable exactly
   as it is today, and "excluded from future versions" gains a horizon measured in months rather
   than forever.
2. **Model weights already trained on such a version.** Deleting a drawing does not untrain a
   model. The only remedy is retraining on a version that excludes it, which happens on the next
   training cycle. If the `*-contrib` TTL is adopted, this is bounded too. The privacy text must
   not imply that deletion reaches into a deployed model, because it does not.
3. Nothing leaves to a third party today — every model in §5.3 is self-hosted. If a hosted LLM is
   ever used for story generation, the prompt (which contains `character_name` and the drawing
   description) leaves our control and this list grows an item. *(Inference from §5.3, not a
   measurement.)*

**Windows during which deleted data persists.** Each must be configured, and each is *(verify)*:

| Place | Default behaviour | What to do |
|---|---|---|
| Firestore PITR | retains a recoverable window (≈7 days) | Decide whether to enable it at all; if yes, the deletion promise must say "within N days". |
| Firestore backups | scheduled, retained | Short retention, or none for the child subtree. |
| GCS soft delete | non-zero by default on new buckets | Set to the minimum on `yip-user-content`. |
| GCS object versioning | on for the data bucket | **Off** for `yip-user-content`. |
| Cloud Logging | ~30 days | This is *why* "no child data in logs or URLs" is a hard rule: a log entry cannot be deleted per-child. |
| BigQuery time travel | ~7 days | Avoided entirely by exporting aggregates only (pattern 15). |

**Retention defaults to propose.** Drawings and books: kept until deleted — the product promise is
a shelf. Read-aloud audio: never stored unless opted in; if opted in, ≤30 days. Narration: not
stored at all in v0 (Option E). Pending-consent profiles: deleted after 30 days (pattern 12).
Refused or failed builds: purged after 24 hours, text not kept (§7). Consent records: see
Question 3.

### 6. Consent, as a state machine

```
(no child)
    │ parent adds a child
    ▼
pending_consent ──────── 30 days, nothing granted ────────► deleted (swept)
    │ verifiable parental consent recorded
    ▼
active ──── parent withdraws core_processing ────► withdrawn ────► (erased)
    ▲                                                  │
    └───────────── re-grants (new record) ─────────────┘
```

`consent_state` has exactly three stored values: `pending_consent`, `active`, `withdrawn`.
"Erased" and "deleted" are in brackets because they are not values — the document is gone, and the
only trace is the top-level consent record and any ledger entries.

**`pending_consent` — what exists.** `parents/{uid}` and `children/{child_id}` with `avatar`,
`age`, `age_mode`, `created_at`. Settings may exist. **Nothing else may.** No drawing document, no
object in any bucket, no book, no word jar entry.

**What the API must refuse while `consent_state != active`:** `POST /v1/drawings`,
`POST /v1/books`, `POST /v1/books:dryRun` when a real drawing is attached, and any read-aloud
endpoint. `403` with a machine-readable code, and — this is the part that is easy to get wrong —
**refused before the request body is read to disk or to GCS.** Buffering the upload and then
deleting it is still processing a child's drawing without consent; the check belongs ahead of the
body parse, not after it. `GET` of the (empty) shelf, settings writes, profile edits and delete are
allowed, so the parent is never locked out of the controls.

**Granting, in one transaction:** append a top-level `consents` record (`uid`, `child_id`, `scope`,
`state=granted`, `method`, `evidence_ref`, `actor_uid`, `occurred_at`, `policy_version`) **and**
set the child's `consent_state`. Two writes that must not diverge; the record is authoritative and the flag is a
cache, so a mismatch is resolved in the record's favour.

**Scopes and what each unlocks:**

| Scope | Default | Without it |
|---|---|---|
| `core_processing` | must be granted | Nothing happens at all. |
| `store_drawings` | off | The drawing is processed in memory and the object deleted when the build finishes. A book still exists; it just cannot be rebuilt. This is the state that resolves finding 4. |
| `store_narration` | off | Narration is re-synthesised on open (Option E). |
| `read_aloud_audio` | off | ASR is off. Audio is never written. |
| `train_on_contributions` | off | The drawing is never copied into a contribution corpus. **This is the default, and Question 4 asks whether it is ever anything else.** |

**Withdrawal.** A new record with `state=withdrawn`. Effects by scope: `train_on_contributions` →
every existing contribution of that child is written to the deletion ledger immediately, and no
future freeze includes them; `store_drawings` → drawing objects deleted, books orphaned per
Option C; `core_processing` → `consent_state=withdrawn`, every mutating endpoint refuses, and the
subtree is scheduled for erasure. Withdrawal never silently keeps working on "data we already
have".

**The tension nobody can design away:** COPPA wants us to be able to *show* that consent was
verified; GDPR-K wants erasure on request. Keeping a consent record after erasing the child is
keeping evidence that a particular parent had a particular child using this service. Question 3.

### 7. What is deliberately NOT stored

- **The child's name, in any structured field.** Two honest exceptions, both named rather than
  hidden: `character_name`, which lives in a book's `request_snapshot` and in page text because the
  product speaks it aloud (Option B); and the scanned consent form behind `evidence_ref`, which a
  real form will name the child on. The form sits in a parent-only bucket, is never read by the
  request path, and is covered by Question 2 — if the form can be worded without the child's name,
  it should be.
- **Date of birth.** `age` in years is enough for the age mode; a DOB is an identifier.
- **Faces or photographs.** v0 accepts canvas PNGs only. A "photograph the drawing on the table"
  path would bring hands, faces and a room into the frame and needs its own decision — it is not
  in this design.
- **Location, IP of the child's session, device or browser identifiers.**
- **Read-aloud audio and ASR transcripts.** §2.4 says audio is discarded by default; the transcript
  is worse, because it is free text the child produced, which the privacy-guard checklist bans from
  logs and BigQuery. Only the derived per-word outcome reaches the word jar, and only for words
  already on a public list.
- **Any free text the child produced or spoke**, anywhere.
- **`Illustration.identity`** (finding 2) — a build-time cache key that would otherwise become a
  cross-book linking identifier written onto every page.
- **The text or prompt of a refused book.** `build_book` returns a `Book` with `safety.flagged`
  and empty pages for a refused *request*, and a `Book` with the story text for a refused *story*.
  Persist the verdict and the reasons; do not persist the text. Keeping a corpus of exactly the
  material we judged unsafe, filed under a child, is the worst of both worlds.
- **Per-event behavioural rows.** Counts in the word jar, not a timeline.
- **Anything in a URL.** `kid.js:3–5` already refuses a router for this reason: *"the URL is the
  one place a value survives into history, referrers and server logs."* The database design must
  not undo that by putting content-derived names into object paths (§2).

### 8. How it meets the existing seam

`app/js/api.js` is the only place the UI touches data, and it mirrors the dataclasses field for
field (`api.js:9–13`). `yip-api` must serve those shapes unchanged.

| `api.js` function | Endpoint | Assembled from |
|---|---|---|
| `analyse(drawing)` | `POST /v1/drawings` | Returns the **projection**: `{description, characters:[{label, confidence, candidates, body_type}]}` — exactly `fixtures/analysis.json`, exactly what `DrawingAnalysis` holds minus the private sheet. Nothing to strip at the boundary, because the embedding was never in the response object. |
| `buildBook(request)` | `POST /v1/books` → `GET /v1/books/{id}` | `{subject, story:{title,pages}, illustrations, narration, reading_level, consistency, safety:{flagged,reasons}, description}` from the book document plus its `pages` subcollection. `story.pages` is `pages[].text` in index order; `illustrations[i].image_ref` and `narration[i].audio_ref` are short-lived signed URLs, which `image_ref`'s own docstring permits. |
| *(new)* `shelf()` | `GET /v1/children/{cid}/books` | Access pattern 1. Returns `{book_id, title, cover_ref, created_at, status, page_count}` — the shelf never fetches pages. |
| `loadSettings` / `saveSettings` | `GET`/`PUT /v1/children/{cid}/settings` | The settings document. Today `localStorage` (`api.js:93`); the shapes match except for the missing `target_words`. |
| `forgetEverything` | `DELETE /v1/children/{cid}` | §5. Today it clears one `localStorage` key (`api.js:115`), which is the entire deletion story at present. |

Three gaps the frontend will feel, all on the **request** side (finding 5): `StoryRequest` has no
`pages`, `likes` or `avoid`, and the settings have no `target_words`. The response side needs no
frontend change at all. Recommendation: grow `StoryRequest` rather than map in the API, since
`api.js:78` already documents `StoryRequest.pages` as if it existed — a one-field-at-a-time slice,
not part of S9.

Ids in URL paths: `child_id` and `book_id` are opaque random UUIDs and may appear in paths, where
they will be written to Cloud Run request logs. That is acceptable **because they are random and
carry nothing**; it is also exactly the line that must not move. Nothing derived from a drawing,
a name or a label ever appears in a path, a query string, a Pub/Sub attribute or an object name.

## Options

**A. The store.** *(1) Firestore* — recommended; §3 has the reasoning and the costs (no FKs,
deletion is our code, coarse IAM, permanent location, no analytics). *(2) Cloud SQL Postgres* —
real cascades and SQL, costs an always-on instance, polling instead of listeners, and a migration
tool the project does not have. *(3) Firestore + a Postgres ledger* — the ledger is the one thing
that wants to be elsewhere anyway; a small cost for the cleanest IAM boundary. Revisit (2) if
Question 4 is answered "yes".

**B. The character's name in stored text.** *(1) Store it verbatim in every page* — simplest, and
makes every page document child PII. *(2) Store `{name}` tokens in the pages and the name exactly
once per book, in `request_snapshot`* — recommended; the fixture already does this (`book.json`
ships `"{name}"`, `api.js:73–75` substitutes), so the pattern exists. The name belongs to the
character, not to the child profile, so it is per book: two books can name two different
characters, and deleting one book takes its name with it. **Costs, which are real:** narration audio bakes the spoken
name in, so stored narration defeats it (which is one more reason for Option E); an LLM will
inflect and possessivise a name ("Zip's", "Zippy") and a naive token will not survive that, so the
writer must be prompted to use the token verbatim and the output checked; the title too.
*(3) Never accept a name* — cleanest, and removes a feature `StoryRequest.character_name` was
built for (KAN-92). Recommend (2), with (1) as the fallback if the writer cannot hold the token,
and in that case the book document is simply classed as child data.

**C. A book whose drawing was deleted.** *(1) Cascade* — deleting the drawing deletes its books;
honest about derivation, and it empties the shelf, which is the feature we are building.
*(2) Orphan* — recommended; the book stays readable, every character artefact goes, rebuild is
disabled, and the residual risk (§5) is disclosed. *(3) Ask at delete time* — the right UI on top
of (2), not an alternative to it.

**D. Deletion's reach into training.** *(1) Never admit production data to training* — perfect
compliance, and it discards the feedback loop scoping §2.2 and §6 both describe. *(2) Admit and
exclude at freeze* — the ledger works, but a frozen version keeps a copy forever. *(3) Admit into
contribution versions in their own bucket with a TTL* — recommended; bounded exposure, the public
corpus stays immutable and untouched, and nothing under `metadata/versions/` is ever deleted. **Two
costs:** `primer-data` has no second version family today and needs a code change (Question 14);
and a model trained on contributed data must be retrained inside the window, or it becomes the
unremovable copy.

**E. Narration storage.** *(1) Re-synthesise on open* — recommended for v0: zero audio at rest,
matches the audio promise in the plainest way, and sidesteps Option B's "the name is in the audio"
problem. **Cost:** a CPU TTS call on every book open, and the word timings must be regenerated or
stored separately (store them — they are text-derived, not audio). *(2) Store behind
`store_narration`* — instant replay, one more opt-in, one more object class to delete.

**F. Object naming.** *(1) `<kind>/<uuid>`* — recommended (§2). *(2) `<kind>/{child_id}/<uuid>`* —
one-call prefix deletion, at the cost of a linkable identifier in every signed URL and access log.

**G. Image delivery.** *(1) Short-lived V4 signed URLs* — recommended; the browser fetches GCS
directly, the API stays cheap, and the URL contains only a random name. **Cost:** for its lifetime
the URL is a bearer token, so keep it to minutes and never log it. *(2) Proxy through `yip-api`* —
full control and revocability, and every page image now costs a Cloud Run request.

## Questions to decide

1. **Which Firestore location, and is it acceptable that it is permanent?** *Recommended:* a US
   multi-region for the course project, recorded as a decision with its GDPR-K consequence written
   down. *Decides:* the S1/infra owner, before the first write.
2. **How is verifiable parental consent actually obtained for the pilot, what does
   `method`/`evidence_ref` hold, and does the form name the child?** *Recommended:* `signed_form`
   plus the scan in a parent-only bucket, matching scoping §2.4 Plan A; and word the form so it
   identifies the *parent* and the `child_id`, not the child by name — if that is not acceptable
   to whoever drafts it, §7 must disclose that the one stored copy of a child's name is the form.
   *Decides:* the project owner, with the instructor's IRB answer.
3. **(a) Do consent records survive erasure, and for how long? (b) Do we record the granting
   parent's IP?** *Recommended:* (a) yes, the record minus anything about the child, for 3 years,
   disclosed in the privacy text; (b) no. *Decides:* the project owner; worth asking the
   instructor, since it is the clearest COPPA-versus-GDPR conflict in the design.
4. **Is production child data ever used for training in this project?** *Recommended:* **no** for
   the MVP — build the ledger, the consent scope and the refusal, and leave the export unbuilt.
   Scoping §2.2 lists production data as a training source, so this is a change to that row and
   needs to be said out loud. *Decides:* the project owner.
5. **May a parent type a nickname for a child profile?** *Recommended:* no — a fixed avatar set.
   The moment the field is free text it will hold a real name, and §2.4 says no child names are
   needed. *Decides:* the product owner.
6. **Cascade or orphan when a drawing is deleted (Option C)?** *Recommended:* orphan, with the UI
   saying which. *Decides:* the product owner.
7. **Is narration stored (Option E)?** *Recommended:* no in v0. *Decides:* the product owner with
   the speech-area owner.
8. **Does the child profile store `age` in years?** *Recommended:* yes — `StoryRequest.age` needs
   it; never a DOB. *Decides:* the story-area owner.
9. **Who owns `gs://yip-user-content`, its IAM and its lifecycle rules, and does it belong in S1's
   Terraform?** *Recommended:* yes, S1, as a separate bucket from both the data and models buckets.
   *Decides:* the S1 owner.
10. **Does `StoryRequest` grow `pages`, `likes` and `avoid`, or does `yip-api` map them (finding
    5)?** *Recommended:* grow `StoryRequest`; `api.js:78` already assumes it. *Decides:* the
    story-area owner.
11. **Is `Audio`'s docstring corrected to separate narration from read-aloud audio, and is the ADR
    it cites written (finding 3)?** *Recommended:* yes to both; the ADR records the audio promise
    that several files already cite as though it existed. *Decides:* the speech-area owner.
12. **Does the deletion ledger live in a second Firestore database, GCS or BigQuery?**
    *Recommended:* whichever gives the pipeline read access with **no** access to books — verify
    what Firestore named databases plus IAM conditions actually allow before choosing.
    *Decides:* the S9 owner with the S1 owner.
13. **Is Firebase Auth the identity provider for parent accounts?** No document in the repo says
    so, and this design assumes it (the `uid` key, and "the email lives in Auth, not in
    Firestore"). *Recommended:* yes — it is the cheapest way to not store a password, and it keeps
    the one piece of parent PII out of our database. *Decides:* the S9 owner.
14. **Who changes `primer-data` so a contribution corpus can be frozen and expired separately?**
    The tool freezes everything in one `processed/` zone under one tag, and tags cannot be
    overwritten, so Option D(3) does not work as the code stands. *Recommended:* only do this if
    Question 4 is yes; then a `--scope`/second-store-root change, built by the data area, not by
    S9. *Decides:* the data-area owner.

## Candidate slices

Ordered so that what cannot be changed later comes first.

1. **S-db1 · The schema and the consent gate, as code.** Dataclasses for the entities above plus a
   `BookStore` Protocol with a fake, in `src/primer/serving/`. The consent state machine and the
   pre-consent refusal are pure functions with tests. No cloud, no Firestore. Usable on its own:
   `build_book` gets a place to put a book, and the refusal is provable in a unit test.
2. **S-db2 · Firestore and `gs://yip-user-content` in Terraform** (folded into S1). Location,
   versioning off, soft-delete minimum, uniform access, one service account per consumer, and the
   ledger's home per Question 12. **First, because none of it can be changed later.**
3. **S-db3 · The Firestore implementation of the Protocol**, with the emulator in tests. Access
   patterns 1, 3, 5, 6, 7.
4. **S-db4 · The bookshelf endpoints and `api.js` switched off fixtures.** The user-visible payoff.
5. **S-db5 · Deletion**: ledger writes, the ordered walk, orphaning per Option C, the pre-consent
   sweep and the orphan sweeper, each with a test that fails without it.
6. **S-db6 · Consent screens** in `parent.html`, including per-scope grant and withdrawal.
7. **S-db7 · The word jar**, once 1–5 exist.
8. **S-db8 · Contribution export and freeze-time exclusion** — only if Question 4 is answered yes,
   only after 5, and only once Question 14's `primer-data` change exists. This slice belongs to the
   data area, not to serving.

## Recommendation

Build S-db1 and S-db2 next, in that order, and do not write a document to Firestore until
Questions 1, 2, 4, 5 and 12 are answered — all five change something that cannot be changed
afterwards (the database location, what a consent record means, whether a contribution corpus
exists at all, whether a free-text name field is ever created, and where the ledger lives).

The store question itself is settled: **Firestore, with the parent-owned subcollection layout**,
because every request-path access is a key-path read into one parent's subtree and the bookshelf
needs no composite index. What Firestore does badly — referential integrity, coarse IAM, analytics
— lands on the deletion path and the ledger, and those are the two places this design already
treats as special.

Before starting: S1 must exist (or S-db2 must be built as part of it), and someone must answer
Question 4, because "do we ever train on a child's drawing" is the difference between a schema with
a contribution corpus and one without.
