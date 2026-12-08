---
title: The app database — accounts, books, themes, consent, deletion, and the bookshelf
type: brief
created: 2026-12-05
updated: 2026-12-06
status: draft
author: rishiparekh
jira: [KAN-164]
tags: [serving, persistence, postgres, firestore, privacy, coppa, deletion, auth, themes]
related: [app-store-postgres-and-identity-platform, mvp-cloud-deploy, model-stages-and-data-coverage]
---

# The app database — accounts, books, themes, consent, deletion, and the bookshelf

> **The store question was decided on 2026-12-06, against this brief.**
> See `app-store-postgres-and-identity-platform`.
> The app's operational data lives in **Postgres** with Alembic migrations, and **Identity
> Platform** holds the parent credential (Question 13: yes) and sends a built-in
> verification **link** rather than a six-digit code (Question 15). The text below is kept
> as written, because the argument it makes for Firestore is a real one and the ADR
> answers it rather than pretending it was never made.
>
> What to re-read, and how. **§3's verdict is superseded** — read its *costs* list, which is what
> decided it. **§1, §3 and §4**: the parent-owned subtree is now tables keyed on `uid` and
> `child_id`, as `tools/demo/store.py` already has them; §4's Index column becomes ordinary btree
> indexes instead of declared composite ones, which is a simplification rather than a loss, and
> its patterns 11 and 19 lose `verifications/{uid}` along with the one-time code. **§7** loses the
> one-time code, its hashing, its attempt counter and its resend limiter, and keeps the parent
> gate entirely — the gate is the part no identity provider does for us.
>
> **§2 and §5 are not untouched — an earlier draft of this note said they were, and that was
> wrong.** The bytes still live in GCS, and §5's ordering rule still governs: ledger first, then
> the mark, then the objects, so a half-finished deletion is still correct. But everywhere either
> section reasons *about Firestore* is now wrong, and one of those places carries a privacy
> promise — §2's 1 MiB document limit, §2's CMEK-per-edition note, §5's step 4 "delete the
> Firestore documents", §5's "Firestore's coarse IAM", and §5's retention row, whose recovery
> window is the "within N days" the deletion promise has to state and now has to come from Cloud
> SQL's backups and PITR — along with §2's object reference and its encryption-at-rest note, and
> §5's second retention row, which named Firestore backups. Each is marked where it stands, and
> so are the two places that still *recommend* Firestore to a reader who lands on them: §3's
> verdict and the **Options** list's A. **§6, §8 and §9** — consent, the review gate, themes —
> genuinely do not turn on the store.

## Problem

Nothing in this product is persisted. `app/js/api.js` answers from fixtures, parent settings live in
one `localStorage` key (`api.js:93`), and `forgetEverything()` clears that key and `sessionStorage`
and nothing else (`api.js:115`). A child who closes the tab loses the book. The immediate driver is
a **bookshelf** — come back tomorrow and the story is still there — but a bookshelf is the easy
half. The hard half is that the moment anything is stored, four commitments in
`docs/project_scoping.md` §2.4 become schema problems rather than policy statements: parent-owned
accounts, verifiable consent *before any processing*, pseudonymous storage, and a right to delete
that **"also covers the training data"**.

`docs/plans/mvp-cloud-deploy.md` S9 said "Firestore for books and settings" in one clause, with
no access patterns behind it *(this branch rewrote that clause to Postgres — 2026-12-06)*. S9 has not been built; `yip-api` does not exist; `infra/` holds
no Terraform (only `infra/airflow/` and `infra/mlflow/`), so nothing has been provisioned and every
decision here is still free.

**The owner has since specified the product flow**, and it is folded into the sections below rather
than appended: a parent account with email, password and a one-time code; a parent dashboard;
several child profiles per parent, each with a name, an age and a gender (**gender since withdrawn
by the owner, and with it any pronoun field** — §1); a per-child **theme**
driving the look of three child surfaces; **view, delete, archive and rate** from the dashboard; a
per-child **story library** of thumbnail-plus-title; **tap to hear** or **add new** from that
library; generation in the backend with the finished story **emailed to the parent to review**;
feedback-and-revise or approve-and-save; and a **password re-entry gate** on the way back from the
child pages to the dashboard.

Most of it lands on top of the existing design without disturbing it. Four parts do disturb it, and
each is argued where it belongs rather than waved through: a child-name field contradicts §2.4's
"no child names … are needed" (resolved at Question 5 and in §1); a review gate turns one
synchronous build into a two-party asynchronous workflow with a state machine of its own (§8); an
emailed review notice is the first time anything about a child's session **leaves our control to a
third party** (§5, point 3, which was previously "nothing leaves"); and the owner's flow contains
no consent step at all, while §2.4 requires verifiable parental consent *before any processing*
(§6). The suggested theme names are third-party franchises and are not designed for; §9 says so
once and designs the theme system properly instead.

Solved when: a person can read this and build S9's persistence without re-deriving the privacy
consequences; the bookshelf query, the deletion path, the consent gate and the review gate each
have a named index, a named state or a named refusal; and the things that cannot be changed later
(the store's region, bucket versioning, the deletion ledger, the pre-consent refusal — 2026-12-06:
was "Firestore location") are decided
before the first write.

This brief is **design only**. No schema, migration, endpoint, theme asset or email template was
written for it.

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
- `src/primer/story/prompts.py` — `build_messages`, and `:35` in particular (who the story is
  *about*). `src/primer/story/presets.py` — `LEARN_TO_READ`, `mode_for`.
- `src/primer/illustration/interface.py` — `Illustration`, and the `Illustrator` docstring on
  `drawing_ref`, `sketch`, crop vs reference.
- `src/primer/speech/interface.py` — `Audio`, `SpeechSynthesizer`, and the ASR types below them.
- `src/primer/data/schemas.py`, `src/primer/data/README.md` — the processed schemas, the bucket
  layout, how a version is frozen, and the rules about `raw/` and `metadata/versions/`.
- `app/js/api.js` (whole file), `app/js/kid.js` (header comment), `app/fixtures/book.json`,
  `app/fixtures/analysis.json`, `app/DESIGN.md`, `app/css/tokens.css` (whole file),
  `app/parent.html` (its section headings and the `pages` range).
- `configs/sources.yaml` — the source keys only (`grep`), to confirm what is registered: ten
  sources, all public corpora, none of them user data.
- `.claude/skills/privacy-guard/SKILL.md` and its `scripts/privacy_lint.py` (the `PII` regex on
  `:22`), `.claude/skills/kids-ux/SKILL.md`, `AGENTS.md`, `scripts/check_docs.py`.
- `src/primer/drawing/bias_report.py` — which variables it declares (`grep` only), to check what
  §10's "gender is not a declared variable" claim is being measured against.
- `tests/app/test_web_surface.py` — its module docstring only, as the model for the theme test §9
  proposes. Also on `feat/KAN-163-web-app-v0`.

**A provenance correction, because the first draft of this brief got it wrong.** None of the `app/`
files exist on `main` or on this branch — `app/` here holds only `.gitkeep`. The whole web app and
the `kids-ux` skill live on the **unmerged branch `feat/KAN-163-web-app-v0`, read at `a85ef0e`**
(`app/DESIGN.md` at `c31671d`). Every `api.js:NN`, `kid.js:NN`, `DESIGN.md` and `tokens.css`
citation in this brief is a line on that branch, not on `main`, and will move if the branch is
rebased before it merges. The seam in §11 is therefore a seam with code that is **proposed**, not
code that has shipped.

**Not read**

- `app/js/kid.js` and `app/js/parent.js` in full — only their imports, header comments and the
  `grep` results quoted here. If either keeps state this brief does not know about, that is a gap.
- `app/js/scenes.js`, `app/js/dev.js`, and every stylesheet but `tokens.css`. `scenes.js` owns the
  per-page backdrop and placement, so it is the file a theme would most plausibly touch; §9
  reasons about it from `DESIGN.md`'s description, not from the code.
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
- **Everything about Firebase Auth's email flows** in §7: that email/password credentials are
  stored and hashed by the service and never by us; that a *numeric* one-time code to an email
  address is **not** a built-in Firebase Auth primitive (the built-ins are an emailed verification
  **link** and an emailed sign-in **link**), so the six-digit code the owner asked for is either
  our own code path or an Identity Platform feature; and that the ID token carries an `auth_time`
  claim a server can use to require recent authentication. All three are recalled, all three carry
  a decision, and all three are *(verify)*.
- **That a transactional email provider is needed at all, and which one.** Nothing in the repo
  sends email. §5 treats a sent email as permanently outside the deletion design on the ordinary
  grounds that a delivered message cannot be recalled; that part is not a guess. Which service,
  and whether it is in scope for a course project, is Question 18.
- That the theme background images and any theme display font would be **original or OFL-licensed
  assets we hold**, because §9 cannot be built any other way without the IP problem it exists to
  avoid. No asset has been made or licensed.

## Vocabulary

- **Parent account** — the only account there is. Keyed by a Firebase Auth UID. Owns everything.
- **Child profile** — an opaque `child_id`, the few settings a story needs, and (new, and the one
  concession in this revision) a parent-chosen **display nickname**. It is a *pseudonym with a
  label on the front*: the nickname is visible to the parent and the child on their own screens and
  **never leaves the parent's subtree** — not into a prompt, a book, an object name, a log, a URL
  or an email. Everywhere outside the profile document, a child is still only a `child_id`.
  Deliberately not called "user"; a child is never a user of this system.
- **Display nickname** — what the parent types into that field. Explicitly *not required to be the
  child's real name*, and the UI must say so where the field is. "Bean" is the expected answer.
- **Theme** — a named, built-in bundle of visual tokens and one background image, chosen by the
  parent per child, applied to that child's library, drawing and narration surfaces. A theme is an
  **enum on the profile plus static app assets**; it is never rows in the database (§9).
- **Review gate** — the rule that no generated book reaches a child until a parent has read it and
  approved it. Its states are in §8 and are a second axis, separate from the build's own status.
- **Revision** — a rebuild of the *same* book after a parent's feedback. Recommended as an
  overwrite with a counter, not a version history (Option J), which is why the word is "revision"
  and not "version".
- **Archive** — an approved book the parent has taken off the child's shelf. **Still stored, still
  child data, still deleted by every deletion walk in §5.** It is not a delete and not a "soft
  delete"; see the banned-words line below.
- **Parent gate** — the check on the way from a child surface back into the parent dashboard
  (§7). An authentication step, not a navigation step.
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
  "soft delete" (it reads as "recoverable", which is exactly what we are not promising, and
  **archive must never be described with it**); "profile" unqualified (child profile and learner
  profile are different things); "verified" unqualified for an account (the one-time code verifies
  an *email address*, not a parent, and not consent — §7); "gender" (not collected, not a
  conditioning variable, and not a bias slice — §1 and §10); "themed story" (a theme is
  presentation only and never reaches the writer; the word for story content is **setting** — §9).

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
7. **`StoryRequest` has no way to express "do it again, but differently".** The review gate's
   feedback loop (owner step 9) needs the parent's note and, ideally, the story being revised.
   `StoryRequest` (`story/interface.py:14–39`) has neither, and `build_messages`
   (`story/prompts.py:20–48`) builds one message set from one request with nowhere to put either.
   **Consequences, all three of which the schema must carry even though the contract change is not
   this brief's to make:** the feedback text goes into a prompt, so it must pass safety check #1
   exactly as `request.prompt` does (`book.py:89`); it is parent free text about a child's story,
   so it is child data in the same way `avoid` is (§1 settings table) and is never logged; and it
   is dropped on approval, so it is not a permanent record of what a parent disliked. Same family
   as finding 5 — the **response** side of the seam is fine, the **request** side is short of
   fields. Question 10 grows a third item.
8. **The build was already far longer than any UI could wait, before the review gate existed.**
   `api.js:26–27` caps a call at 90 s and says illustration alone measures 39–44 s **a page**; the
   parent's default is 6 pages (`api.js:98`) and `parent.html:43` offers 4–10. That is roughly
   **four to four and a half minutes of GPU time for a default book**, against a 90-second client
   limit. *(Correction, 2026-12-07, KAN-42: the 39–44 s is an Apple M4 laptop's, not GPU time. On
   the staging RTX PRO 6000 the first page after readiness took 7.43 s and six pages 15.0 s (scale from zero unmeasured), per
   `docs/runbooks/illustration-deployment.md`. The whole book, with story, safety and narration, is
   unmeasured, so the conclusion that a book cannot be awaited in one call still needs measuring
   rather than following from this figure. The later references to finding 8 rest on the same number.)*
   **Consequence:** asynchrony is not the review gate's fault and must not be charged to it
   in §8's trade-off. What the gate actually adds is a *second* wait of unbounded human length.
   (A smaller disagreement in the same place: `presets.py:27–36` caps the only built age mode at
   **6** pages, while the parent UI offers up to 10. Out of scope here, worth a line in Question
   10's slice.)
9. **A child's gender had no consumer, and the owner has since decided not to collect one.**
   The finding stands on its own and is kept because it is what the decision rests on. Searched, not
   assumed: `story/prompts.py:35` is `request.character_name or request.subject or "a little
   friend"` and `:36` is `f"Write a story about {character}"` — the protagonist is the **drawn
   character**, and the child is never addressed. `presets.py:41` selects a mode from `age` alone.
   `StoryRequest` has no pronoun, gender or reader field. A `git grep` for gendered pronouns across
   `app/js`, `app/index.html` and `app/parent.html` on `feat/KAN-163-web-app-v0` returns **nothing**
   — no UI copy is gendered either. The stated purpose was story pronouns, and that purpose points
   at the drawn character rather than the child; the owner has since decided against collecting
   gender at all, and against gender-conditioned generation. Resolved in §1 and Question 5b.

### 1. Entities and fields

Collection paths are written Firestore-style; the field tables hold regardless of store.

**`parents/{uid}` — parent account.** Not child data.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `uid` | string (doc id) | no | Firebase Auth UID. The only identity in the system; everything hangs off it. |
| `created_at` | timestamp | no | Retention and the "pending consent for 30 days" sweep. |
| `status` | enum `active \| deletion_requested \| deleted` | no | A deletion that spans many documents needs a state to be resumable. |
| `policy_version` | string | no | Which privacy text this parent agreed to, so a change can force re-consent. |
| `email_verified_at` | timestamp \| null | no | When the address was proved *(was: when the one-time code succeeded — 2026-12-06; Question 15 chose the provider's link)*. Null means unverified, which §7 sweeps. A timestamp, not a boolean, because the sweep needs the age and the audit needs the moment. |
| `display_order` | string[] \| null | no | `child_id`s in the order the dashboard shows them. A parent with four children will reorder them; without this the order is `created_at` forever. |

The parent's **email is not copied here**. It lives in Firebase Auth, which is the thing that
deletes it. A second copy is a second thing to delete and a second thing to leak. The same goes for
the password: §7 explains where it lives and why we never see it.

**`parents/{uid}/private/gate` — one document. Parent data, never served.** The parent gate
(§7). Split out of `parents/{uid}` for the same reason the drawing's private sheet is split out of
the drawing: a handler that reads the parent document cannot leak a credential it does not hold.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `pin_hash` | string | no | The parent gate's PIN, hashed with a named library (`argon2-cffi`, Argon2id at its own defaults) — **not a scheme invented here**, and never the PIN itself. Null if the parent chose password re-entry instead (Option I). |
| `pin_set_at` | timestamp | no | Lets the UI offer "change your PIN" and lets a future policy expire it. |
| `failed_attempts` | int | no | Server-side, because a client-side counter is a suggestion. Reset on success. |
| `locked_until` | timestamp \| null | no | Exponential backoff after repeated failures (§7). The one thing that makes a 4-digit secret defensible. |
| `gate_session_ttl_s` | int | no | How long a passed gate stays open (proposed 900). A **field**, not a constant, because it is the control a parent or a future policy will want to shorten; the session itself is a cookie or a server-side session id and is **not** stored here. §7 explains why a PIN cannot ride on the ID token's `auth_time`. |

**`verifications/{uid}` — top level, one live document per account, parent data.** Only exists if
Question 15 says we issue our own numeric code rather than using Firebase's emailed link.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `code_hash` | string | no | The one-time code, hashed with the same named library. A plaintext OTP at rest is a credential at rest. |
| `expires_at` | timestamp | no | 10 minutes (§7). Firestore TTL deletes the document; the check never trusts the document's absence alone. |
| `attempts` | int | no | 5, then the code is dead and a new one must be requested (§7). |
| `sends` | int, `last_sent_at` | no | Resend rate limiting. Email is a cost and a spam vector in both directions. |

No child data touches either document, and neither is reachable from a child surface.

**`parents/{uid}/children/{child_id}` — child profile.** Pseudonym.

| Field | Type | Child data | Why it exists |
|---|---|---|---|
| `child_id` | string (doc id) | identifier | Random UUIDv4. Everything about the child is filed under it. |
| `nickname` | string ≤ 24 chars | **yes** | **New, and the one concession this revision makes to §2.4.** See below. |
| `avatar` | enum from a fixed set | no | Still here, and still the thing a non-reading child recognises. A three-year-old picks their shelf by the otter, not by the letters. |
| `theme` | enum from the five in §9 | no | Which built-in theme dresses this child's three surfaces. **A presentation setting and nothing else** — it never reaches the story writer (§9). An enum, never a colour or a URL. |
| `age` | int (years) | yes | `StoryRequest.age` is required (`story/interface.py:23`) and drives the age mode. Years only — **never a date of birth**, which would be an identifier. |
| `age_mode` | enum `learn_to_read \| grow_vocabulary` | yes | The pipeline preset (scoping §1). Derivable from `age`, stored because a parent may override it. |
| `consent_state` | enum (see §6) | no | Denormalised from the consent records so the request-path gate is one read, not a subcollection query. The records remain authoritative. |
| `created_at` | timestamp | no | The pre-consent sweep. |

**Name, age and gender, field by field.** The owner asked for all three. Scoping §2.4 says "no
child names, faces, or location are needed" and that books are stored under a pseudonymous ID.
Obeying silently would break §2.4; refusing silently would ignore a real product need. So each
field is argued on what consumes it.

**`age` — keep it, unchanged.** It has a real consumer and always did: `StoryRequest.age` is
required and `presets.mode_for(age, …)` (`presets.py:41–49`) selects the age mode and therefore
page count, sentence length and the readability target. Already Question 8, already recommended
yes, and the owner's flow confirms it. **Years only, never a date of birth.**

**`nickname` — keep it, in its least-identifying form.** What it is for is warmth and
orientation: "Maya's bookshelf" on the dashboard, "Maya's books" over the library. That is a real
job — a parent with three children navigating three identical avatars is a usability failure, and
`kids-ux` asks every control to mean something without being read. The least-identifying form that
still does that job has four parts, and all four are load-bearing:

1. **Parent-chosen, and explicitly not required to be the child's real name.** The field's own
   label says so: *"What should we call them? A nickname is fine — it doesn't have to be their
   real name."* This is the whole mitigation; without that sentence the field simply collects
   names.
2. **It never leaves `parents/{uid}/children/{child_id}`.** Not into `StoryRequest.character_name`,
   not into a prompt, not into TTS, not into a book document, not into an object name, not into a
   URL, not into a log, not into an email, not into BigQuery. The child's story is about **Ziggy
   the dragon**, and the nickname is not how Ziggy gets named — the child names the character
   separately (Option B), and the two fields must not be wired together for convenience.
3. **Optional, with a working default.** Blank is allowed and the UI falls back to the avatar's own
   word ("the otter's shelf"). A required field guarantees a real name in every row.
4. **It is child data in the schema and in the privacy text**, so it is swept by every deletion
   walk in §5 and disclosed in §10's exceptions list.

**Consequence for the pseudonymous-ID and deletion design — stated, not hidden.** `child_id` stays
a random UUIDv4 derived from nothing (§2 is unchanged, and a hash of a nickname would be exactly
the forbidden derivation). What changes is the claim: the system is no longer pseudonymous
*end to end*; it is pseudonymous **everywhere except one field in one document**, which the
Vocabulary now says in those words. Deletion is unaffected in mechanism — the field lives in a
document the child walk already deletes — but it is affected in *meaning*: the consent record in
§6 survives erasure and carries `uid` and `child_id`, and a surviving nickname would make that
record identify a child by name forever. It does not, because the nickname is not in it and must
never be copied into it. That is the sharpest reason point 2 above is a rule and not a preference.

**A gap found while checking this.** `privacy_lint.py:22` flags `child_name`, `first_name`,
`last_name`, `full_name` and friends — it does **not** match `nickname` or `display_name`. If this
field is adopted, that regex needs those two words, or the linter will pass a log line that prints
one. Worth a one-line change in the privacy-guard slice; recorded here so it is not discovered by a
leak.

**`gender` — not collected. Decided by the owner, 2026-12-05.** The field was asked for, the
reasoning below was put to the owner, and the owner decided against it. Two things follow, and
both are rules rather than defaults:

- **There is no child-level gender attribute anywhere in the schema.**
- **Gender is not a conditioning variable anywhere in the pipeline.** No prompt, no preset, no
  vocabulary list and no illustration input is tuned by it. The original idea was to tune story
  *content* by gender, and that idea is dropped, not deferred.

The reasoning, recorded because a field nobody argued about gets re-added by the next person who
reads the owner's first message. The purpose given was story pronouns. Two steps follow from
taking that purpose seriously:

*Step one: a gender label is broader than the thing consumed.* If pronoun selection in generated
text is the only consumer, then §2.4's minimisation rule says collect the thing actually used. A
closed set `she/her | he/him | they/them` is directly usable by the writer, is not an inference
away from what the text needs, and is a materially less sensitive thing to hold about a child than
a gender record — which buys the product nothing a pronoun does not.

*(A correction to an earlier draft of this paragraph, left visible because the claim is the kind
that gets quoted: it said a gender record is "special-category data in GDPR terms". **That is
wrong.** Article 9's list is racial or ethnic origin, political opinions, religious or
philosophical beliefs, trade union membership, genetic data, biometric data used to identify
someone, health, and sex life or sexual orientation — gender is not on it. The argument never
needed it. Minimisation alone carries the point: a sensitive attribute of a minor that nothing in
the system consumes should not be collected, and §2.4 says exactly that.)

*Step two — and this is the one that matters: whose pronoun is it?* The evidence in finding 9 says
the protagonist is the **character the child drew**, not the child. `prompts.py:36` writes "Write a
story about {character}", where `{character}` is `character_name or subject or "a little friend"`.
The reader is never addressed; no age-mode copy is gendered; `mode_for` reads only `age`; and a
grep for gendered pronouns across the app's markup and scripts returns nothing. **Nothing
downstream needs a child attribute.**

**And, checked rather than assumed: nothing downstream needs a pronoun field at all.** Searched
for a consumer and found none — `StoryRequest` has no pronoun, `build_messages` has nowhere to put
one, and the writer is free to use the character's name throughout, which is what a picture book
for a three-year-old does anyway. So the cleanest answer is the one with no field in it:
**`character_pronoun` does not exist in v0.** The writer uses the character's name and `they/them`
where a pronoun is unavoidable; both are Dolch sight words already in `story/data.py:47`, so the
fallback costs the emerging reader nothing. If a parent minds — "Ziggy is a she" — that is a note
in the review gate's existing feedback free text (§8), which reaches the prompt for that book and
is dropped on approval. No new field, nothing stored, nothing to delete.

**One line for the owner: no gender, and no pronoun field either — and if one is ever needed, it
belongs to the drawn character on the story request, per book, never to the child.** Question 5b.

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
| `evidence_ref` | string (object name) | **see §10** | The signed form, in a parent-only bucket. Not the form itself. A consent form normally names the child, so this is the one place a child's name can legitimately exist — Question 2. |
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
| `created_at` | timestamp | no | When the child asked for it. No longer the shelf's sort key — see `approved_at`. |
| `status` | enum `building \| ready \| refused \| failed` | no | **The pipeline's axis only.** The reader polls this; a refusal is a `Book`, not an error (`book.py` refusal path, `api.js:62`). |
| `review_state` | enum `draft \| awaiting_review \| changes_requested \| approved \| archived` | no | **The human axis.** Two axes, not one — §8 explains why merging them produces states like "failed and approved". |
| `approved_at` | timestamp \| null | no | **The library's sort key** (access pattern 1). A book appears on the shelf at the moment the parent approves it, not at the moment the child drew it, and ordering by `created_at` would put a long revision round in the wrong place. |
| `archived_at` | timestamp \| null | no | Set when the parent archives. Only an `approved` book can be archived (§8). |
| `revision` | int | no | 0 for the first build, incremented by each feedback round. Caps the loop (§8) and names the superseded objects the overwrite must delete. |
| `feedback` | string \| null | **yes** | The parent's current change request, free text about a child's story (finding 7). Dropped to null on approval. Never logged, never exported. |
| `rating` | int 1–5 \| null, `rated_at` | no | The parent's star rating (§8). Parent-authored opinion, not an observation of the child. |
| `model_versions` | map | no | Which story, drawing, illustration and safety model builds produced this book. **Only here because rating is partly for evaluation** — a rating with no record of what was rated cannot be used to compare models (§8). MLflow run ids and registry versions; no child data. |
| `title` | string | yes (may hold the name) | `Story.title`. |
| `cover_object` | string | ref | One image for the shelf, so the shelf is one read and one signed URL per book rather than a page fetch each. |
| `thumb_object` | string | ref | The library tile (§2). **Derived from `cover_object`, never from the child's raw drawing**, and named like every other object: `thumbs/<uuid>`. |
| `subject` | map `{label, confidence, candidates, body_type}` | yes | The projection of `Book.subject`. **Not** the `Character`. |
| `description` | string | yes | `Book.description` — what the recogniser said the drawing shows. |
| `drawing_id` | string \| null | ref | Null once the drawing is deleted (Option C). |
| `reading_level`, `consistency` | float | no | `Book` carries them and the parent dashboard shows them. |
| `safety` | map `{flagged, reasons}` | no | Served as-is. For a refused book the **verdict only** is kept; see §10. |
| `page_count` | int | no | The shelf shows it without reading the pages subcollection. |
| `request_snapshot` | map | yes (`character_name`) | `age_mode`, `target_words`, `pages`, `avoid`, and the name handling flag. **No `theme`** (§9) and **no pronoun or gender** (§1). Why: the parent dashboard must show what was asked for, and a rebuild must be reproducible — so this map is also the clearest statement of what does and does not reach the writer. |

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
keyed to a child. **Added to that list by this revision:** `gender` (no consumer, and withdrawn by
the owner — §1); any pronoun field at all, per-child or per-book, in v0; `theme` on the book
document (§9 renders an old book with the child's current theme); a `review_tokens` collection (the review
email carries no token and no `book_id` — §8); email open and click tracking (it would log that a
particular parent read a particular notice, which is behaviour we have no use for); a revision
history subcollection (Option J overwrites); and any copy of the nickname outside the profile
document, which is the whole mitigation.

### 2. Where the bytes live

| Thing | Where | Why |
|---|---|---|
| Structured rows above | Postgres *(was Firestore — 2026-12-06)* | Small, read by key, needs polling for build progress. |
| Drawings, crops, masks, references, page illustrations, **library thumbnails**, narration (if kept), consent evidence | **A new bucket, `gs://yip-user-content`** | Blobs. Never in the database. |
| **Theme backgrounds, theme fonts, avatar art** | **Served with the app, not in a bucket** | They are the same five files for every child. Static assets behind the app's own origin keep `kids-ux`'s "no network origin but our own" true, cost nothing to serve, and — the point for this brief — mean **a theme adds no row and no object to anyone's data**, so it adds nothing to delete (§9). |
| Embeddings, keypoints | A private table *(was: a Firestore private document — 2026-12-06)* | A few KB of floats; putting them in GCS would mean a second object to delete for no gain. **The 1 MiB document limit this row used to rest on is Firestore's and does not apply, so this placement now needs its own reason.** |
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

**Thumbnails.** The library tile is `thumbnail + title` (owner step 6), so a shelf of twelve books
must not fetch twelve full-size covers to a tablet. The thumbnail is **generated server-side from
`cover_object` when the book is approved** — a downscale of a picture a parent has just read and
passed — and stored as its own object. It is deliberately **not** made from the child's raw
drawing: the raw drawing is the most sensitive artefact in the system, it may be deleted while the
book survives (Option C), and a derived thumbnail of it would quietly outlive its source. Being a
separate object rather than a resize-on-read also means `store_drawings = off` costs the library
nothing. It is named like everything else below, carries no EXIF (strip it on write), and is
deleted by the same walk that deletes the cover.

**Object naming.** Every object is `<kind>/<random-uuid>` and nothing else:
`drawings/8f3c…`, `pages/1a7b…`, `thumbs/4d02…`. Not the `child_id`, not the label, not the
nickname, not the uploaded filename, not a date. A prefixed layout (`drawings/{child_id}/…`) would make deletion a single prefix sweep, and
it is tempting; it is rejected because the object name travels into signed URLs, access logs and
the browser's network panel, and it would make every object belonging to one child enumerable from
one leaked URL. **The cost of rejecting it:** deletion becomes index-driven (walk the documents,
delete each named object), so a crashed delete can leave an orphan, so §5 adds a sweeper.

**How they reference each other.** The reference points one way: a row *(was: a Firestore
document — 2026-12-06)* holds an object *name* (not a URL, not a signed URL — those expire and
would be stale on read). The object
holds no back-reference and **no custom metadata** identifying the child; GCS object metadata is
visible wherever the object listing is. To serve an image the API mints a short-lived V4 signed URL
per request (Option G) and returns it as `Illustration.image_ref` — which is exactly what
`image_ref`'s docstring already allows: *"a URI or cache key, never image bytes"*.

**Encryption and transport** (§2.4 requires both). Cloud SQL *(was: Firestore — 2026-12-06)* and
GCS encrypt at rest by default with Google-managed keys; CMEK on `yip-user-content` and
`yip-contributions` is available and is the S1 owner's call *(verify CMEK on the Cloud SQL
instance as well: the question this used to ask was about Firestore editions, which no longer
exist here, and the Cloud SQL answer has not been read)*. In transit: HTTPS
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

> **Superseded on 2026-12-06 by `app-store-postgres-and-identity-platform`: the store is
> Postgres.** The section is kept because its *costs* list is what decided the question, and
> the ADR answers that list rather than pretending it was never made. Read on for the
> argument, not for the verdict.

The whole access pattern set is "one parent's subtree, by key path". The library is a single
subcollection, filtered on one field and ordered by another — one declared composite index, and
since the review gate it is no longer index-free (§4). There is no join, no cross-child query, no
aggregation in the request path. Firestore's weaknesses — no joins, no `GROUP BY`, weak ad-hoc querying — fall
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

**Rejected: Cloud SQL (Postgres)** *(and then chosen — 2026-12-06; see the note above)*. It wins on exactly the costs above — real foreign keys,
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
| 1 | **The child's story library**: approved, unarchived books, newest first | `children/{cid}/books` `where(review_state == "approved")` `orderBy(approved_at, desc)` `limit(20)` | **Composite `(review_state asc, approved_at desc)`, and this revision adds it.** See the note below. |
| 2 | The library including a pending placeholder | pattern 1, plus `where(review_state in ["draft","awaiting_review","changes_requested"])` as a second query | Composite `(review_state asc, created_at desc)`. Two small queries merged client-side, not an `OR`: the placeholder sorts by `created_at` and the shelf by `approved_at`, so they are different orderings and cannot be one query. Needed only if Option K(2) is chosen. |
| 3 | Open a book | `get(books/{bid})` + `books/{bid}/pages` `orderBy(index)` | Key lookup; automatic. |
| 4 | "Is it ready yet" | `get(books/{bid})`, polled; or a listener inside `yip-api` fronted by SSE | None. |
| 5 | Parent dashboard: my children | `parents/{uid}/children` | Automatic. |
| 6 | Settings, on every build | `get(children/{cid}/settings)` | Key lookup. |
| 7 | **Consent gate, on every request** | `get(children/{cid})` → `consent_state` | Key lookup. One read, which is why it is denormalised. |
| 8 | Word jar | `children/{cid}/words` `where(mastered_at == null)` `orderBy(times_seen, desc)` | Composite `(mastered_at asc, times_seen desc)`. |
| 9 | Pick the next target words | same as 8, `limit(n)` | Same. |
| 10 | **Delete a child** | collect every object name — `drawings[].image_object`, each `drawings/*/private/sheet` crop, mask and reference, `books[].cover_object` **and `thumb_object`**, `books/*/pages[].illustration_object` and `narration_object` — then recursive delete of `children/{cid}`. **Archived books are in that walk like any other** (§5). `consents/` is top-level and is **not** touched. | None. Sequential walk. |
| 11 | Delete the account | repeat 10 per child, then `parents/{uid}` **and `parents/{uid}/private/gate`**, then `verifications/{uid}`, then the Firebase Auth user (which is what deletes the email and the password) | None. |
| 12 | Pre-consent sweep (nightly) | collection group `children` `where(consent_state == "pending_consent")` `where(created_at < now-30d)` | Collection-group composite `(consent_state asc, created_at asc)`. The one query that crosses parents, and it reads no content. |
| 13 | Orphan sweep (weekly) | list bucket; for each object, is it referenced | None in Firestore; a bucket listing. |
| 14 | Training export | **not a Firestore query** — see §5 | — |
| 15 | Learning KPIs | scheduled job writes aggregate rows to BigQuery | None. No per-child row ever reaches BigQuery. |
| 16 | **Parent dashboard: what needs me** | `children/{cid}/books` `where(review_state in ["awaiting_review","changes_requested"])` `orderBy(created_at, desc)`, once per child | Composite `(review_state asc, created_at desc)` — the same one pattern 2 needs. This is what the review email links to; the email names no book (§8). |
| 17 | Parent dashboard: archived books | pattern 1 with `review_state == "archived"`, `orderBy(archived_at, desc)` | Composite `(review_state asc, archived_at desc)`. Archived books are reachable from the dashboard only, never from the library. |
| 18 | **The parent gate** | `get(parents/{uid}/private/gate)`, then a hash comparison and a counter write | Key lookup. One read on the way out of the child surfaces (§7). |
| 19 | Verify the one-time code | `get(verifications/{uid})`, compare, increment `attempts` | Key lookup. Firestore TTL on `expires_at` does the cleanup; the check never relies on it. |
| 20 | Abandoned-review sweep (nightly) | collection group `books` `where(review_state == "awaiting_review")` `where(created_at < now-N days)` | Collection-group composite `(review_state asc, created_at asc)`. §8 decides what it does; it reads no page text. |

**The index claim changed, and the change is worth naming.** The first draft's best line was that
the bookshelf "needs no index that does not already exist". The review gate costs that: a library
that shows only approved, unarchived books and sorts by approval time is a filter plus a different
sort, which is a composite index in Firestore. The alternative — fetch the newest 20 by
`created_at` and filter in the client — is **wrong here and not just unfashionable**, because
unapproved books now sit at the front of that list, so the newest 20 could contain no approved book
at all and the shelf would render empty while books exist. **So: declare the composite index.** It
is one index, it is in the same subcollection, and it costs a line of Terraform.

Patterns 1 and 16 are the brief's reason for existing. Pattern 12 is the only cross-parent query
that reads profiles, and pattern 20 joins it as the only other collection-group query; both were
added because an item that waits forever — an unconsented profile, an unread story — is itself a
privacy problem.

### 5. Deletion and retention

**Scopes.** A page is never deleted alone. The three real operations are: delete one book, delete
one child, delete the account.

**Archive is not one of them.** The owner's dashboard offers *view, delete, archive and rate*, and
two of those four are easy to confuse. Stated plainly, because the privacy text will have to say
it in these words:

| | What it does | What it does to the data | Reversible |
|---|---|---|---|
| **Archive** | Takes an approved book off the child's library. The parent still sees it under "archived". | **Nothing.** Every document, every page, every object stays exactly where it was. `review_state` becomes `archived` and `archived_at` is set. | Yes — unarchive puts it back. |
| **Delete** | Removes the book | The ordered walk below: ledger first, then objects, then documents. Nothing survives. | **No.** |

So: **the deletion design covers archived books in full and gives them no special treatment** —
patterns 10 and 11 walk `books` without filtering on `review_state`, and an archived book is
deleted by a child delete or an account delete like any other. Archive is a *shelf* operation, not
a *storage* operation, and the UI must not let the word "archive" imply otherwise. The word "soft
delete" is banned in the Vocabulary precisely so that nobody reaches for it here: an archived book
is not pending deletion, it is simply not on the shelf.

**Revisions.** Option J recommends overwrite rather than version history, and that choice is partly
a deletion choice. A revision rebuilds the story and the illustrations in place and increments
`revision`. **The order matters, and it is the opposite of the obvious one:**

1. Write the **new** objects under new names.
2. Swap the references in one document write (pages, cover, thumbnail, `revision`).
3. **Then** delete the superseded objects by the names the old document held.

Deleting first and writing second looks tidier and is wrong: a crash between the two leaves a book
whose pages point at objects that no longer exist, and **no sweeper repairs that** — pattern 13
collects unreferenced objects, not dangling references. In this order a crash leaves only orphans,
which is exactly what pattern 13 is for. It is the same rule §5 already applies to deletion: a
half-finished operation must still be *correct*, only incomplete.

Keeping the superseded objects instead would accumulate, under a child's id, every draft a parent rejected:
the largest pile of unreviewed machine-generated pictures of that child's character in the system,
and the one nobody ever looks at again. A version history would have to carry that pile by
definition, which is the strongest argument against it. The cap in §8 bounds the loop; step 3
bounds the storage; the orphan sweeper is the backstop for a revision that crashes partway.

**Order of operations — this order is the design.**

1. **Write the ledger entries first.** If the delete crashes after this, the item is already
   excluded from every future dataset version. Exclusion is the promise that is hardest to repair
   later, so it is made first.
2. Mark `status = deletion_requested` so a resumed run knows what it was doing.
3. Delete the GCS objects, by name, from the documents.
4. Delete the rows — one cascading `DELETE` inside a transaction *(was: the Firestore documents,
   deepest first — 2026-12-06)*. The ledger write and the object deletes stay outside it.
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
books, pages or profiles** — it carries only opaque ids. *(2026-12-06: the reasoning below is
Firestore's. On Postgres this is a per-table `GRANT` to a role with no privilege on the book
tables, so a separate database is no longer needed — but see Question 12, where the open half is
whether the ledger should live outside the app's database anyway, since a restore that resurrects
the rows also resurrects a ledger stored beside them.)* With Firestore's coarse IAM, that likely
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
3. **The review email. This item was "nothing leaves to a third party today", and the owner's flow
   makes that false.** Every model in §5.3 is self-hosted, so generation still leaks nothing. But a
   message sent to a parent's inbox has left: it is in a mail provider's logs and in the parent's
   mailbox, it cannot be recalled, and **no deletion we perform reaches it**. The design rule that
   follows is the whole of §8's email section in one line: **the notice carries nothing about the
   child or the book.** No nickname, no character name, no title, no thumbnail, no story text, no
   `book_id` in a query string, no tracking pixel, no click tracking. It says a story is ready and
   links to the dashboard, which requires sign-in. Then the only thing that has permanently left
   our control is the fact that this email address uses this product — which the signup already
   disclosed. Which provider sends it is Question 18; *(verify)* that whichever one is chosen can
   have open- and click-tracking turned off, since several enable them by default.
4. If a hosted LLM is ever used for story generation, the prompt (which contains `character_name`
   and the drawing description) leaves our control and this list grows another item. *(Inference
   from §5.3, not a measurement.)*

**Windows during which deleted data persists.** Each must be configured, and each is *(verify)*:

| Place | Default behaviour | What to do |
|---|---|---|
| Cloud SQL backups and PITR *(was: Firestore PITR, ≈7 days — 2026-12-06)* | retains a recoverable window; **the number is Cloud SQL's and has not been read yet** | Decide whether to enable it at all; if yes, the deletion promise must say "within N days", and that N must come from Cloud SQL's retention settings rather than the Firestore figure this row used to carry. |
| Cloud SQL exports to GCS *(was: Firestore backups — 2026-12-06)* | an export is an object in a bucket and is retained until something deletes it; the first row covers the managed backups and PITR, this one covers anything exported by hand or on a schedule | Keep exports out of `yip-user-content`, give the export bucket a lifecycle rule, and treat an export as a copy of the child data for every promise in §5. **Not configured yet.** |
| GCS soft delete | non-zero by default on new buckets | Set to the minimum on `yip-user-content`. |
| GCS object versioning | on for the data bucket | **Off** for `yip-user-content`. |
| Cloud Logging | ~30 days | This is *why* "no child data in logs or URLs" is a hard rule: a log entry cannot be deleted per-child. |
| BigQuery time travel | ~7 days | Avoided entirely by exporting aggregates only (pattern 15). |

**Retention defaults to propose.** Drawings and books: kept until deleted — the product promise is
a shelf. Read-aloud audio: never stored unless opted in; if opted in, ≤30 days. Narration: not
stored at all in v0 (Option E). Pending-consent profiles: deleted after 30 days (pattern 12).
Refused or failed builds: purged after 24 hours, text not kept (§10). Consent records: see
Question 3. **Unverified accounts: deleted after 7 days (§7).** Books left `awaiting_review`:
Question 19, swept by pattern 20.

**One existing retention rule had to change, and it is a foundation change rather than an
addition.** With `store_drawings` off, the first draft deleted the drawing object "when the build
finishes" (§6's scope table). That no longer works: a revision re-writes and re-illustrates the
same book, and both need the drawing and its private sheet — the sketch is ControlNet's input
(`book.py:130`) and the embeddings are what make page four look like page one. Deleting them at
the end of the first build would make "change this story" impossible for exactly the parents who
asked for the least storage. **New rule: with `store_drawings` off, the drawing and its private
sheet are kept until the book is approved, or until the review is abandoned, and are deleted in
the same operation that resolves it.** The opt-out still means what it said — the drawing does not
*persist* — but its lifetime is now the review's, not the build's, and the parent-facing wording
must say "until you approve the story" rather than "right away". With `store_drawings` on, nothing
changes.

### 6. Consent, as a state machine

**The owner's flow has no consent step, and one has been added.** Steps 1–3 go: create an account
with email and password, verify the email with a one-time code, land on the dashboard, add child
profiles. Step 7 then lets the child tap "add new" and draw. Between those, §2.4 requires
**verifiable parental consent before any drawing or audio is processed** — and the one-time code
does not supply it. The code proves that whoever signed up controls that mailbox. It does not show
they are the child's parent, it does not show they are an adult, and it is not consent to anything.
(COPPA's "email plus" family of methods is sometimes read as allowing an email step for internal
use only; whether anything here qualifies is a question for whoever answers Question 2, and is
*(verify)*. This design does not rely on it.)

So the amendment, stated so the owner can see exactly what was changed: **a new child profile is
created `pending_consent`, and the drawing page is locked until consent is recorded.** The parent
can add the profile, name it, set the age, pick the theme and read the privacy text; the "add new"
tile on the child's library is visibly not-yet-available until the parent has completed consent.
Nothing else in the owner's flow moves.

```
(no account)
    │ email + password  (Firebase Auth; §7)
    ▼
unverified ──────── 7 days, no code accepted ────────► deleted (swept, §7)
    │ one-time code accepted
    ▼
verified email        (an address was proven. NOT consent, and never treated as consent.)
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

**`pending_consent` — what exists.** `parents/{uid}` and `children/{child_id}` with `nickname`,
`avatar`, `theme`, `age`, `age_mode`, `created_at`. Settings may exist. **Nothing else may.** No
drawing document, no object in any bucket, no book, no word jar entry. The theme is in that list
because it is a parent's preference about an interface, not an observation of a child; the
nickname is in it because the profile is the only place it ever lives (§1), and a parent who never
completes consent has their 30-day sweep take it with everything else.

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
| `store_drawings` | off | The drawing is processed in memory and the object deleted **when the review is resolved** — approved or abandoned — rather than when the build finishes, because a revision needs it (§5). A book still exists afterwards; it just cannot be rebuilt. This is the state that resolves finding 4. |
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

### 7. Accounts, the one-time code, and the parent gate

**Where the password lives: not here.** Email and password authentication is **Firebase Auth's**
job (Question 13, which the owner's flow now makes urgent rather than theoretical). `yip-api`
never sees a password, never stores one, and does not choose a hashing scheme — the service holds
the credential and the service deletes it when the account is deleted (pattern 11). This is the
same reasoning as §1's "the email is not copied here": one copy, in the system built to hold it.
**No password hash appears anywhere in this brief's schema.** The only secret we store is the
parent gate's PIN, and §1 names the library (`argon2-cffi`, Argon2id at its own defaults) rather
than inventing anything.

**The one-time code.** The owner asked for a numeric code to the signup address. Firebase Auth's
built-in email flows are a verification **link** and a passwordless sign-in **link**, not a
six-digit code *(verify, and Question 15: Identity Platform may offer one)*. If the code is ours,
`verifications/{uid}` in §1 is its home and this is its shape:

| | Value | Why |
|---|---|---|
| Shape | 6 digits, generated from a cryptographic RNG | Short enough to retype from a phone; `kids-ux` does not apply, this screen is a parent's. Never sequential, never derived from the uid or the time. |
| Lifetime | **10 minutes** | Long enough to switch to a mail app and back on a slow phone, short enough that a code sitting in an inbox is not a standing key. |
| Attempts | **5**, then the code is dead | 6 digits is 10⁶; 5 guesses is a 1-in-200,000 chance per code, and a dead code forces a new email rather than a longer guess. |
| Resend | 60-second cooldown, **5 sends per address per hour** | Email costs money and lands in someone's inbox; without this, the endpoint is a mailbomb aimed at any address an attacker types. |
| Per-IP | a coarse limit on signup attempts | Stops enumeration of which addresses already have accounts. The IP is used for the limit and **not stored** (§1, and the same reasoning as Question 3b). |
| At rest | **hashed**, never plaintext | A plaintext OTP at rest is a credential at rest. |
| On success | `parents/{uid}.email_verified_at` is set, the document is deleted | One place says verified, and it is not the absence of a record. |

**An unverified account.** It can do nothing: no child profile, no settings, no drawing, no
dashboard beyond the "check your email" screen. The API refuses every other endpoint for a UID
whose `email_verified_at` is null, in the same place and the same way §6's consent gate refuses —
**before the request body is read**. Nothing about a child can exist yet, because no child profile
can exist yet, so this sweep is simpler than §6's: **delete the account after 7 days unverified**,
Firebase Auth user included. A mistyped address must not leave a permanent record that someone
tried to sign up with it.

**The password re-entry gate (owner step 11), and whether a password is the right instrument.**
The requirement is right and the instrument is wrong. Three reasons, in increasing order of how
badly they break it:

1. **A tablet autofills it.** The device is a shared family tablet; the browser's password manager
   has the parent's password saved because the parent signed in on this device. A saved password
   plus a tap on "Sign in" is not a gate — it is a button a six-year-old can press. This defeats
   the control completely, and it is the normal case rather than the edge case.
2. **A child watches.** Typing a full password in front of a child, several times a day, on a
   screen they are holding, teaches them the password. The usual term for the alternative is a
   "parental gate", and the usual instrument is a short PIN or a small adult-level task, precisely
   because it is designed to be performed in front of the child.
3. **It is only a screen today.** The gate in step 11 guards *navigation*, and `parent.html` is a
   URL. Anyone who types it reaches the dashboard, and the ID token is already in the browser.

**Recommendation: a 4-digit parent PIN, set during onboarding, checked server-side, with
exponential backoff after failed attempts — and full password re-authentication as the fallback
and the recovery path.** Four digits is weak against an attacker with unlimited guesses and strong
enough against the actual threat model, which is a curious seven-year-old with a few minutes; the
backoff is what converts the first clause into the second, and it is why `failed_attempts` and
`locked_until` are server-side fields in §1 rather than client state. A parent who forgets the PIN
re-authenticates with their password and sets a new one.

**And the gate is enforced on the server, not by hiding a screen.** Approve, request changes,
delete, archive, rate, edit settings, change theme, grant and withdraw consent, and the account
operations all require a **currently open gate**. Otherwise step 11 protects a route while leaving
every endpoint behind it open, which is the failure mode worth naming: **the gate is an
authentication step, not a navigation step.**

**How "recently authenticated" is actually established — and a trap to avoid.** The obvious
mechanism is the Firebase ID token's `auth_time` claim, and it does not work for a PIN:
`auth_time` records a *Firebase sign-in*, and a PIN checked by `yip-api` does not move it. Written
that way, every parent action would still demand a full password re-authentication — the thing the
PIN exists to avoid. So the gate issues its own short-lived credential:

> `POST /v1/gate:check` verifies the PIN against `private/gate`, resets `failed_attempts`, and
> returns a **gate session**: an HttpOnly, Secure, SameSite cookie (or an opaque server-side
> session id) with a **15-minute TTL**, scoped to this `uid` and to parent endpoints only.
> Every parent endpoint requires a valid Firebase ID token **and** an unexpired gate session.
> Leaving for a child surface drops it; so does the TTL.

Two notes on it. The TTL is the real control — it is what makes "re-enter on the way back" true
rather than aspirational, and it should be short enough that a tablet left on the dashboard closes
itself. And `auth_time` is still the right instrument for the **account** operations (change
password, delete account): those genuinely want a recent *password* sign-in, not a PIN, and the
PIN must never be sufficient for them. *(Verify that Firebase ID tokens carry `auth_time` and that
it is readable server-side before relying on it for that narrower set.)* It is also the only child-facing screen in the
product that asks for typing, and `kids-ux`'s rules do not apply to it — it is a parent's control
sitting on a child's surface, and it should look like one.

### 8. The review gate: states, the child's wait, revisions, rating

Owner steps 8–10 are a genuine safety improvement and the brief should say so first: **nothing a
model generated reaches a child until a parent has read it.** `build_book` already checks safety
twice (`book.py:71–72`), and both checks are classifiers; a parent reading the actual story is a
strictly stronger guarantee than either, and it is the only one that catches a story that is safe
but wrong for *this* child.

It also breaks a promise the product makes implicitly, and that cost is a child's, not a parent's:
**a four-year-old who has just drawn a dragon cannot see their story.** That is the trade-off, and
it is put to the owner as options below rather than resolved quietly.

**Two axes, not one.** `status` is the pipeline's (`building | ready | refused | failed`);
`review_state` is the human's (`draft | awaiting_review | changes_requested | approved |
archived`). Merging them produces nonsense states like "failed and approved" and forces every
query to know about both. Kept apart, the rule between them is one sentence: **only a book that
reached `status = ready` ever enters review.**

| `review_state` | What it means | How it is entered | What the child's library shows |
|---|---|---|---|
| `draft` | The child asked; the pipeline is running | "add new" → drawing → build starts | The "making" screen, then a pending tile (Option K) |
| `awaiting_review` | Built, emailed, waiting for a parent | `status` became `ready` | A pending tile — **not the book** |
| `changes_requested` | The parent sent feedback; a revision is building | parent submits feedback | The same pending tile; the child cannot tell the difference, and should not have to |
| `approved` | The parent approved it | parent approves | **The book, on the shelf** |
| `archived` | Approved, then taken off the shelf | parent archives an `approved` book | Nothing |

`archived` is only reachable from `approved`, which is why it is a value here rather than a
separate flag: a book nobody approved cannot be archived, it can only be deleted. `refused` and
`failed` are `status` values and **never enter review at all** — there is nothing for a parent to
approve, and emailing a parent to review a safety refusal would be the worst possible notification
this product could send.

**A refusal or a failure must not leave the child waiting forever.** `kids-ux` already requires the
refusal screen to be "calm, blameless, never implying the child did something wrong", and the same
applies to a pending tile that will never resolve. On `refused` or `failed`, the pending tile
resolves immediately on the child's side to the existing calm screen with one big "draw another
one" button; the parent is told separately on the dashboard, with the verdict only and never the
refused text (§10).

**The email.** One message: *a story is ready for you to read*, and a link to the dashboard. No
nickname, no character name, no title, no thumbnail, no page text, no `book_id` in the URL, no
tracking. §5 point 3 explains why — a sent email is permanently outside every deletion we can
perform, so the only safe email is one that says nothing. The dashboard's "what needs me" list
(pattern 16) is what the link lands on, and it requires sign-in, so the content stays behind
authentication where it belongs.

**The honest trade-off, and the options.** First, a correction to the obvious framing: the review
gate did **not** make this asynchronous. Finding 8 measured it — 39–44 s a page, six pages by
default, against a 90-second client limit — so the build was already four-plus minutes and already
could not be awaited. What the gate adds is a **second wait of unbounded human length**: the
parent might be at work. For a three-year-old, "later" and "never" are the same word.

| | What the child gets | Cost |
|---|---|---|
| **(1) Gate everything** — recommended for v0 | Nothing until a parent approves. The library shows a pending tile: their drawing, dimmed, with "a grown-up is reading your story". | A child may draw and never see a book that day. The strongest safety story, and the simplest state machine. |
| **(2) Gate everything, notify the parent in-app too** | Same, plus the parent gets the review prompt the moment they next open the dashboard, not only by email | A little more work; materially shorter waits for parents who do not read email promptly. **Recommended as the first follow-up to (1).** |
| **(3) Show the child the story, gate only the saving** | Immediate payoff; the book is only kept if approved | Breaks the promise the gate exists for — unreviewed generated text reaches a child. Only defensible if the safety classifiers are trusted alone, which is the position the gate was introduced to move away from. Not recommended. |
| **(4) Auto-approve after a timeout** | Bounded wait | Same objection as (3) with a delay, and it converts parental review into parental inattention. Not recommended. |

**Recommendation: (1) now, (2) immediately after.** And make the wait visible rather than
mysterious: the pending tile shows the child's own drawing, so what they made is on the shelf even
when the story is not, and the surface the gate hurts most is the one that still has something to
show.

**Revisions: overwrite, not versions** (Option J). One live book, a `revision` counter, a cap of
three feedback rounds before the parent is offered "start again" instead. The write order is in §5
and is load-bearing: **new objects, then the reference swap, then delete the old ones.** Why not
versions: a
version history of rejected drafts is a pile of unreviewed generated text and pictures filed under
a child, which nobody will ever read and which deletion would have to carry (§5). What the parent
needs is the current story and the ability to change it, not an archive of what they rejected. The
counter is kept because it bounds the loop, it is what names the superseded objects to delete, and
"revision 3" is a useful thing for the dashboard to show.

**A cheaper revision loop, worth the owner's attention.** A feedback round today means re-writing
*and* re-illustrating — roughly four GPU-minutes per round, by finding 8's numbers. Reviewing the
**text first** and illustrating only on text-approval would cut that to seconds per round and
delay the expensive stage until the words are settled. It costs the parent a two-step review, and
it is a pipeline change rather than a schema change, so it is recorded as Question 20 rather than
designed here.

**Rating: what it is for, and whether it is child data.** It is for **both** purposes the owner
might have meant, and that has a schema consequence. As parent memory it is trivially fine: an
opinion about a book, stored on the book, deleted with it. As model evaluation it is the only
in-production quality signal this project will ever have — and `story_quality_mean`, in the
**scoping doc's** §7, is otherwise measured on a golden set only. But **a rating is worthless for evaluation
without knowing what produced the book**, which is why §1 adds `model_versions` to the book
document. Proposed: **1–5 stars, optional, parent-only, no free-text comment** (a comment field
would collect parent prose about a child's story, which is finding 7's data all over again, kept
permanently instead of dropped on approval).

**Is it child data? No, with one caveat worth stating.** The rating is a parent's opinion of a
generated artefact, not an observation of a child, so it is parent data — and it may therefore
leave as an **aggregate** under access pattern 15, like every other KPI, carrying `model_versions`
and the stars and nothing else. The caveat: a rating is *about* a book that is child data, so a
per-book export with a `child_id` attached would be child data by association. Pattern 15's
aggregates-only rule already forbids that; this is the sentence that says it was checked.

### 9. Themes

**The names the owner suggested cannot ship, and the reason is not a licensing detail.** "Peppa
Pig", "Star Wars" and "Disney princess" are third-party trademarks and copyrighted properties.
Scoping §2.4 already excludes copyrighted children's media from training data on exactly these
grounds; a children's product *skinned* as someone else's franchise is a stronger version of the
same problem, because it is distributed to users and trades on the mark. So the constraint was
applied rather than debated: **five original themes, designed here, owing nothing to anyone's
franchise.** They aim at the same territories a child of three to eight actually responds to,
which is what the owner's list was really pointing at.

**What a theme is, as data.** An **enum value on the child profile** — `theme: "deep_blue"` — and
nothing more. The definitions are static app assets (`app/themes/<name>.json` plus one background
image and, at most, one display font), served from our own origin like every other asset. The
consequences are the reason for the choice: a theme adds **no row** to anyone's data, **no object**
to any bucket, **nothing to delete**, and **nothing to leak**; changing a theme's palette later
changes it for everyone without a migration; and a parent's choice is a preference about an
interface, not an observation of a child, so it is not child data (§6 lets it exist before
consent). A theme is never a colour, a URL, or an uploaded image typed in by a parent — that would
be a free-text field pointing at an arbitrary origin on a child's screen, which `kids-ux` forbids
outright.

**The boundary: a theme is purely aesthetic, and that is a rule to enforce rather than a
description.** Decided by the owner, 2026-12-05. A theme drives fonts, colours and one background
image. It does **not** reach the story writer, and it does not influence story content,
characters, vocabulary, plot or illustration. Concretely:

- **`theme` must not appear in `StoryRequest`, and must not appear anywhere on the path into the
  writer.** Not as a field, not folded into `prompt`, not as a `setting` hint, not as an extra
  target word. `build_messages` (`prompts.py:20–48`) reads `character_name`, `subject`, `prompt`,
  `setting`, `description`, `target_words` and `reading_level`, and the theme is not one of them
  and must not become one. The book's `request_snapshot` (§1) carries no `theme` either, which is
  the schema-level statement of the same rule.
- **Nor into the illustrator, which is the leak the writer-shaped rule would miss.**
  `build_book(…, style: str = "crayon")` (`book.py:60`) passes `style` straight to
  `illustrator.illustrate` (`:123–132`), and "render it in the Moonrise Observatory style" is by
  far the most natural way a theme would reach generation. The decision is "not a conditioning
  variable for **generation**", not "not in `StoryRequest`", so `style` is inside the boundary:
  **the theme must not reach `style`, or any other `build_book` argument.** The child's artwork is
  the art direction; the theme is the room it is shown in.
- **It is therefore not a bias concern** and must not be listed as one. A variable that never
  reaches generation cannot bias generation; the same reasoning as gender in §10.
- **The temptation this rule exists to refuse** is obvious and will arrive: a child on the
  Shallow Reef theme "should" get a story under the sea. It is a nice idea and it is a different
  feature — a *setting* the child or parent chooses, which `StoryRequest.setting` already exists
  for (`interface.py:34`) and which a parent can type today. Wiring it to the theme instead would
  make a decoration silently steer what a child reads, and would narrow every story that child
  ever gets to one territory. If the owner wants themed stories, it is `setting`, asked for
  explicitly, per story.
- **It is cheap to pin with a test, and should be.** Once `yip-api` exists, one test asserting
  that a child's theme reaches **neither the `StoryRequest` handed to the writer nor any argument
  of `build_book`, `style` included** costs a few lines and holds the rule after everyone has
  forgotten the argument — build two books for the same child under two different themes and
  assert the captured calls are identical. The same spirit as
  `tests/app/test_web_surface.py` on `feat/KAN-163-web-app-v0`, which enforces the `kids-ux` rules
  by reading the shipped files rather than trusting review. Rules like this one hold for exactly
  as long as nobody is in a hurry.

**Which theme renders an old book: the child's current one.** A book stores no theme. The theme
is a property of the child's *surfaces*, not of the book, so switching theme restyles the whole
library at once and no stored book can break, go missing or render against a palette that no
longer ships. The alternative — pinning the theme at creation — would mean a child's shelf is a
patchwork of five looks, a retired theme has to be kept forever to render one old book, and the
book document grows a field that deletion has to carry. **What is given up, stated:** a book does
not remember how it looked on the day it was made. For a product whose artwork is the child's own
drawing — which does not change — that is a small loss, and it is the right side of the trade. A
theme that is later retired falls back to the base Light Table palette, which is what `tokens.css`
already defines at `:root`.

**What a theme may override, and what it must not.** `app/DESIGN.md`'s concept is "The Light
Table": a dark studio, one warm panel lit from beneath, and the child's drawing glowing on it. A
theme redecorates **the room**; it never touches **the table**.

| May override | Must not override | Why |
|---|---|---|
| `--ground`, `--ground-raised`, `--ground-sunk` | `--table`, `--table-warm`, `--table-edge` | The lit panel is where the child's artwork sits. Tint it and the crayon colours, which `tokens.css` says are tuned against that exact near-white, stop reading. |
| `--room-text`, `--room-text-soft`, `--line` | `--ink`, `--ink-soft` | Text in the room is the theme's; ink on the table is measured at 17.2:1 and stays. |
| The **hue** of `--glow` / `--glow-hot` | The contrast floors | The lamp may shift — cooler for Moonrise, warmer for Lanternwood — but `DESIGN.md` records `--glow` on `--ground` at 11.6:1 and `--ink` on `--glow` at 11.4:1. A theme that does not clear those does not ship. In practice this keeps every lamp in the warm band, because a saturated cool hue cannot clear 11:1 against a near-black ground *(arithmetic from `DESIGN.md`'s figures, not a measurement of a proposed palette)*. |
| `--room-sea`, `--room-grape` | `--crayon-*` | The crayons belong to the child's materials, not the interface. `tokens.css` is explicit: never use a crayon as a UI accent in the room, and never a room accent as ink. |
| A display face for headings | **The reading font** | Baloo 2 was chosen for its single-storey `a` and `g`, which is how a child is taught to write them. The face the child reads a story in is a pedagogical decision, not a decoration. Self-hosted, OFL only — a font CDN is a disclosure from a child's screen. |
| One background image for the room | `--tap-min`, `--tap-primary`, `--tap-gap`, the motion tokens | 104/120 px and `prefers-reduced-motion` are `kids-ux` hard floors. No theme may shrink a target or speed up a transition. |

**A constraint that catches the obvious first idea, stated carefully because it is easy to
misquote.** `DESIGN.md` has a rule that *"story backdrops must stay light — a near-black night sky
made the child's drawing vanish into it"*. That rule is about **`scenes.js`'s per-page backdrop**,
the thing directly behind the child's artwork — and the override table above already puts both
that and `--table` out of a theme's reach, so it is not a constraint on themes at all. The room
being near-black is the Light Table concept working as designed (`--ground: #16101f`).

The constraint a theme does carry is the same principle one layer out: **a theme background
surrounds the table and the spread; it never sits behind the drawing, and it must recede.** Low
detail and low contrast as it approaches the table's edge, nothing busy or high-contrast within a
hand's width of the artwork, and nothing that competes with the lamp. A theme that fails this
makes the child's own drawing hard to find, which is the one thing this product must never do.
The twilit and sunlit descriptions in the table below are taste rather than rule — but they are
good taste, because a dark-on-dark background is where the recede requirement is easiest to meet
and hardest to notice when it is not.

**The five.**

| Theme | Territory | The room | The lamp | The background |
|---|---|---|---|---|
| **Moonrise Observatory** | space, without the vacuum | deep indigo, cool | pale gold, like a planet lit from one side | a moonlit hillside, a telescope, a sky of soft stars — **twilight blue, never black** |
| **Shallow Reef** | undersea | teal-dark, warm not green | sunlit amber | sunlight through shallow water, kelp and a sand floor — the lit-from-above layer, not the deep |
| **Fernback Valley** | dinosaurs | mossy near-black with a brown cast | warm ember | great ferns and a far volcano at dusk, a dinosaur silhouette small on a ridge |
| **Thistle Keep** | fairy-tale castle | plum-dark, closest to the base palette | candle gold | a small castle on a hill, banners, a long evening sky |
| **Lanternwood** | jungle and animals | deep leaf-dark | lantern amber | hanging lanterns in a warm canopy, animal shapes among the leaves |

Each is one background image, one palette override, and at most one display face. Each must be
original work or OFL/CC0 assets we hold the rights to, which is Question 17. The names were
chosen **not to evoke any franchise, character or studio** — but no trademark search has been
run, and that search belongs in Question 17 alongside the assets, not in this sentence.

**Three surfaces, one source of truth.** The owner asked that a theme drive the story library, the
drawing page and the narration page. Mechanically that is **one** change: `yip-api` returns
`theme` with the child profile, the app sets `data-theme` on the document root, and
`app/themes/<name>.json` supplies the overrides above as CSS custom properties — the same `:root`
variables `tokens.css` already defines, so no component needs to know a theme exists. The only
surface that needs more thought is the reader: `DESIGN.md` says `js/scenes.js` owns a per-page
backdrop and a placement, and a theme background behind a scene backdrop is two backgrounds. The
theme should dress the **frame** — the room around the spread — and leave the page's own backdrop
to `scenes.js` *(inferred from `DESIGN.md`; `scenes.js` was not read)*. **The parent dashboard is
not themed**, in any theme: it is an adult surface, `DESIGN.md` gives it the quiet panel treatment,
and a dashboard that changes colour per child makes a safety-critical screen inconsistent.

### 10. What is deliberately NOT stored

- **The child's name, outside the profile document.** This bullet used to say "in any structured
  field", and the owner's flow changed it; the change is written out here rather than quietly
  dropped. There are now **three** places a child's name may exist, all named rather than hidden:
  `children/{child_id}.nickname`, which the parent chooses, is told need not be real, and which
  **never leaves that document** (§1); `character_name`, which lives in a book's
  `request_snapshot` and in page text because the product speaks it aloud (Option B); and the
  scanned consent form behind `evidence_ref`, which a real form will name the child on, sits in a
  parent-only bucket, is never read by the request path, and is covered by Question 2. Everywhere
  else — prompts, object names, URLs, logs, emails, BigQuery, the deletion ledger, the consent
  record — a child is a `child_id` and nothing else, and that is what "pseudonymous" now means
  here.
- **A child's gender, any child-level pronoun, and any pronoun field at all in v0.** Decided by
  the owner (§1): not collected, and **not a conditioning variable anywhere in the pipeline** —
  no story content is tuned by it. Nothing in the code consumes one (finding 9), so there is no
  field to minimise; if a pronoun is ever needed it belongs to the drawn character on the story
  request, per book, never to the child.
  **A consequence worth writing down so it is not read later as an oversight:** because gender is
  neither collected nor used for conditioning, it is **not a declared variable in any bias
  report**, and its absence there is a decision rather than a gap. `drawing/bias_report.py`
  declares country and category because the drawing recogniser is measured across them; a
  variable the product does not hold and does not condition on cannot be sliced, and adding the
  field in order to measure fairness on it would mean collecting a sensitive attribute of every
  child to study a bias the pipeline has no mechanism to express. The same reasoning covers the
  theme (§9), which never reaches the writer.
- **Date of birth.** `age` in years is enough for the age mode; a DOB is an identifier.
- **A parent's password, in any form, including a hash.** Firebase Auth holds it (§7). The only
  secret in this schema is the parent gate's PIN hash, and the one-time code's hash while it lives.
- **Anything about a child in the review email**, and no open or click tracking on it (§8). A sent
  message is the one artefact no deletion of ours can reach.
- **A revision history of rejected drafts** (Option J, §5).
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

### 11. How it meets the existing seam

`app/js/api.js` is the only place the UI touches data, and it mirrors the dataclasses field for
field (`api.js:9–13`). `yip-api` must serve those shapes unchanged.

| `api.js` function | Endpoint | Assembled from |
|---|---|---|
| `analyse(drawing)` | `POST /v1/drawings` | Returns the **projection**: `{description, characters:[{label, confidence, candidates, body_type}]}` — exactly `fixtures/analysis.json`, exactly what `DrawingAnalysis` holds minus the private sheet. Nothing to strip at the boundary, because the embedding was never in the response object. |
| `buildBook(request)` | `POST /v1/books` → `GET /v1/books/{id}` | `{subject, story:{title,pages}, illustrations, narration, reading_level, consistency, safety:{flagged,reasons}, description}` from the book document plus its `pages` subcollection. `story.pages` is `pages[].text` in index order; `illustrations[i].image_ref` and `narration[i].audio_ref` are short-lived signed URLs, which `image_ref`'s own docstring permits. |
| *(new)* `library(cid)` | `GET /v1/children/{cid}/books` | Access patterns 1 and 2. Returns `{book_id, title, thumb_ref, approved_at, page_count}` for approved, unarchived books, **plus the pending placeholders of Option K(2)**, which carry no title and no thumbnail. Never archived, never refused, never pages. `thumb_ref`, not `cover_ref`: §2. |
| `loadSettings` / `saveSettings` | `GET`/`PUT /v1/children/{cid}/settings` | The settings document. Today `localStorage` (`api.js:93`); the shapes match except for the missing `target_words`. |
| `forgetEverything` | `DELETE /v1/children/{cid}` | §5. Today it clears one `localStorage` key (`api.js:115`), which is the entire deletion story at present. |

**New endpoints the owner's flow adds**, all of them parent-only and all of them behind the gate
session §7 defines:

| Endpoint | What it does |
|---|---|
| `POST /v1/accounts`, `POST /v1/accounts:verify`, `POST /v1/accounts:resendCode` | §7. The last two are the rate-limited ones. |
| `POST /v1/gate:check`, `PUT /v1/gate/pin` | The parent gate (§7, pattern 18). `:check` returns the short-lived **gate session** every other row here requires; `PUT /v1/gate/pin` requires a recent password sign-in, not a gate session. |
| `GET`/`POST`/`DELETE /v1/children` | Several child profiles per parent; `nickname`, `avatar`, `theme`, `age`. |
| `GET /v1/reviews` | Pattern 16 — "what needs me", across this parent's children. What the email links to. |
| `POST /v1/books/{id}:approve`, `:requestChanges`, `:archive`, `:unarchive`, `PUT /v1/books/{id}/rating` | §8. `:requestChanges` carries the feedback text, which is child data and goes through safety check #1 before it reaches a prompt. |

**Three gaps the frontend will feel, all on the request side** (findings 5 and 7): `StoryRequest`
has no `pages`, `likes` or `avoid`; it has no way to carry a parent's feedback or the story being
revised; and the settings have no `target_words`. The
response side still needs no frontend change at all. Recommendation: grow `StoryRequest` rather
than map in the API, since `api.js:78` already documents `StoryRequest.pages` as if it existed — a
one-field-at-a-time slice, not part of S9.

**One response shape does change, and it is small.** The child's library must render a book that
does not exist yet (Option K's pending tile), so the library response carries entries whose
`review_state` is not `approved` and which have no `title` or `thumb_ref` — only the child's own
drawing. `api.js` has no fixture for that state today.

Ids in URL paths: `child_id` and `book_id` are opaque random UUIDs and may appear in paths, where
they will be written to Cloud Run request logs. That is acceptable **because they are random and
carry nothing**; it is also exactly the line that must not move. Nothing derived from a drawing, a
nickname, a character name or a label ever appears in a path, a query string, a Pub/Sub attribute,
an object name — or, now, **a link in an email** (§8), which is a URL that lives in someone else's
system forever and is therefore the strictest case of this rule rather than an exception to it.

## Options

**A. The store.** **Decided on 2026-12-06: (2).** See `app-store-postgres-and-identity-platform`; the options are kept as written because the ADR
answers them. *(1) Firestore* — recommended *at the time*; §3 has the reasoning and the costs
(no FKs, deletion is our code, coarse IAM, permanent location, no analytics), and that cost
list is what turned the decision over. *(2) Cloud SQL Postgres* — **chosen**: real cascades and
SQL, costs an always-on instance, polling instead of listeners, and a migration tool the
project does not have, which is now Alembic. *(3) Firestore + a Postgres ledger* — the ledger
is the one thing that wants to be elsewhere anyway; a small cost for the cleanest IAM boundary.
Half of this survives the decision as Question 12: whether the ledger lives outside the app's
database even now that the database is Postgres.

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
and in that case the book document is simply classed as child data. **One rule this revision adds
to it:** now that a profile carries a `nickname`, the obvious convenience is to pre-fill
`character_name` from it. Do not. That single line would copy the nickname into page text, into
narration audio and into a prompt, and would undo the whole of §1's containment argument in one
assignment.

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

**H. The theme system.** Purely aesthetic in every option below: no variant lets a theme reach the
story writer (§9). *(1) An enum on the profile plus static app assets* — recommended (§9);
nothing to store, nothing to delete, nothing to migrate, and a palette fix ships to everyone at
once. *(2) A `themes/{id}` collection* — a parent could one day build their own; it adds a write
path, a validation problem (a theme is a set of colours that must clear measured contrast floors)
and a row per child to delete, for a feature nobody has asked for. *(3) Free-text colour or image
fields on the profile* — rejected outright: a parent-supplied image URL is a third-party request
from a child's screen, which `kids-ux` forbids, and parent-chosen colours cannot be held to
`DESIGN.md`'s contrast measurements.

**I. The instrument for the parent gate.** *(1) Full password re-entry*, as the owner specified —
strongest secret, and on a shared tablet the browser autofills it, so in practice it is a button
(§7). *(2) A 4-digit PIN, server-checked, with backoff* — recommended; designed to be typed in
front of a child, cannot be autofilled, and the backoff is what makes four digits enough against
the real threat. **Cost:** a second secret to set up, forget and recover. *(3) An adult-level task
("what is 7 × 8?")* — no secret at all and no recovery path, and an eight-year-old passes it.
*(4) Device biometric / passkey* — best when available, not available everywhere, and it needs
(2) as a fallback anyway. Recommend (2), with (1) as the recovery path and the way to change the
PIN.

**J. Revisions: versions or overwrite.** *(1) Overwrite in place with a `revision` counter and a
cap of three* — recommended (§5, §8); bounded storage, one live book, and the superseded
illustrations are deleted in the same operation that writes the new ones. **Cost:** a parent
cannot go back to the draft they rejected, and the dashboard cannot show what changed. *(2) A
`revisions/` subcollection* — full history, and it accumulates exactly the material the review
gate exists to keep from a child: unreviewed generated text and pictures, filed under that child,
which deletion must then carry. *(3) Keep only the previous one* — half the storage argument and
most of the complexity; a reasonable compromise if a parent asks for undo.

**K. What the child's library shows while a story is pending.** *(1) Nothing* — the library holds
only approved books and the child sees no trace of what they made; simplest, and it reads as the
drawing having vanished. *(2) A pending tile showing the child's own drawing, dimmed, labelled "a
grown-up is reading your story"* — recommended (§8); honest, gives the wait a shape, and puts the
thing the child actually made on the shelf immediately. **Cost:** a second query (pattern 2) and a
response shape the frontend has no fixture for. *(3) Show the whole story and gate only saving* —
defeats the gate. See §8's table.

**L. Where the character's pronoun lives.** **Settled by the owner: nowhere, for now.** Kept as a
list because the decision will be revisited the first time a parent says "Ziggy is a she".
*(1) No pronoun field; the writer uses the character's name and `they/them`* — **recommended and
decided** (§1); what the code does today, nothing stored, and a parent who minds says so in the
review gate's feedback for that one book. *(2) `character_pronoun` on the story request, per
book* — where it belongs **if** one is ever added: a fact about Ziggy, and two books by the same
child may differ. *(3) A pronoun on the child profile* — one fewer thing to ask per story, and it
stores a child attribute the pipeline never reads and misgenders any character whose pronoun
differs from the child's. *(4) A `gender` field, as originally asked for* — broader than the thing
consumed, a sensitive attribute of a minor that nothing reads, still needs mapping to a pronoun
before the writer can use it, and **rejected by the owner.**

## Questions to decide

**Answered by the owner since the first draft**, kept in place so the trail is readable: Question 5
(a child profile does carry a name — resolved to a nickname, and the remaining decision is narrower
than the original question), Question 5b (gender — **not collected, and not a conditioning
variable**, which removes the field and its pronoun successor entirely), and Question 8 (age in
years — yes). Questions 15–21 are new.

1. **Which Firestore location, and is it acceptable that it is permanent?** *Recommended:* a US
   multi-region for the course project, recorded as a decision with its GDPR-K consequence written
   down. *Decides:* the S1/infra owner, before the first write.
   **Restated (2026-12-06, by the ADR above):** there is no Firestore location to choose, but the
   question survives with the same force and is still open. It is now **which region holds the
   Cloud SQL instance and `gs://yip-user-content`**. A Cloud SQL instance's region is fixed at
   creation and a bucket's location is permanent, so this is the same one-way door with the same
   GDPR-K consequence, and it still gates the first write. Nobody has answered it.
2. **How is verifiable parental consent actually obtained for the pilot, what does
   `method`/`evidence_ref` hold, and does the form name the child?** *Recommended:* `signed_form`
   plus the scan in a parent-only bucket, matching scoping §2.4 Plan A; and word the form so it
   identifies the *parent* and the `child_id`, not the child by name — if that is not acceptable
   to whoever drafts it, §10 must disclose that the form is a second stored copy of a child's name
   alongside the profile nickname.
   *Decides:* the project owner, with the instructor's IRB answer.
3. **(a) Do consent records survive erasure, and for how long? (b) Do we record the granting
   parent's IP?** *Recommended:* (a) yes, the record minus anything about the child, for 3 years,
   disclosed in the privacy text; (b) no. *Decides:* the project owner; worth asking the
   instructor, since it is the clearest COPPA-versus-GDPR conflict in the design.
4. **Is production child data ever used for training in this project?** *Recommended:* **no** for
   the MVP — build the ledger, the consent scope and the refusal, and leave the export unbuilt.
   Scoping §2.2 lists production data as a training source, so this is a change to that row and
   needs to be said out loud. *Decides:* the project owner.
5. **May a parent type a nickname for a child profile?** **The owner has answered yes** (a child
   has a name), so the first draft's recommendation — a fixed avatar set and no free text — is
   overtaken, and the remaining question is the *form*. *Recommended:* an **optional display
   nickname**, labelled in the UI as not needing to be the child's real name, stored only in
   `children/{child_id}`, never copied anywhere, with the avatar kept alongside it because a
   non-reading child navigates by picture (§1). **Still on the gating list** until the owner
   confirms that wording, because a field created as "Child's name (required)" cannot be walked
   back once parents have typed into it. *Decides:* the product owner.
5b. **Gender — ~~what is it for?~~ Answered and closed.** The purpose given was story pronouns;
   the owner has since decided **not to collect gender and not to condition generation on it**.
   Checked against the code before closing (finding 9): nothing consumes a gender or a pronoun,
   the story is about the drawn character, the child is never addressed, and no UI copy is
   gendered — so **no pronoun field exists either**. If one is ever needed it goes on the story
   request as `character_pronoun`, per book, never on the child profile. Also closed by the same
   decision: gender is not a declared variable in any bias report (§10). *Decided by:* the product
   owner, 2026-12-05.
6. **Cascade or orphan when a drawing is deleted (Option C)?** *Recommended:* orphan, with the UI
   saying which. *Decides:* the product owner.
7. **Is narration stored (Option E)?** *Recommended:* no in v0. *Decides:* the product owner with
   the speech-area owner.
8. **Does the child profile store `age` in years?** **Answered: yes**, by the owner's flow and by
   `presets.mode_for`. Years only, never a DOB. No longer open. *Decided by:* the owner, with the
   story-area owner's `StoryRequest.age` requirement standing behind it.
9. **Who owns `gs://yip-user-content`, its IAM and its lifecycle rules, and does it belong in S1's
   Terraform?** *Recommended:* yes, S1, as a separate bucket from both the data and models buckets.
   *Decides:* the S1 owner.
10. **Does `StoryRequest` grow `pages`, `likes`, `avoid` and a feedback / previous-story pair, or
    does `yip-api` map them (findings 5 and 7)?** *Recommended:* grow
    `StoryRequest`; `api.js:78` already assumes `pages`, and the review gate cannot be built
    without somewhere to put feedback. The same slice should settle the smaller disagreement in
    finding 8: `presets.py` caps the only built age mode at 6 pages while `parent.html` offers 4–10.
    *Decides:* the story-area owner.
11. **Is `Audio`'s docstring corrected to separate narration from read-aloud audio, and is the ADR
    it cites written (finding 3)?** *Recommended:* yes to both; the ADR records the audio promise
    that several files already cite as though it existed. *Decides:* the speech-area owner.
12. **Does the deletion ledger live in a second Firestore database, GCS or BigQuery?**
    *Recommended:* whichever gives the pipeline read access with **no** access to books — verify
    what Firestore named databases plus IAM conditions actually allow before choosing.
    *Decides:* the S9 owner with the S1 owner.
    **Narrowed (2026-12-06, by the ADR above):** on Postgres this is a per-table `GRANT`
    to a role holding no privilege on the book tables, so it needs no second database.
    What is still open is whether the ledger should nonetheless live outside the app's
    database so that it outlives a restore of it.
13. **Is Firebase Auth the identity provider for parent accounts?** No document in the repo says
    so, and this design assumes it (the `uid` key, and "the email lives in Auth, not in
    Firestore"). The owner's email-and-password flow makes this urgent rather than theoretical:
    §7's whole "we never see a password" claim rests on it. *Recommended:* yes — it is the
    cheapest way to not store a password, and it keeps the one piece of parent PII out of our
    database. *Decides:* the S9 owner.
    **Decided (the product owner, 2026-12-06):** yes — Google Identity Platform, and it
    is the only place a parent credential exists. The demo's `password_hash` column is
    deleted rather than migrated.
14. **Who changes `primer-data` so a contribution corpus can be frozen and expired separately?**
    The tool freezes everything in one `processed/` zone under one tag, and tags cannot be
    overwritten, so Option D(3) does not work as the code stands. *Recommended:* only do this if
    Question 4 is yes; then a `--scope`/second-store-root change, built by the data area, not by
    S9. *Decides:* the data-area owner.
15. **Is the one-time code a six-digit code we issue, or Firebase's own emailed link?** The
    built-in Firebase Auth email flows are links, not numeric codes *(verify; Identity Platform
    may differ)*. *Recommended:* use the built-in link if it exists, because it removes
    `verifications/{uid}`, the hashing, the attempt counter and the whole rate-limiting surface
    from our code. Build the code in §7 only if the owner specifically wants the six digits.
    *Decides:* the S9 owner.
    **Decided (the product owner, 2026-12-06):** the built-in link. The owner's
    requirement was email verification, not the six digits; confirmed against the
    provider's documentation that its built-in email flows are links and that Google sends them, so no
    mail provider and no sender domain are needed **for verification** — §8's review notice is a
    different email, and Question 18 still decides whether it exists and what sends it. The cost
    accepted with the link: the sender
    reads `noreply@<project>.firebaseapp.com` and the link lands on a Google-hosted page
    until someone configures a custom action handler and a domain.
16. **PIN or password for the parent gate (Option I)?** *Recommended:* a 4-digit PIN with
    server-side backoff, password as the fallback and recovery path — a password on a shared
    tablet is autofilled and is typed in front of the child (§7). This is a change to what the
    owner asked for and needs their agreement. *Decides:* the product owner.
17. **Who makes the five theme backgrounds, and under what licence?** §9 needs five original
    images and at most five display faces, all self-hosted, all ours or OFL/CC0. *Recommended:*
    one illustrator or one generated-then-edited set, recorded in the repo with its licence beside
    the asset, as `configs/sources.yaml` already does for corpora. **Nothing resembling a
    third-party franchise, character or style passes review**, and the five names in §9 need a
    trademark search before they ship — they were chosen to evoke nothing, but nobody has checked.
    *Decides:* the product owner.
18. **Which transactional email provider sends the review notice, and is email in scope for a
    course project at all?** It is the first third party in the system (§5 point 3). *Recommended:*
    the cheapest provider with open- and click-tracking that can be turned **off** *(verify — some
    enable it by default)*, and a notice that says nothing about the child. If email is out of
    scope, Option (2) in §8 — an in-app review queue — delivers the same gate with no third party
    at all, and is a better v0. *Decides:* the project owner with the S1 owner.
19. **What happens to a book left `awaiting_review` for a long time?** *Recommended:* nudge the
    parent once at 7 days, and at 30 days delete the book and its objects, telling the parent that
    is what happened — an unreviewed generated story about a child's drawing is not something to
    keep indefinitely, and `store_drawings = off` is holding a drawing open for it (§5).
    *Decides:* the product owner. Pattern 20 implements whatever is chosen.
20. **Does the parent review the text before the pictures are made?** It would cut roughly four
    GPU-minutes per feedback round (§8) at the cost of a two-step review. A pipeline change, not a
    schema change. *Recommended:* yes, as a follow-up once the gate works end to end. *Decides:*
    the product owner with the illustration-area owner.
21. **Is the rating for model evaluation, parent memory, or both?** *Recommended:* both, which is
    why the book document carries `model_versions` (§8). If it is memory only, drop that field and
    the KPI export with it; if it is evaluation, the field is required from the first write,
    because a rating whose model is unknown is unusable later. *Decides:* the project owner with
    whoever owns `story_quality_mean`.

## Candidate slices

Ordered so that what cannot be changed later comes first.

1. **S-db1 · The schema and the consent gate, as code.** Dataclasses for the entities above plus a
   `BookStore` Protocol with a fake, in `src/primer/serving/`. The consent state machine and the
   pre-consent refusal are pure functions with tests. No cloud, no Firestore. Usable on its own:
   `build_book` gets a place to put a book, and the refusal is provable in a unit test.
2. **S-db2 · The Cloud SQL instance and `gs://yip-user-content` in Terraform** *(was: Firestore —
   2026-12-06)* (folded into S1). Region, versioning off, soft-delete minimum, uniform access, one
   service account per consumer, the roles and `GRANT`s the ledger's isolation now rests on, and
   the ledger's home per Question 12. **First, because none of it can be changed later.** The
   schema itself is S-db13, which comes before S-db3.
3. **S-db3 · The Postgres implementation of the Protocol** *(was: Firestore, with the
   emulator in tests — 2026-12-06)*, against a disposable database in tests. Access
   patterns 1, 3, 5, 6, 7, and the index pattern 1 needs — which here is an ordinary btree
   index, `(child_id, review_state, approved_at DESC)`, not a declared composite one.
4. **S-db4 · Parent accounts**: Identity Platform wiring, the built-in verification link per
   Question 15 *(was: the one-time code — 2026-12-06)*, the
   unverified sweep, and the parent gate (Option I) **including the server-side recency check on
   every parent endpoint** — not just the screen. Before any child profile can be created, because
   §6's state machine starts at the account.
5. **S-db5 · Several child profiles, with `nickname`, `avatar`, `age` and `theme`.** Small, and
   worth its own slice because it is where the privacy wording lives: the nickname's label, the
   containment rule, and the `privacy_lint.py` regex addition §1 found missing.
6. **S-db6 · The library endpoints and `api.js` switched off fixtures.** The user-visible payoff:
   thumbnail-plus-title, tap to hear, add new.
7. **S-db7 · The review gate**: the `review_state` machine, the notice (in-app first, email only
   if Question 18 says so), approve / request changes / archive / rate, the revision overwrite
   with its in-place object delete, and the pending tile per Option K. The largest of the new
   slices and the one with the most tests that must fail without it.
8. **S-db8 · Themes**: `app/themes/*.json`, the five palettes against `DESIGN.md`'s contrast
   floors, the assets from Question 17, `data-theme` on the three child surfaces, and **the test
   that asserts the theme never reaches the writer** (§9). Independent of everything above except
   the `theme` field, so it can run in parallel.
9. **S-db9 · Deletion**: ledger writes, the ordered walk, orphaning per Option C, the pre-consent
   sweep, the orphan sweeper and the abandoned-review sweep, each with a test that fails without
   it. **Archived books included in the walk**, with a test that proves it.
10. **S-db10 · Consent screens** in `parent.html`, including per-scope grant and withdrawal.
11. **S-db11 · The word jar**, once the rest exist.
12. **S-db12 · Contribution export and freeze-time exclusion** — only if Question 4 is answered
    yes, only after S-db9, and only once Question 14's `primer-data` change exists. This slice
    belongs to the data area, not to serving.

Two slices the 2026-12-06 decision adds:

13. **S-db13 · Models, migrations and a developer's database.** SQLAlchemy models over the
    schema `tools/demo/store.py` already carries, Alembic with the first migration, a
    compose file beside `infra/mlflow/docker-compose.yml`, and a seed script whose team
    accounts are read from an uncommitted file — this repository is public, and real
    addresses in a committed seed would publish them. **Sits before S-db3**, which it
    replaces the Firestore half of S-db2 for; the Terraform half of S-db2 becomes one Cloud
    SQL instance instead of a Firestore database.
14. **S-db14 · Staff, roles and the admin boundary.** The `staff` table, mirroring the role
    into a custom claim **as a UI hint only** *(was: revoking refresh tokens when a role is
    withdrawn — 2026-12-06; the ADR's Decision 5 has why that does not work)*, every
    authorization decision reading `staff` in Postgres, the admin check in front of the
    model-health and app-tracking surfaces, the roles page, and the person-run script that
    creates the first deployed admin — a roles page cannot bootstrap its own first admin.
    Needs **two** tests: one that fails if the staff role can read a child row, and one that
    fails if a role withdrawn in Postgres is still honoured on the next request. The first
    is the data boundary, the second is the window; neither covers the other.
    **After S-db4**, because it keys on the same provider UID.

## Recommendation

*(2026-12-06: "Firestore" below is superseded by `app-store-postgres-and-identity-platform`; read
it as the store, whose first write is a migration against the deployed instance. The five
questions still gate it, with Question 1 restated as the instance's and the bucket's region.)*

Build S-db1 and S-db2 next, in that order, and do not write a document to Firestore until
Questions 1, 2, 4, 5 and 12 are answered. **Those five, and still only those five** — the owner's
flow added a great deal and none of it is irreversible in the way these are. The distinction is
worth keeping sharp, so here it is explicitly:

| Gates the first write | Why it cannot be fixed later |
|---|---|
| **1** The store's region — the Cloud SQL instance and `gs://yip-user-content` *(was: the Firestore location — 2026-12-06)* | Fixed at creation *(verify)*. A GDPR-K decision taken once. |
| **2** What consent is and what evidence holds | A consent record written under the wrong model is not retroactively valid, and consent cannot be gathered after the fact. |
| **4** Do we ever train on production data | Decides whether a contribution corpus exists at all, and a drawing collected before `train_on_contributions` existed was never licensed for it. |
| **5** The nickname field's form and label | A field shipped as "Child's name (required)" cannot be walked back once parents have typed real names into it. **The owner has answered that there is a name; the wording is what still gates.** |
| **12** Where the deletion ledger lives | It must outlive everything it describes and be readable by a service account with no access to books. |
| *Not gating:* 15–21 | A PIN can replace a password, a theme is five static files, an email provider can be swapped, a rating scale can change, and a review state machine can gain a state. All of them are code, none of them is a one-way door. **One near-miss:** Question 21 — if rating is ever for evaluation, `model_versions` must be written **from the first book**, because it cannot be reconstructed afterwards. |

**Superseded on 2026-12-06 by `app-store-postgres-and-identity-platform`** — the paragraph below is the 2026-12-05 verdict,
kept because its final two sentences still hold: what Firestore does badly lands on the
deletion path and the ledger, and those are the two places Postgres turns from application
code into a constraint and a `GRANT`.

The store question itself is still settled: **Firestore, with the parent-owned subcollection
layout**, because every request-path access is a key-path read into one parent's subtree. The
first draft's sharpest claim — that the bookshelf needs no index that does not already exist — is
the one thing the review gate costs, and §4 now declares the composite index rather than pretending
otherwise. What Firestore does badly — referential integrity, coarse IAM, analytics — still lands
on the deletion path and the ledger, and those are the two places this design already treats as
special.

Before starting: S1 must exist (or S-db2 must be built as part of it); someone must answer
Question 4, because "do we ever train on a child's drawing" is the difference between a schema with
a contribution corpus and one without; and someone must answer Question 18, because an in-app
review queue and an emailed one are the same state machine with a very different privacy footprint
— and if email is out of scope for a course project, §8's option (2) is a better v0 anyway.
