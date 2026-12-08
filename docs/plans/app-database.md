---
title: The app database on Postgres, with Identity Platform holding the credential
type: plan
created: 2026-12-06
updated: 2026-12-07
status: active
author: rishiparekh
jira: [KAN-51, KAN-68]
tags: [serving, persistence, postgres, alembic, auth, privacy, coppa]
related: [mvp-cloud-deploy, app-store-postgres-and-identity-platform, app-database-and-bookshelf, where-secrets-live]
---

# The app database on Postgres, with Identity Platform holding the credential

> Built on `docs/adrs/app-store-postgres-and-identity-platform.md`, the decision, and
> `docs/briefs/app-database-and-bookshelf.md`, the design it decided against (PR #103, merged).

## Where things stand

`src/primer/serving/` holds `book.py` and, since S1 and S3a merged on 2026-12-07 (#106, #107), the identity tables (`models.py`, `db.py`, migrations under `alembic/`) and the identity client (`identity.py`). No Postgres instance or Identity Platform tenant exists yet (S1 in `mvp-cloud-deploy`), so nothing reads or writes them in production. The product runs today on
`tools/demo/store.py` (KAN-164, PR #101): a SQLite file behind a FastAPI harness, written as a
throwaway, which nonetheless implements the whole of `app-database-and-bookshelf` relationally and
proves the design works. `app-store-postgres-and-identity-platform` turned that into the decision —
Postgres with Alembic migrations, Identity Platform as the only holder of a parent credential —
and this plan is how the product gets there. The epics are KAN-51 (storage and the app database)
and KAN-68 (parent accounts and consent); `docs/project_scoping.md` §9 is the deployment context.

The demo harness keeps working throughout. It is retired onto these models in S6, not before, so
that no slice here leaves the product unrunnable.

## Sources read

- `docs/adrs/app-store-postgres-and-identity-platform.md` — the decision, its options and its costs.
- `docs/briefs/app-database-and-bookshelf.md` — §1 (fields), §3 (the store argument), §5
  (deletion), §6 (consent), §7 (accounts and the gate), §10 (what is never stored).
- `tools/demo/store.py` on `feat/KAN-164-demo-harness`, as the schema that already works.
- `docs/plans/mvp-cloud-deploy.md` S1 and S13, for what the deployed environment is and is not.
- Jira KAN-51, KAN-68, and the open PRs (#91, #92, #93, #101, #103, #104).
- The provider's documentation for the built-in email **link** flow and for custom claims.

Not read: anything inside a running Identity Platform project — none exists yet. Assumed: that the
deployed environment is the single one S1 provisions, and that nobody wants a second GCP project.

## Contract

- **Target behaviour** — the product's data lives in Postgres; every schema change is a committed
  Alembic migration; a developer gets a working database from one compose file and one command; the
  parent's credential and address exist only with the identity provider; privilege lives in a table
  the sign-up path cannot write.
- **Not doing** — the bucket layout for drawings, pages and audio (brief §2; it is unchanged by the
  store and belongs with the deletion slice); anything that changes what `build_book` is handed;
  a second GCP project.
- **Patterns to follow** — `tools/demo/store.py` for the schema and the state machines;
  `infra/mlflow/docker-compose.yml` for how this repo runs a local Postgres; `primer.serving.book`
  for module shape.
- **Boundaries** — `primer.serving` may not import from `tools/`; nothing outside
  `primer.serving.db` decides what "the database" means; a theme, a nickname or a label never
  reaches a log, a URL or an object name.
- **Test plan** — the schema's rules are tests, not comments: no credential column, no address
  column, no privilege on a parent row, and a migration that is proved to match the models rather
  than assumed to. Fakes replace the identity provider until S3.

## A note on slice names

Two plans are in play and both number their slices. **Unqualified `S1`…`S7` on this page are this
plan's.** Where a slice of `docs/plans/mvp-cloud-deploy.md` is meant it is written with the plan's
slug in front — `mvp-cloud-deploy S1` (the Terraform foundation), `mvp-cloud-deploy S9` (the
serving API), `mvp-cloud-deploy S10` (build and canary deploy). The #131 review (F28) found the
two sets being used interchangeably, which sent an obligation to a slice whose acceptance says
something else entirely.

## Slices

### S1 · Identity tables, migrations, and a database per developer

*size: medium*

SQLAlchemy models for `parents`, `staff`, `gates` and `gate_sessions` (whose `sid` became the digest `sid_hash` in #141); the Alembic scaffold and the
first migration; `infra/app/docker-compose.yml`; `sqlalchemy` and `alembic` as dependencies and
`psycopg` as a `db` extra.

- **Why separate** — it is the precondition for everything else here, and it is the slice where the
  ADR's two absences become something a test enforces rather than something a document asks for.
- **Touches** — `src/primer/serving/{models,db}.py`, `alembic/`, `alembic.ini`, `infra/app/`,
  `pyproject.toml`, `requirements.txt`, `tests/serving/`.
- **Acceptance** — `alembic upgrade head` creates the four tables on Postgres and reverses cleanly;
  the migration and the models are proved to agree; adding an `email` or `password` column anywhere
  fails the suite.
- **Testing** — drift (remove a column from the migration → the comparison fails), the credential
  and address bans (add such a column → the parametrised test fails), the cascade (drop
  `ON DELETE CASCADE` → the gate outlives its parent), one head, up and down.
- **Depends on** — nothing. **Jira** — KAN-51.

### S2a · The child profile, its settings, and the consent record

*size: medium*

`children`, `settings` and `consents` as models and one migration, with the brief's §6 machine as
CHECK constraints where a constraint can hold it.

- **Why separate from S2b** — S2's table list was written from `tools/demo/store.py` and turned
  out to be wrong in two ways (see the dated correction below), and the three tables here are the
  ones that decide *whether* anything may be processed. The content tables are what gets made
  afterwards. Reviewing a consent design in the same diff as twenty-five book columns would bury
  it.
- **Touches** — `src/primer/serving/models.py`, `alembic/versions/`, `tests/serving/`.
- **Acceptance** — deleting a parent takes the children and their settings and **leaves the
  consent records standing**; a value outside `consent_state`, `scope` or `state` is refused by
  the database rather than only by the caller; no table but `children` can hold a nickname.
- **Depends on** — S1. **Jira** — KAN-51.

### S2b · Drawings, books, pages, the word jar and the deletion ledger

*size: large*

`drawings`, the drawing's private character sheet, `books`, `pages`, `words` and `deletions`.

- **Why separate** — `books` alone has twenty-five columns and two state machines (§8), and
  `pages` carries the word timings. This is also where the brief's §10 "deliberately not stored"
  list has to be checked field by field.
- **Acceptance** — the two book axes are separate columns with separate CHECKs, so neither can
  be asked to carry the other's states, and **`failed` or `refused` with any review state but
  `draft` is refused by the database** (`ck_books_review_needs_ready`): the library reads
  `review_state = 'approved'` without a status filter, so that pairing would put a failed book on
  a child's shelf. The CHECK is deliberately narrow and says nothing about `building`, so the
  rest of brief §8's transition table ("archived is only reachable from approved", and what a
  revision may do) stays with the write path (S4/S5) (#138 review, F4). `deletions` holds no `child_id` and no `uid`.
- **Not done here, and moved to S6** (#138 review, F6): **the demo's SQLite schema and these
  migrations do not yet describe the same tables**, and no test compares them. `tools/demo/store.py`
  has no `words` or `drawing_sheets` table, no `pages.narration_object`, `duration_s` or
  `word_timings`, no status CHECK on `drawings`, and a different `books.safety` default. S6 is
  what makes that matter: `tools/demo/store.py`
  writes `INSERT INTO settings (child_id)` and leans on its own DDL defaults, which these
  migrations deliberately do not have, so the port must name every column or go through the ORM.
  **Closed by S6 (#142)** except `books.safety`: the demo still writes `{"flagged": false, "reasons": []}` where the model defaults to `{}`, which the demo's reader relies on.
- **Depends on** — S2a. **Jira** — KAN-51.

### S3a · The identity client, its Protocol and its fake

*size: medium*

`primer.serving.identity`: the four Identity Toolkit calls this product makes (sign-up, sign-in,
send the provider's verification link, read an account), an `Identity` Protocol for everything
above to depend on, a `FakeIdentity` for tests and the demo, and the refusal-to-exception
mapping. No endpoints, no database writes, no session.

- **Why separate** — this is the half that can be built and proved before anyone touches a GCP
  console, and splitting it is what keeps S3b from being a slice that cannot be started. It is
  also where the owner's routing decision is cashed in, and that deserves to be reviewable on
  its own rather than buried in endpoint code.
- **Touches** — `src/primer/serving/identity.py`, `tests/serving/`, `.env.example`.
- **Acceptance** — every documented provider error code becomes a type the product can act on;
  the API key is sent in a header and appears in no URL; no exception raised here carries an
  address, a password or a token; the factory refuses to start when the key is unset.
- **Testing** — a recording transport stands in for the network, so the requests are checked by
  reading what would have been sent; `HttpsTransport` is checked against a stubbed `urlopen`.
  Nothing here reaches Google.
- **Depends on** — nothing (it is stacked on S1 only to keep the branch order straight).
  **Jira** — KAN-68.

### S3b · Parent accounts on Identity Platform

*size: large*

The endpoints: sign-up, sign-in, asking for the verification link again, and the create-on-first-request
path that gives a verified provider user a `parents` row — with the reconcile for the two states
that path can leave behind. Also this product's own session, which is where the server-side route
leaves a gap S1's schema does not yet fill.

- **Why separate** — it is the first slice that needs a cloud resource, and S3a means the wait
  costs nothing that is already buildable.
- **Acceptance** — an unverified user reaches no endpoint; a provider user with no row, and a row
  with no provider user, are both detected and named; the server learns that a verification link
  was clicked only at the next sign-in, and says so where a parent can see it.
- **And the acceptance that pays for Option B** — the sign-in and sign-up routes never log their
  request body, and the password reaches nothing but the single outbound call to the provider.
  **Enforced by a test or a `privacy_lint.py` rule, not by a comment**, because an intention is
  not a mitigation and this is the cost the owner accepted rather than a cost that was avoided.
  S3a has nothing to carry this: `primer.serving.identity` imports no logger at all, which is why
  it lands here with the first route that takes a password from a request.
- **And a second origin this slice must close** (found 2026-12-07) — Identity Platform created
  `young-illustrators-primer.firebaseapp.com`, and the verification email's default action handler
  lives at `https://young-illustrators-primer.firebaseapp.com/__/auth/action`. That is exactly the
  second origin on a parent's screen that the server-side-REST decision existed to avoid. It is
  load-bearing until this slice replaces it — deleting the domain breaks verification email — so
  S3b moves the action URL onto our own domain rather than removing anything first.
- **Depends on** — S3a, and the person-run steps under *Open questions*. Question 3 is answered (a SHA-256 hash).
  Option B is what sharpens that question: it leaves **two** kinds of session at rest, the
  sign-in session and the gate session, so a plaintext `sid` is two bearer tokens rather than one.
  **Jira** — KAN-68.

### S4 · The parent gate

*size: medium*

The PIN, Argon2id, the backoff and lockout, the gate session and its TTL, and the server-side check
on every parent endpoint — not only on the screen. **Expiry is enforced here as well as stored**: a
lookup never returns an expired row, with revocation and a sweep (KAN-225; the #141 review, F8).

- **Why separate** — it is the one part of authentication no identity provider does for us, and the
  brief (§7) already works out why `auth_time` cannot carry it.
- **Depends on** — S3b. **Jira** — KAN-68.
- **What is built, and what is not (#145).** The lock exists: `PUT /v1/gate/pin`, `POST /v1/gate:check`,
  `DELETE /v1/gate` and `gate.open_for()`, with the backoff and the gate session. **It guards no
  endpoint yet**: no parent endpoint exists, so nothing calls `open_for`, and the first slice that adds
  one must call it before doing anything and test that it does (KAN-240). The client still sends
  `{password}` and `/v1/me` hard-codes `gate_open: False`, so the dashboard cannot be opened against
  `yip-api` until the client switches to a PIN (KAN-239).
- **A condition on an owner decision** — the 2026-12-07 decision below accepts "no old PIN" *because
  this is a demonstration*. Before a family who is not in the room uses the product, changing an
  established PIN must require the old PIN, and forgetting it must go out of band through the
  provider's email (KAN-241). That sentence belongs here as well as in the decision: this is where the
  next slice reads, and the decision alone is how a condition gets lost.

### S5 · Staff, roles and the admin boundary

*size: medium*

Writing `staff`, the admin check in front of the model-health and app-tracking surfaces, the roles
page, and the person-run script that creates an environment's first admin. The check **reads the
`staff` table on every admin request**; no role is cached, mirrored into a claim, or carried in a
token (owner, 2026-12-06, replacing the web-SDK text this slice was written with).

- **Acceptance** — a staff role grants no read on any child, drawing or book, with a test that
  fails if it does; withdrawing a role stops the next request, with no token to wait out.
- **The cost, accepted** — one `staff` read per admin request. It buys instant revocation and
  leaves no second copy of privilege anywhere, which is the property a cached claim cannot have.
- **Until this slice exists** — `dev.html` and `dashboard.html` must not be reachable on the
  public origin. They ship in `app/Dockerfile` today, so this is a deployment check, not a
  code change.
- **Depends on** — S1 and S3b. **Jira** — KAN-51.

### S7 · The grants migration, and the test that proves it

*size: small*

The migration that gives `yip-api` its rights: `GRANT SELECT, INSERT, UPDATE, DELETE` on the
tables that exist and `USAGE, SELECT` on their sequences, then `ALTER DEFAULT PRIVILEGES … IN
SCHEMA public` so later tables are covered without a hand-written grant. It runs as `yip-migrate`,
reads the grantee from `PRIMER_DML_ROLE`, and refuses when that is unset unless
`PRIMER_NO_DML_ROLE=1`.

- **Why separate** — it is the only migration whose subject is a *role* rather than a table, it is
  the one that cannot be written until the identity decision exists (2026-12-07), and the #131
  review found that no slice claimed it (F28). It is not part of S2b, which would hide a privilege
  change inside a schema change.
- **Touches** — `alembic/versions/` (one new revision, after `a41d7c9e52b8`), `tests/serving/`,
  `infra/app/docker-compose.yml` (header only: the opt-out).
- **Acceptance** — **the two-role test**, which makes its own roles and its own database on a
  Postgres named by `PRIMER_TEST_POSTGRES_URL` (compose brings one up) instead of adding a second
  role to the compose file, so it leaves the developer's database alone: a DDL role that owns the
  database and is *not* a superuser, and a DML role, `PRIMER_DML_ROLE` set, `alembic upgrade head`, then an `INSERT` as the DML role that
  succeeds and a `DROP TABLE` as the same role that fails. Plus: with neither variable set the
  migration *fails* rather than passing; with `PRIMER_NO_DML_ROLE=1` it is a recorded no-op; and
  a table created by a later migration is reachable by the DML role without a new grant, which is
  what proves the default privileges rather than the explicit ones.
- **Depends on** — S1 (there must be a table to grant on). Independent of S2b. **Jira** — KAN-51.

### S6 · The demo harness moves onto the models

*size: medium*

`tools/demo/` stops carrying its own DDL and uses these models and migrations, so there is one
schema rather than two. That includes the session tables: the demo store keeps a plaintext `sid`
in `auth_sessions` and `gate_sessions` today, which contradicts decision 3, and moving it onto
`primer.serving.sessions` and `sid_hash` is part of this slice (found in the #141 review, F9).

- **Why last** — until S2 the models cannot hold a book, and the harness is what the product is
  demonstrated on in the meantime.
- **Depends on** — S2b, and PR #101 merging. **Jira** — KAN-164.

## Status

| Slice | State | PR | Notes |
|---|---|---|---|
| S1 | merged | [#106](https://github.com/keithfernandes12/young-illustrators-primer/pull/106) | merged 2026-12-07 UTC as `3a123f4`. Identity tables, Alembic, compose |
| S2a | merged | [#122](https://github.com/keithfernandes12/young-illustrators-primer/pull/122) | merged 2026-12-07 as `4f0230e`. Children, settings, consents |
| S2b | merged | [#138](https://github.com/keithfernandes12/young-illustrators-primer/pull/138) | merged 2026-12-07 as `a96e2a0`. Drawings, the private sheet, books, pages, the word jar, the deletion ledger |
| S3a | merged | [#107](https://github.com/keithfernandes12/young-illustrators-primer/pull/107) | merged 2026-12-07 UTC as `c6d54e9`. The identity client, its Protocol and its fake |
| S3b | storage and endpoints merged | [#141](https://github.com/keithfernandes12/young-illustrators-primer/pull/141), [#144](https://github.com/keithfernandes12/young-illustrators-primer/pull/144) | the session tables merged as `1bf1e7d`; sign-up, sign-in, sign-out and `/v1/me` merged as `3de0775` (2026-12-08 UTC). The verification link still waits on a production domain (see S3b's second-origin note), and the client's code flow has no route behind it (KAN-238) |
| S4 | in review | [#145](https://github.com/keithfernandes12/young-illustrators-primer/pull/145) | the PIN with Argon2id, the backoff and lockout, the gate session and `open_for()`. When merged, read it as: the lock exists but guards no endpoint (KAN-240), the client still sends a password (KAN-239), and "no old PIN" is a demo-only decision with a condition (KAN-241). Not done |
| S5 | not started | | Reworked 2026-12-06: the admin check reads `staff` per request |
| S6 | merged | [#142](https://github.com/keithfernandes12/young-illustrators-primer/pull/142) | merged 2026-12-07 as `02aafeb`. The demo's database is built by the real migrations; its own stand-ins are `demo_credentials`, `verifications`, `objects`, `outbox`. Sign-in and gate sessions are the product's tables, minted through `primer.serving.sessions` ([#141](https://github.com/keithfernandes12/young-illustrators-primer/pull/141)) |
| S7 | merged | [#140](https://github.com/keithfernandes12/young-illustrators-primer/pull/140) | merged 2026-12-07 as `8cf7096`. The grants migration, its refusal when `PRIMER_DML_ROLE` is unset, and the two-role test. CI runs it against a Postgres service (KAN-224, #143) |

## Decisions

**2026-12-07 (owner)** — **Changing a PIN needs no old PIN.** Setting one and replacing one are the
same route, and a valid recent sign-in is enough for both.

The #145 review raised the hole and it is real: on a family tablet with an autofilled password, a
child can sign in, set a PIN of their own and open the gate — and that is the same one-tap button
whose existence is the reason the gate is a PIN rather than password re-entry. So the gate is
defensible and the path that sets the gate's secret is not.

Accepted anyway, scoped and dated: this is a one-day course demonstration, nobody will reach a
flow where a parent replaces an established PIN, and the alternatives both cost more than the
demonstration is worth — an old-PIN challenge needs a screen and a recovery path, and an emailed
link needs the provider's action handler to live on our own domain, which is still outstanding
(see S3b's second-origin note).

**What makes this safe to accept is that it is written down.** The condition on it: *before this
product is used by a family who is not in the room with us*, changing an established PIN must
require the old PIN, and forgetting it must go out of band through the provider's email — never
through "sign in again", because a sign-in is the thing autofill already does. A later slice that
makes the gate real inherits that sentence, not this paragraph's convenience.


**2026-12-06 (review, Adit-Vakil)** — when a grant and a withdrawal share an `occurred_at`, **the
withdrawal wins**, so the tie fails closed: if the grant cannot be shown to be newer, the scope reads
as withdrawn. `models.latest_consent(child_id, scope)` is the one query that applies it (order by
`occurred_at` desc, withdrawn first, `consent_id`), narrowed by the existing index to the rows at
the newest time. No slice calls it yet: the first caller is the consent-write path, KAN-216. The cost is that a
parent who withdraws and re-grants inside one tick must grant again; the opposite error processes
a child's data without consent. A rule a person may want to overrule, so it is recorded here, not
only in the docstring. Tested on the migrated database in both write orders.

**2026-12-06 (owner)** — `downgrade()` does not drop `consents`. `models.RETAINED_TABLES` is the
list, and S2b's `deletions` ledger joins it for the same reason: these are the places where
*keeping* data is the privacy measure rather than a risk, and losing one is not an outage that
migrating forward again can fix.

Two things it cost, both handled rather than discovered later. **S1's
`test_downgrade_removes_everything_it_made` was asserting the defect** — that nothing at all
survives — so it now asserts that nothing survives *but* `RETAINED_TABLES`, and it is renamed to
say so. And **a table that survives a downgrade is still there on the way back up**, so `upgrade()`
has to tolerate finding it; if it did not, the exemption would have turned every re-upgrade into a
crash instead of a lost record. It does not skip silently: it compares the columns it finds against
the columns it would have created and refuses to continue if they differ, because an upgrade
running against a schema it did not make is worse than one that stops. The honest limit is that it
compares names and not types.

**2026-12-06 (correction)** — S2's table list was wrong in two ways, because it was read off
`tools/demo/store.py` rather than off the brief. **`objects` is not a table in this product.** The
demo has one as a stand-in for the bucket, and its own comment says so; brief §2 puts every byte in
`gs://yip-user-content` and has a document hold an object *name*. Creating an `objects` table would
have built the demo's scaffolding into the real schema. **And two entities were missing:** the word
jar (`children/{child_id}/words/{word}`, brief §1) and the drawing's private character sheet, which
is split out precisely so a handler that reads a drawing cannot leak an embedding. Both are S2b.

**2026-12-06** — Which closed sets are the database's rule, and which are not. `consent_state`,
`scope`, `state` and `age_mode` are CHECK constraints: the first three decide whether a child's
drawing may be processed at all and the fourth picks the pipeline preset, so a bad value is a
behaviour bug rather than a cosmetic one. `avatar` and `theme` are **not** constrained — brief §9
makes a theme a set of static assets, and pinning them would mean a migration to ship a colour.
That is a cost argument, not a safety one: an unknown theme is not harmless (`tools/demo/store.py`
records one that was `javascript:alert(1)`, and brief §1 says a theme is never a colour or a URL),
so the app's validation is load-bearing and the guard lives in one place that is not the schema.
A portable shape check on the column is an open question. `consents.method` is not constrained
either, because the brief's list ends in an ellipsis and its Question 2 is open; inventing a closed
set here would be the schema answering a question the brief left to a person.

**2026-12-06** — `consents` has no foreign key to `parents` or to `children`, so no cascade reaches
it. This is the one place where *keeping* data is the privacy measure: brief §6 requires the proof
that consent was given to outlive the family it refers to. The price is stated rather than designed
away — a surviving record keeps `uid` and `child_id` linked after everything else about that child
is gone — and it is survivable only because the nickname is not in it.

**2026-12-06** — `children.age_mode` allows the brief's two values, while
`primer.story.presets.MODES` builds one and `tools/demo/store.py` pins its own tuple to that one.
The schema records the design; `mode_for` already refuses an unbuilt mode by name, so a parent's
stored preference for one is a product state and not a corrupt row.

**2026-12-06** — Defaults for `settings` are Python-side, not DDL. A server default has to be
written per dialect — a SQLite boolean is an integer and a Postgres one is not — and a default that
differs between the two is exactly the drift the migration test exists to catch. `consent_state`
has no default at all, in either place: a row that arrives without it is refused rather than
quietly taking the value that decides whether a drawing may be processed.

**2026-12-06 (owner)** — The five decisions that were blocking the deployment path, answered
together. Each is recorded with what it costs, because none of them is free.

1. **The Cloud SQL instance is in `us-central1`.** The region the rest of the project already
   names. It is fixed at creation, so it is a one-way door; it is recorded here rather than left
   to whoever runs `terraform apply`.
2. **Cloud Run reaches Cloud SQL through the built-in connection.** *Revised the next day; see
   the 2026-12-07 entry below, which is the one in force.* The text that follows is the revised
   decision, kept here so the numbered list reads as a whole: **the Python Connector, with IAM
   database authentication**.
   The application holds no database password at all: the service account *is* the database user,
   and `enable_iam_auth=True` makes the connector fetch and refresh the credential. Still no Auth
   Proxy sidecar. The two settings beside it are part of the decision rather than a tuning detail:
   **cap `max_instances`**, and keep the pool small (`pool_size` 2–3, `max_overflow` 0). The
   smallest shared-core tier defaults to roughly 25 connections, and memory is the real limit
   rather than the flag — so `SHOW max_connections` is read **from the instance once it exists**,
   and the cap is derived from that number rather than from this paragraph.

   **Derived 2026-12-07, from the measured 25** (see Verified facts): `pool_size` **2**,
   `max_overflow` **0**, `max_instances` **4**. The budget is about **20**, not 25, once
   Postgres's reserved superuser connections and Cloud SQL's own agents are subtracted.

   The worst case is a deploy, not steady state. Cloud Run applies `max-instances` **per
   revision** and a rollout runs two revisions while traffic shifts, so the ceiling is two
   revisions' worth: 2 × 4 × 2 = **16**, plus the migration job's 1 and a developer's `psql` at 1,
   is **18 of about 20**. **The margin is 2.** It was 8 until the #131 review (F17) pointed out
   the per-revision multiplier, which would have made it 2 × 8 × 2 = 32 against 20 — a sizing that
   held exactly as long as nobody deployed. Order helps and is worth stating: the migration job
   runs to completion *before* traffic shifts (`mvp-cloud-deploy` S10), so in practice its
   connection and the rollout peak do not overlap; 18 is the pessimistic reading, which is the one
   to size on.

   Three things this rests on, named rather than assumed. **"Per revision" is not cited here** —
   it is the documented behaviour as understood today, and S10's first canary is where it gets
   confirmed against the real service and written into Verified facts. If it proves to be
   *service*-level instead, the service-level `max-instances` setting is the lever and the
   arithmetic gets simpler, not harder. **One worker per container**: nothing in this repository
   sets uvicorn workers, and two would double every figure above. **A `db-f1-micro` under real
   page load** remains unmeasured; it is a shared-core machine, which Google does not recommend
   for production, and S10 is where that gets revisited if the demonstration becomes a product.

   `max_overflow` is 0 on purpose: an overflow connection is the pool quietly exceeding the
   cap this decision exists to enforce, and a request that waits is better than an instance that
   cannot connect at all. Also set `pool_recycle` under an hour: an IAM credential is an OAuth
   token valid for one hour, and while the connector refreshes it for *new* connections, a pool
   that holds one open indefinitely is the shape in which that expiry is discovered in production.
   The cost of 4 is a lower ceiling on concurrent instances. For a demonstration whose slowest
   stage is a GPU queue, that ceiling is not what will bind first.

**2026-12-07 (owner)** — **The migrations run as their own identity, `yip-migrate`.** It holds
DDL; `yip-api` is reduced to DML. Answers Question 9, raised by the #131 review.

The reason is the one this plan applies everywhere else: the request-serving identity should not
be able to drop a table. `yip-api` was granted `ALL PRIVILEGES` by hand while the instance was
being set up, which made the service that answers a child's page request also the service that
could delete the book it is reading.

Five obligations come with it. All fail loudly except the connection one, fourth in the list,
which only shows under load.

- **The grants live in a migration of their own, and it is a no-op where the roles do not
  exist.** One mechanism, not two: an earlier draft said a person sets them by hand while
  Question 9 said the migration does, and the #131 review (F12) caught the plan describing both.
  Three constraints decide the shape, and the last two were found by the same review (F20, F21).

  1. `ALTER DEFAULT PRIVILEGES` **with no `FOR ROLE`** applies to the executing role, so running
     it as `yip-migrate` needs no role membership. By hand as `postgres` it needs `FOR ROLE`,
     which requires the executor to be a *member* of that role — on Cloud SQL, where `postgres`
     is `cloudsqlsuperuser` rather than a true superuser, that means granting the role to
     `postgres` first. Avoided rather than solved, and **not verified**: we no longer take that
     path.
  2. **It is not migration 0001.** `alembic/versions/20261206_0f3a21c7b9d4_identity_tables.py`
     is merged (#106) and has already run — on every developer's compose database and in CI.
     Editing a migration that has run is the drift this plan warns about elsewhere, and "it has
     not run against the *cloud* instance yet" is not the same statement. The grants go in a new
     migration.
  3. **Default privileges only reach objects created after them**, so a later migration cannot
     rely on them for the tables that already exist. The grants migration therefore does both:
     `GRANT` on all existing tables and sequences `IN SCHEMA public`, and `ALTER DEFAULT
     PRIVILEGES … IN SCHEMA public` for everything created afterwards. Doing both also makes the
     ordering question disappear.

  **And it must not break the places where those roles do not exist** — but it must not skip
  silently either, which is where the first draft of this plan was wrong (#131 review, F27).
  `infra/app/docker-compose.yml` has one role, `primer`, and CI has no IAM, so a migration that
  hard-codes `"yip-api@…iam"` fails every local and CI run. The grantee is therefore read from
  `PRIMER_DML_ROLE`. The trap is what "no-op when unset" would have meant: **Alembic records the
  revision as applied whether or not `upgrade()` did anything**, so a deployment that forgot the
  variable would never re-run it, every later table would stay ungranted, and nothing would say
  so — a `/healthz` canary touches no table as `yip-api`.

  So the migration **refuses** when `PRIMER_DML_ROLE` is unset, unless `PRIMER_NO_DML_ROLE=1`
  says the absence is deliberate. Compose and CI set the opt-out; a deployment that forgets the
  variable fails at migrate time, which is the moment someone is watching. The deployed job sets
  `PRIMER_DML_ROLE` explicitly, and `mvp-cloud-deploy` S10's acceptance checks the result with
  `has_table_privilege(<dml role>, <a real table>, 'INSERT')` rather than trusting that the
  migration ran — the privilege is the thing that matters, not the revision number.

  Skip the grants however they are run and the *migration* succeeds while the first request after
  it fails on a table that plainly exists, which points at the wrong component.
- **`yip-migrate` must own every object**, because default privileges follow the creating role.
  Anything created by `postgres` or by `yip-api` is outside them, and no amount of
  `ALTER DEFAULT PRIVILEGES FOR ROLE "yip-migrate@…"` reaches it. The database is empty today, so
  there is nothing to hand over; after the first migration runs as `yip-migrate` the rule
  maintains itself, and the only way to break it is to create a table from a `psql` prompt.
- **The grants are enumerated, and sequences are separate.** `yip-api` gets
  `SELECT, INSERT, UPDATE, DELETE` — not `ALL`, which also carries `TRUNCATE`, `TRIGGER` and
  `REFERENCES`, two of which undo the point of the split. Default privileges `ON TABLES` do not
  cover sequences, so a second `ON SEQUENCES` line is needed: nothing uses an identity column
  today, which is exactly why this is worth writing down before S2 adds one. And `yip-api` keeps
  `USAGE` on the schema — a `REVOKE ALL ON SCHEMA public` takes away the privilege it needs to
  see any table at all, so the revoke and the re-grant are one step, not two.
- **One more connection.** The migration job is short-lived and single-connection, so it is 1
  rather than a pool, and it runs before traffic shifts rather than beside it. It is counted in
  decision 2's arithmetic above, where the margin is 2 — this is the obligation that does not
  fail loudly: it shows up as a connection refused under load, long after anyone changed
  anything.
- **A second identity**, with its two Cloud SQL roles *and* its own database user inside the
  instance (`cloud_iam_service_account`; `google_sql_user` in Terraform). The IAM bindings alone
  do not make a Postgres role, and an identity that can reach the instance but has no role in it
  fails at connect time (#131 review, F15).

What this does **not** buy, stated precisely because the first version of this sentence overclaimed
and the #131 review (F14) was right to say so. **`yip-api` keeps `DELETE`.** It can empty `books`
with one unqualified statement, so "it could delete the book it is reading" — the rationale this
decision was first argued with — remains true after the split. What the split removes is `DROP`,
`TRUNCATE` and `ALTER`: schema loss, not row loss. Row loss is the business of backups and of the
code review that reads every statement without a `WHERE`.

**And the separation is only real if `yip-api` cannot become `yip-migrate`.** If `yip-api`'s
service account holds `roles/iam.serviceAccountUser` or `roles/iam.serviceAccountTokenCreator` on
`yip-migrate`, it can impersonate its way to DDL and the whole arrangement is decoration. Neither
role is granted today; S1's Terraform is where that becomes something a `plan` would show.

**2026-12-07 (owner)** — Decision 2 above is revised: **the Python Connector with IAM database
authentication**, where it first said the built-in socket with a password. The owner chose IAM
authentication, and that choice decides the connector with it — an IAM login uses an OAuth access
token as its password, valid for one hour, so something must fetch and refresh it, and Google's
documentation states that automatic IAM database authentication requires a Cloud SQL connector.
The application now holds **no database password at all**: the service account is the database
user. **Not confirmed, and not relied on:** no official page describes supplying an IAM token as
the password over Cloud Run's `/cloudsql/...` socket, so that combination stays untested here.
What it costs: one dependency (`cloud-sql-python-connector`), and a connection path that is not a
plain DSN — local development stays on `infra/app/docker-compose.yml` over TCP, and
`primer.serving.db` is the only module that may know the difference. This entry is dated apart
from the five above because a decision that changed deserves a date of its own; the five were
taken on 2026-12-06.

   **Why the revision.** The owner chose IAM database authentication over a password, and that
   choice decides the connector too. IAM logins use an OAuth 2.0 access token as the password, and
   it is valid for one hour; something has to fetch it and refresh it before it expires. Google's
   documentation states that automatic IAM database authentication requires a Cloud SQL connector.
   Writing that refresh by hand against the mounted socket was the alternative, and it buys
   nothing: a maintained implementation already exists, and a mistake in ours would surface as
   connections failing exactly one hour after a deploy. **Not confirmed, and not relied on:**
   no official page describes supplying an IAM token as the password over Cloud Run's
   `/cloudsql/...` socket. That combination is untested here, which is the second reason the
   connector wins.

   What the revision costs: a dependency (`cloud-sql-python-connector`) and a connection path that
   is not a plain DSN, so local development and Cloud Run no longer connect the same way. Local
   work stays on `infra/app/docker-compose.yml` over TCP; `primer.serving.db` is the only module
   that may know the difference.
3. **A session row stores a hash, never the value.** A 256-bit random token is issued, its
   SHA-256 is stored, and lookup is by hash. Plain SHA-256 is correct *because* the token is
   high-entropy random: Argon2 exists to make guessing a low-entropy secret expensive, and
   spending that cost on every authenticated request would buy nothing. This answers Question 3
   and governs **both** bearer-token tables — the sign-in session and the gate session — so it is
   settled before S3b rather than before S4.
4. **The admin check reads `staff` on every admin request.** No cached role, no custom claim, no
   refresh-token revocation. Revocation is then immediate. The admin boundary is built rather than
   deferred; S5 above is rewritten to say so.
5. **Narration is built as S8**: Piper or Kokoro on a CPU Cloud Run service, with word timestamps
   for read-along highlighting. The browser's `speechSynthesis` was the stand-in, not the answer.

**2026-12-06 (correction)** — **Narration may be stored; read-aloud audio may not.** The two are
different sounds with different rules, and this plan's earlier shorthand ran them together.
Narration is synthesised output and belongs to the `store_narration` consent scope; read-aloud
audio is the child's own recorded voice and is never stored
(`docs/briefs/app-database-and-bookshelf.md` §0, the third numbered finding). The brief also
records that `src/primer/speech/interface.py:17–21` applies the read-aloud rule to narration while
citing an ADR that does not exist, so the conflation is in the code as well as in the shorthand.

**2026-12-06** — `staff` carries no email column, for the same reason `parents` carries none: the
provider holds the address. The cost is that the roles page resolves a UID to an address through
the provider as it renders, which is a call per row. Taken because one copy of an address is the
whole of the ADR's argument, and a table of team addresses in a public repository's schema invites
exactly the seed file the ADR warns about.

**2026-12-06** — `staff` has no foreign key to `parents`. A teammate is not required to have a
family account, and someone who deletes their own should not thereby lose their admin rights.

**2026-12-06** — Column types stay portable (no `JSONB`, no `UUID`) so that the migration can be
proved in CI, which installs no database service. The cost: `display_order` is a JSON array
Postgres cannot index by content, and nothing reads it by content.

**2026-12-06 (correction)** — `parents.status` is the brief's `active | deletion_requested |
deleted`. S1 first shipped `active | suspended`, which invented a state no document asks for and
dropped the two §5 needs: `deletion_requested` is set before the deletion walk begins, so that a
run which stops halfway can be told apart from a live account and resumed. Caught in review
before the migration was merged, which is the only reason it did not need a second migration to
undo the first.

**2026-12-06** — The schema guard is a pinned column list per table, not a list of forbidden
words. A blacklist of `password`/`email` passed `contact_address` and `pwd`, both measured. The
pinned list fails on *any* new column until someone widens it deliberately, which is the review
that rule is worth.

**2026-12-06 (owner)** — The server calls the identity provider; the browser does not. Question 1
below, answered by the product owner. The web SDK would have put a second origin on a child's
screen, against a CSP that `app/js/api.js` asserts in as many words, and would have had to be
vendored by hand in a repository with no npm. The cost accepted: a password now crosses this
process on its way to Google. It is never written down, and `tests/serving/test_identity.py`
is where that is held to.

**2026-12-06** — Two consequences of that choice, which the plan above did not have:

- **S5 was written for the SDK route and no longer says anything.** Mirroring a role into a custom
  claim and revoking refresh tokens are how you reach an *SDK* session. If the session is this
  product's own cookie and the admin check reads the `staff` table on each request, then a claim is
  written and read by nobody and a revocation revokes nothing. S5 was marked *needs rework*
  (since rewritten; see the later 2026-12-06 and 2026-12-07 entries) rather than quietly rewritten, because what replaces it (how fast a withdrawn role must stop
  working, and what pays for that) is a decision, not a detail.
- **S3b needed a table S1 did not build** (built in #141: `auth_sessions`, and `gate_sessions.sid` became `sid_hash`). A product-owned session is a row somewhere, and that
  makes Question 3 — plaintext or hash — govern two bearer-token tables rather than one. It has
  to be answered before S3b, not before S4 (answered: store a hash).

**2026-12-06 (review)** — `InvalidCredentials` carries a constant message and discards the provider's
code. Merging `EMAIL_NOT_FOUND` and `INVALID_PASSWORD` into one *type* was not enough: an
independent review found that `str(exc)` still told them apart, and this module invites callers to
log an `IdentityError`. One request per candidate address and the log is the address-confirmation
oracle the merge existed to prevent.

**2026-12-06 (review)** — A 5xx is `IdentityUnavailable`, not a refusal. There is nothing about the
call to fix, and a caller that backs off and retries on "unavailable" should do so for an outage.

**2026-12-06 (review)** — `FakeIdentity` refuses a malformed address and a password under six
characters, which the real provider refuses first. A fake that accepts what production rejects
lets an S3b test pass on input that would never have reached an account.

**2026-12-06 (owner, side conversation)** — The verification link stays the provider's, and the
`oobCode` is POSTed **from our page to our API** rather than sent from the browser to Google. So
`connect-src 'self'` holds for that round trip too, and the browser still reaches no origin but
ours — which was the whole reason Option B was chosen over the SDK. The server, which already
holds the API key, is what talks to the provider.

**2026-12-06** — No JWT verification, and so no `google-auth` and no `firebase-admin`. On this
route an ID token reaches us from Google over TLS, in the answer to a call we made; it never
arrives from a browser claiming to hold one. Checking the issuer's signature on a token the
issuer just handed us proves nothing TLS has not proved already. This stops being true the day a
client presents its own token — a mobile app, say — and the module docstring says so.

**2026-12-06** — The API key goes in the `x-goog-api-key` header, not in `?key=`, which is a departure
from every example on the provider's own REST page. Google's API-key guidance asks for the header
because a key in a URL is a key in every log and every exception that quotes a URL. Being wrong
about this fails loudly and at once — every call returns a key error — which is why it was the
safe way round to be wrong while no tenant exists to measure against.

**2026-12-06** — `EMAIL_NOT_FOUND` and `INVALID_PASSWORD` both become one `InvalidCredentials`.
Telling them apart is how an address list gets confirmed, and no caller in this product has a use
for the difference.


**2026-12-07 (owner)** — **The instance, the IAM user and the database name are committed into
`infra/serving/service.yaml`**, not supplied at deploy time. Decided on #152's second reviewer
question. None of the three is a secret: the connection name and the database name are topology,
and the IAM user is the service account the manifest already names in `serviceAccountName`, with
`.gserviceaccount.com` removed — a reader who can see one can see the other. Reading them from the
manifest is what makes a revision reproducible from the repository: the alternative spreads the
deployed configuration between a file and whatever shell last ran, which is how two environments
quietly stop matching. `where-secrets-live` is unaffected and the boundary it draws still holds —
the API key stays in Secret Manager, and the database has no password to place anywhere, because
IAM authentication replaced it.

**What this does commit us to:** these values are now part of the change history, so moving the
instance, renaming the database or pointing a second environment at its own instance is a pull
request rather than a deploy flag. That is the intended cost while there is one environment. The
moment a second one exists, this entry is the thing to revisit, and the shape to reach for is a
per-environment manifest rather than unsetting them, because `primer.serving.db` refuses a
half-filled configuration on purpose.

## Verified facts


**2026-12-06** — **Mutating the models and mutating the migration find different bugs, and S2a's
first 18 probes only did the first.** A test that builds the schema with `Base.metadata.create_all`
cannot see a migration that disagrees with the models, and the migration is what reaches Postgres.
Measured by an independent review: adding `server_default="active"` to `consent_state` **in the
migration alone** left the whole suite green — on Postgres, every insert that omitted the column
would then have started a child *consented*. So did renaming `'read_aloud_audio'` to
`'read_aloud'` in the migration alone, which on Postgres makes every read-aloud grant fail and roll
back the §6 grant transaction. The cause was that no test ever wrote a **legal** value into the
migrated schema: the constraint tests all wrote junk and expected a refusal, which proves a CHECK
exists but nothing about which values it allows. Every value of `CONSENT_STATES`, `AGE_MODES`,
`CONSENT_SCOPES` and `CONSENT_RECORD_STATES` is now inserted into the migrated database, both sides
of the `age` and `pages` bounds are written, and a second probe round mutates the migration: 8 of 8
caught, including those two.

**2026-12-06** — `nullable=False` on a plain `JSON` column does not mean what it looks like, and a
Python-side `default` does not rescue it. Measured, one variable at a time:

| | `default=list` off | on |
|---|---|---|
| plain `JSON` | accepted, stored `'null'`, read back `None` | accepted, stored `'null'`, read back `None` |
| `JSON(none_as_null=True)` | refused by NOT NULL | accepted, stored `'[]'`, read back `[]` |

A Python `None` encodes as the JSON document `null`, which is a perfectly good non-NULL value, so
the column held it and read it back as `None` where the annotation promises `list[str]` — and the
first caller to iterate it raises `TypeError`. `settings.target_words` and `settings.avoid` use
`none_as_null=True`.

**2026-12-06** — **A foreign key is not the only way to delete a consent record, and the other
way leaves no trace in the schema.** SQLAlchemy's ORM cascades independently of the database: a
`relationship("Consent", primaryjoin=..., cascade="all, delete-orphan")` declared on `Parent` —
the kind of line somebody adds to get "a parent's consent records" — makes `session.delete(parent)`
issue DELETEs for those rows at flush time, with **no foreign key anywhere** and the migration
looking exactly as it does now. Measured: with that one line added, the consent record was gone
(`consents left: 0`) and the whole S2a suite stayed green, because the survival test deleted with
raw SQL and the no-cascade test reads `__table__.foreign_keys`, which is the database's view.

Two changes, so that two independent tests now catch it: the survival test deletes through the ORM
(`session.delete(parent)`), which is the path an application takes, and
`test_no_orm_relationship_can_delete_a_consent_record` walks `Base.registry.mappers` and asserts no
relationship touches `Consent` in either direction. Re-measured with the same line added: both
fail. Found by a review agent that ran out of budget before it could report; its last line was the
question, and the question was right.

**2026-12-06** — `alembic revision --autogenerate` writes CHECK names in full, wrapped in
`op.f()`, which marks a name final so the convention is not applied to it twice. That is correct
and is *not* the bug the first migration hit; the bug is a full name written **without** `op.f()`.
The generated migration was converted to bare names so the repository has one convention rather
than two, and `test_check_constraints_in_migrations_are_named_bare` is what keeps it that way.
Worth knowing before the next person runs `--autogenerate` and wonders why its output fails a test.

**2026-12-07** — What exists in the GCP console, made by hand because S1's Terraform does not
exist yet (owner, choice A): Cloud SQL instance **`yip-db`** in `us-central1` with
`cloudsql.iam_authentication=on`; service account `yip-api` holding `roles/cloudsql.instanceUser`
and `roles/cloudsql.client`, and existing as a database user of type `cloud_iam_service_account`;
Identity Platform on, with the email/password provider on and email-link sign-in off; secret
`primer-identity-api-key`. The `postgres` password is in the owner's password manager and no
machine reads it (`where-secrets-live`).

**2026-12-07 — the identities and the one-time split are applied; the grants are not.**
`docs/runbooks/app-database-identities.md` was run against the shared project. This entry
replaces the earlier "the plan is ahead of the database" one, which is now false (#131 review,
F11 and F33).

**Applied, and checked read-only against GCP rather than taken from a report:** the `yip-migrate`
service account exists, holding exactly `roles/cloudsql.client` and `roles/cloudsql.instanceUser`
at project level; its database user exists on `yip-db` as `CLOUD_IAM_SERVICE_ACCOUNT`, beside
`yip-api@…iam` and `postgres`; `get-iam-policy` on `yip-migrate` returns an **empty** policy and
`yip-api`'s project bindings are those same two Cloud SQL roles only, so neither
`serviceAccountUser` nor `serviceAccountTokenCreator` exists in either direction (F31 passes from
both sides); and the instance is confirmed `yip-db`, `POSTGRES_16`, `db-f1-micro`, `ZONAL`,
`us-central1`.

**Applied, reported by the owner from a `psql` session and not independently checkable:** the
privilege split. The ownership pre-check returned `cloudsqlsuperuser` for the database and
`pg_database_owner` for the schema — neither resolving to `yip-api`, which is the condition that
matters — and the four `has_*_privilege` columns returned `f, t, f, t`: `yip-api` cannot create a
schema, keeps `USAGE` on `public`, cannot create in it; `yip-migrate` can. The PG14-only
`REVOKE CREATE ON SCHEMA public FROM PUBLIC` was correctly skipped on a 16 instance. Role
membership for `yip-api` came back as expected, with no inherited superuser path.

**Still pending, and the reason "the split is applied" on its own would overclaim:** there are no
table grants and no default privileges, because there are no tables. `yip-api` holds `CONNECT` and
`USAGE` and nothing else until **S7's migration** runs. A reader who stopped at the first sentence
of this entry would believe the arrangement is finished; it is half-finished by design, and the
half that is missing is the half a running product needs.

**No service account can read that secret yet, and that is correct.** Nothing is deployed to read
it, and `where-secrets-live` grants `roles/secretmanager.secretAccessor` per secret to the one
service that needs it — so the binding is something **S10 creates** when `yip-api` is deployed,
not something S1 imports. Written down because "granted to nobody" and "nobody checked" look
identical in a document read six weeks later.

**2026-12-07 (and the instance it replaced)** — The first instance, `yip-app`, was created as
**`db-perf-optimized-N-4`, REGIONAL, 100 GB**, reporting `max_connections` **600**. Nobody chose
that: the console's creation flow offers the Enterprise Plus editions first, and a shared-core
tier appears only under the Enterprise edition, so the plan's `db-f1-micro` was never on offer.
It was found by asking for the tier rather than trusting the connection count, and the count is
what gave it away — 600 is not a shared-core number. It was replaced the same day, while empty,
and deleted. Kept here because the trap is reusable: **a `max_connections` that looks generous is
evidence about the machine, not about the workload.** Note also that Cloud SQL holds a deleted
instance's name for about a week, which is why the replacement is `yip-db` and not `yip-app`.

**2026-12-07** — `yip-db` is **`db-f1-micro`, ZONAL, 10 GB**, and `SHOW max_connections` reports
**25**. Both measured by the owner on the live instance. This is the number decision 2 was waiting
for, and it is small enough to be a real constraint rather than a formality: Postgres keeps
`superuser_reserved_connections` (3 by default) for superusers, and Cloud SQL's own agents hold a
few more, so the application's budget is roughly **20**, not 25.

**2026-12-06** — SQLAlchemy 2.1.10 and Alembic 1.20.1 install on this project's Python with one new
transitive dependency, Mako 1.4.3; MarkupSafe was already pinned. Checked by installing into the
project venv and reading the metadata.

**2026-12-06** — `docker compose version` is v5.5.1 on the owner's machine, and
`infra/app/docker-compose.yml` brings a healthy `postgres:16` up on port 5433 without colliding
with the Airflow stack's Postgres on 5432. Against that container,
`alembic upgrade head`, `downgrade base` and `upgrade head` again all succeeded, and `psql \d`
showed the named constraints, `timestamp with time zone` and the `ON DELETE CASCADE` the models
declare. So S1's acceptance is met on Postgres and not only on SQLite, even though the suite
itself runs on SQLite.

**2026-12-06** — A CHECK constraint named in full inside a migration is named twice. `op.create_table`
builds on the metadata `alembic/env.py` passes as `target_metadata`, so `models.NAMING` is applied to
whatever name it is given, and of the five patterns only the CHECK one contains
`%(constraint_name)s`. `name="ck_parents_status"` therefore reached Postgres as
`ck_parents_ck_parents_status`, where a later `DROP CONSTRAINT` would have missed it. Measured with
`psql`; **no test in the suite could have seen it**, because SQLite does not reflect CHECK
constraints and the migrated database looked identical. Migrations now name a CHECK after its
column alone, and `test_check_constraints_in_migrations_are_named_bare` reads the source, which is
the only check available without a Postgres in CI. This is the clearest argument yet for the CI
service that S1's open question asks about.

**2026-12-06** — `ConfigParser` interpolates `%` in a value stored with `set_main_option`, so
putting a percent-encoded password into Alembic's config raises `ValueError: invalid
interpolation syntax` before anything connects. A Cloud SQL password is percent-encoded in its
DSN, so this would have broken `alembic upgrade head` on deploy and nowhere else. `alembic/env.py`
now reads the URL instead of writing it back, and a test migrates a database whose path contains
`%25`.

**2026-12-06** — `urllib` wraps only the *sending* of a request in `URLError`. Waiting for the
answer raises `TimeoutError`, a dropped connection `http.client.RemoteDisconnected`, and a
truncated body `http.client.IncompleteRead` — the three commonest ways a cloud service fails, all
of them escaping a caller that catches only `URLError`. Read out of `AbstractHTTPHandler.do_open`
in this project's venv and reproduced against a stubbed `urlopen`. `HttpsTransport` catches
`OSError` and `HTTPException`.

**2026-12-06** — `raise ... from None` suppresses the *display* of the original exception but still
hangs it on `__context__`. An `IncompleteRead` carries the bytes it managed to read, which on
these calls can be the start of an ID token, so suppressing the display is not enough: the
refusal is raised after the handler exits, where `__context__` is empty. Measured — the token was
reachable as `exc.__context__.partial` before the change and the attribute is `None` after it.

**2026-12-06** — `bool("false")` is `True`. `emailVerified` is read with `is True`, not `bool(...)`,
because it is the flag that decides whether an unverified parent reaches anything and the
provider omits it rather than sending false. The fail-open version passed the whole suite, which
is why there is now a parametrised test for every falsey shape.

**2026-12-06** — The four REST calls, read from the provider's own reference: `accounts:signUp`
and `accounts:signInWithPassword` (body `email`, `password`, `returnSecureToken`; answer `localId`,
`idToken`, `refreshToken`, `expiresIn`), `accounts:sendOobCode` (body `requestType: VERIFY_EMAIL`
and `idToken`) and `accounts:lookup` (body `idToken`; answer `users[0].emailVerified` and
`users[0].createdAt` in milliseconds). A refusal is a 4xx whose `error.message` *is* the code.
Documented codes: `EMAIL_EXISTS`, `OPERATION_NOT_ALLOWED`, `TOO_MANY_ATTEMPTS_TRY_LATER`,
`EMAIL_NOT_FOUND`, `INVALID_PASSWORD`, `USER_DISABLED`, `INVALID_ID_TOKEN`, `USER_NOT_FOUND`.
**From documentation, not measured** — there is no tenant yet. Two things the page does *not*
say, handled anyway: `INVALID_LOGIN_CREDENTIALS`, which replaces the first two when
email-enumeration protection is on, and the ` : detail` suffix this API has long appended to some
codes.

**2026-12-06 (correction)** — Question 4 says the provider "carries a boolean, not a timestamp".
It carries both: `accounts:lookup` returns `createdAt`. The recommendation does not change, but
the reason does — `lookup` with a browser API key reads only the account whose token you hold, so
nothing a signed-out sweep can use. Enumerating unverified accounts needs a service account, which
is a bigger decision than the sweep. S3b recording its own `created_at` stands.

**2026-12-06** — The provider's built-in email flows are **links**, not numeric codes, and Google
sends them from its own infrastructure, so no transactional mail provider is needed. Checked
against the provider's email-link and email-action-link documentation.


**2026-12-07 — decision 2 is built, and three things were found building it.** The connector path
is `primer.serving.db` (KAN-136). What the work exposed, in the order it hurt:

1. **The deployed image had no Postgres driver of any kind.** `infra/serving/Dockerfile` installs
   `.[serving]`, and that extra was `fastapi` and `uvicorn`. So every route merged in #144 and
   #145 — sign-up, sign-in, `/v1/me`, the whole parent gate — could not have run in the deployed
   gateway, and no test could have told us: the suite runs on SQLite and CI installs `demo`.
   A slice that ends at a green suite does not end at a working service.
2. **Two pools, not one, inside a single process.** `accounts.register` and `gate.register` each
   memoise their engine, but each in its own closure, so a bare `db.engine()` was called twice and
   built two pools, two sets of connections and two connectors. Decision 2's arithmetic counts one
   pool per instance (2 × 4 × 2 = 16 of about 20); two pools make it 32, over the budget, and it
   would have appeared as refused connections under load rather than anywhere a test looks.
   `db.engine()` now caches one engine per process, and `tests/serving/test_db.py` pins it.
   **That cache needs a lock, which is the same bug one layer down.** Both callers reach it from
   `run_in_threadpool`, so the first two requests to a cold instance run it on different threads
   at the same moment; unlocked, both see no cached engine and both build one, and each closure
   keeps its own for the life of the process. A single-threaded test cannot see it, so the test
   starts eight threads behind a barrier against a deliberately slowed build.
3. **The refusal is found on the first request, not at startup.** A half-filled configuration —
   the instance set, the IAM user not — raises rather than falling back to a laptop's database,
   but `accounts.register` builds its engine lazily and `/healthz` touches no database. So the
   startup probe passes either way. What the refusal buys is the message, not the moment: "the
   instance is set and the user is not" sends the next person to the deployment, where "connection
   refused to localhost:5433" sends them to the network.

   **Correction, same day:** an earlier version of this entry defended that laziness as letting a
   revision deploy before its database is ready. That is not true and is corrected rather than
   deleted. `create_engine` does not connect — it parses the URL, imports the driver and builds a
   pool — measured against an unroutable host, where it returned in 0.22 s. Building eagerly would
   not have required the database to be up; it would only have moved this refusal to startup,
   which is what review finding F1 on #139 asked for elsewhere in the same package: `app.py`
   builds the recogniser and the story writer eagerly for exactly that reason, while its comment
   at `app.py:391` gives the opposite rule for `accounts`. One package, two rules, and no owner
   for the engine. **KAN-256** settles all three together by giving `yip-api` a lifespan hook.

**2026-12-07 — the three values `infra/serving/service.yaml` carries were read back from the live
instance**, not copied from this plan: `gcloud sql instances describe yip-db` gives connection name
`young-illustrators-primer:us-central1:yip-db`, `POSTGRES_16`, `db-f1-micro`; `gcloud sql users
list` shows `yip-api@young-illustrators-primer.iam` and `yip-migrate@young-illustrators-primer.iam`
as `CLOUD_IAM_SERVICE_ACCOUNT`; `gcloud sql databases list` shows `primer`.

**2026-12-07 — `yip-db` has a public IP (`34.66.253.78`, PRIMARY).** This matters because the
Cloud SQL connector defaults to `ip_type=PUBLIC`: a private-only instance would need Serverless VPC
Access and a VPC connector before Cloud Run could reach it at all, and neither exists. The public
IP is not an exposure on its own — IAM database authentication and the instance's authorised
networks still gate every connection — but **if anyone makes the instance private-only, the
gateway stops being able to connect**, and that is the thing to remember rather than the address.

**Correction, 2026-12-08:** the sentence above is wrong about authorised networks. `gcloud sql
instances describe yip-db` shows **none configured**. What gates a public-IP connection is that,
with none, direct TCP is refused and only the Auth Proxy or a language connector can get in —
which is our path — together with IAM (`roles/cloudsql.client` on the service account) and IAM
database authentication. So none should be added for the connector. (`gcloud sql connect` adds the
caller's IP as an authorised network for the duration of the command and removes it afterwards, so
seeing one on the instance mid-command does not contradict this.)

**2026-12-08 — the instance accepts unencrypted connections.** `settings.ipConfiguration` reads
`requireSsl: false` and `sslMode: ALLOW_UNENCRYPTED_AND_ENCRYPTED`. Our path is unaffected: the
connector always brings its own TLS and client certificate. But the instance *would* accept a plain
connection, a weaker posture than it needs for a database that will hold children's data. Owned by
**KAN-258**, which sets `sslMode` to `ENCRYPTED_ONLY`. The stronger
`TRUSTED_CLIENT_CERTIFICATE_REQUIRED` would suit the service, since the connector already presents
a client certificate, but it breaks `gcloud sql connect`, which
`docs/runbooks/app-database-identities.md` uses while the section 6 grants are unapplied; it is a
later step once nothing needs manual `psql`. Not done in this branch, and nothing here depends on it.

**2026-12-07 — `infra/serving/Dockerfile` runs `uvicorn --workers 1`.** Checked because the pool
arithmetic assumes one process per instance; with `--workers N` the real number would be N times
larger. One process, so the arithmetic holds as written.

## Open questions

1. **Decided 2026-12-06: the server does.** Kept here because the reasoning is the record.
   *Was:* does the browser talk to the identity provider, or does `yip-api` talk to it on the browser's
   behalf? The web SDK reaches Google origins, and the app's CSP is `connect-src 'self'` with
   `api.js` asserting there is no other origin; there is also no npm, so the SDK would have to be
   vendored. *Recommended:* the server calls the Identity Toolkit REST API, the browser stays
   `'self'`, and the session is this product's own cookie. The cost: the server sees a password in
   transit, though it never stores one. *Decides:* the product owner, before S3.
2. **Which person-run steps unblock S3b?** Enabling Identity Platform on the dev tenant, turning on
   the email/password provider, adding `localhost` as an authorized domain, and putting the project
   id and web API key in the git-ignored `.env` with the names mirrored in `.env.example`. An agent
   cannot do these, and `guard_cloud.py` would stop it trying. *Decides:* whoever holds the GCP
   project.
3. **Decided 2026-12-06 by the product owner: a hash.** Kept here because the reasoning is the
   record. *Was:* is `gate_sessions.sid` the bearer value or a hash of it? It was stored in
   plaintext, copying the demo, and the brief's own reasoning in §7 — a secret at rest is a
   credential at rest — applies to a session id as readily as to a one-time code. See the
   Decisions section for what was chosen and why plain SHA-256 is the right hash here.
4. **Where does the unverified-account sweep get its clock?** Brief §1 had `email_verified_at`
   and §7 deletes an account unverified after seven days; the provider carries a boolean, not a
   timestamp, so the sweep as written has nothing to measure. *Recommended:* S3 records when the
   row was created and sweeps on that, since the row is made at sign-up. *Decides:* the S3 owner.
5. **Which of S3a's provider assumptions survive contact with a real tenant?** Four, none of them
   checkable until one exists, each cheap to settle in a single call and expensive to discover
   later: whether `x-goog-api-key` is accepted in place of `?key=` (if not, every call fails at
   once); whether a key created with the console's default HTTP-referrer restriction refuses a
   server that sends no `Referer`; whether `accounts:lookup` accepts a `tenantId`, which S3a sends
   on all four calls; and which code an expired ID token returns, since `TOKEN_EXPIRED` is mapped
   on reasoning rather than on the page. *Recommended:* whoever finishes the console steps runs one
   sign-up and one sign-in and writes the four answers here. *Decides:* the S3b owner.
6. **Can `FakeIdentity` be made to fail the way the real client fails?** It cannot today: nothing
   raises `TooManyAttempts`, `AccountDisabled`, `IdentityUnavailable` or an expired token, so an
   S3b suite driven by the fake would have no coverage of the refusal paths that matter most —
   lockout and outage. *Recommended:* an injection hook on the fake, added by S3b before its
   first endpoint test. *Decides:* the S3b owner.
7. **Decided 2026-12-06 by the product owner: no — `consents` is exempt from downgrade.** Kept
   here because the reasoning is the record. *Was:* should `downgrade()` be able to drop
   `consents` at all? It did, which meant one production downgrade destroyed the consent evidence
   the whole no-foreign-key design exists to keep — the one thing COPPA asks us to be able to
   show, removed by a command whose whole promise is that it is reversible. See the Decisions
   section for what the exemption cost.
8. **Carried into S2b by the S2a review, none of them blocking** (retention, append-only and the
   `uid` lookup: KAN-217; the evidence object name and the first `latest_consent` caller: KAN-216): `consents` has no index on `uid`,
   while a GDPR subject-access request is per parent; a grant and a withdrawal with the same
   `occurred_at` were once unordered; now decided, see the 2026-12-06 tie-break entry under Decisions;
   "append-only" is a docstring claim with no `REVOKE` or trigger behind it; `children.consent_state`
   is a cache with no database invariant tying it to the records it caches; an over-long nickname is
   an `IntegrityError` on SQLite and a `DataError` on Postgres, so the API must truncate as the demo
   does; and `theme`/`avatar` have no portable shape check, which matters because `tools/demo/store.py`
   records that before anything validated them a theme could be `javascript:alert(1)`. Brief
   Questions 3 and 3b — how long a consent record is kept, and by whom — are in no slice at all.
9. **What enforces "`primer.serving` may not import from `tools/`"?** Nothing does, and S6 is
   the slice that will be tempted. *Recommended:* a line in `tests/test_conventions.py`, added
   by whoever builds S6. *Decides:* the S6 owner.
10. **Does `staff` need a dedicated Jira issue?** S5 is filed under KAN-51 because it is part of the
   app database, but nothing in KAN-51's description mentions staff or roles. *Recommended:* a new
   issue, created by a person. *Decides:* the product owner.
9. **Which database identity runs the migrations?** Not `postgres`: `where-secrets-live` puts that
   password in a person's password manager precisely so that no machine reads it, so a migration
   job needing it would break the ADR in its first week. It runs as a service account over IAM
   database authentication, like the app — the question is *which* service account. Today
   `yip-api` was granted `ALL PRIVILEGES` on the database and schema by hand, which means the
   request-serving identity can drop a table, and privilege separation is a thing this plan
   insists on everywhere else. *Recommended:* a second service account, `yip-migrate`, holding
   DDL, with `yip-api` reduced to DML. The costs, stated rather than discovered: a second identity
   created by `docs/runbooks/app-database-identities.md` and imported afterwards by
   `mvp-cloud-deploy` S1, like every other hand-made resource; grants so each new table is usable by `yip-api`
   without a manual grant — forget them and the first request *after* a successful migration
   fails, which is a confusing place to find out; and one more connection. **Where those default
   privileges are set, and the rest of the mechanics, are in the 2026-12-07 Decisions entry,
   which is the single description** — this paragraph deliberately no longer says how. **Decided 2026-12-07 by the product
   owner: yes, a separate `yip-migrate`.** See the Decisions entry of that date for what it
   obliges. Raised by the #131 review (F8).

## Out of scope

- The bucket layout, soft-delete settings and the deletion ledger's home: brief §2 and §5, and
  Question 12 there, which the ADR narrowed but did not close.
- Anything about model training, evaluation or registration: `mvp-cloud-deploy`.
- The web app's screens: they are #101, and S5 is the only slice here that adds one.
