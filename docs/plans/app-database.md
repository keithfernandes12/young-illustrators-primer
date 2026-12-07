---
title: The app database on Postgres, with Identity Platform holding the credential
type: plan
created: 2026-12-06
updated: 2026-12-07
status: active
author: rishiparekh
jira: [KAN-51, KAN-68]
tags: [serving, persistence, postgres, alembic, auth, privacy, coppa]
related: [mvp-cloud-deploy, app-store-postgres-and-identity-platform, app-database-and-bookshelf]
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

## Slices

### S1 · Identity tables, migrations, and a database per developer

*size: medium*

SQLAlchemy models for `parents`, `staff`, `gates` and `gate_sessions`; the Alembic scaffold and the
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
- **Acceptance** — the two book axes are separate columns with separate CHECKs, so a state like
  "failed and approved" cannot be written; `deletions` holds no `child_id` and no `uid`; and, the
  line the S2a/S2b split dropped and the review put back, **the demo's SQLite schema and these
  migrations describe the same tables**. S6 is what makes that matter: `tools/demo/store.py`
  writes `INSERT INTO settings (child_id)` and leans on its own DDL defaults, which these
  migrations deliberately do not have, so the port must name every column or go through the ORM.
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
- **Depends on** — S3a, the person-run steps under *Open questions*, and an answer to Question 3.
  Option B is what sharpens that question: it leaves **two** kinds of session at rest, the
  sign-in session and the gate session, so a plaintext `sid` is two bearer tokens rather than one.
  **Jira** — KAN-68.

### S4 · The parent gate

*size: medium*

The PIN, Argon2id, the backoff and lockout, the gate session and its TTL, and the server-side check
on every parent endpoint — not only on the screen.

- **Why separate** — it is the one part of authentication no identity provider does for us, and the
  brief (§7) already works out why `auth_time` cannot carry it.
- **Depends on** — S3b. **Jira** — KAN-68.

### S5 · Staff, roles and the admin boundary

*size: medium*

Writing `staff`, mirroring the role into a custom claim, revoking refresh tokens when a role is
withdrawn, the admin check in front of the model-health and app-tracking surfaces, the roles page,
and the person-run script that creates an environment's first admin.

- **Acceptance** — a staff role grants no read on any child, drawing or book, with a test that
  fails if it does; a withdrawn role stops working without waiting for a token to expire.
- **Needs rework before it is started** — the first line of this slice assumes the web SDK
  route. See the 2026-12-06 decision below: with the session being this product's own cookie,
  a custom claim and a refresh-token revocation are read by nobody. What replaces them is an
  open question, not a detail.
- **Depends on** — S1 and S3b. **Jira** — KAN-51.

### S6 · The demo harness moves onto the models

*size: medium*

`tools/demo/` stops carrying its own DDL and uses these models and migrations, so there is one
schema rather than two.

- **Why last** — until S2 the models cannot hold a book, and the harness is what the product is
  demonstrated on in the meantime.
- **Depends on** — S2b, and PR #101 merging. **Jira** — KAN-164.

## Status

| Slice | State | PR | Notes |
|---|---|---|---|
| S1 | merged | [#106](https://github.com/keithfernandes12/young-illustrators-primer/pull/106) | merged 2026-12-07 UTC as `3a123f4`. Identity tables, Alembic, compose |
| S2a | in review | #122 | Children, settings, consents |
| S2b | in review | #138 | Drawings, the private sheet, books, pages, the word jar, the deletion ledger. Stacked on #122 |
| S3a | merged | [#107](https://github.com/keithfernandes12/young-illustrators-primer/pull/107) | merged 2026-12-07 UTC as `c6d54e9`. The identity client, its Protocol and its fake |
| S3b | not started | | Blocked on the Identity Platform tenant, and on Question 3 |
| S4 | not started | | |
| S5 | needs rework | | Written for the web SDK route; see the 2026-12-06 decision |
| S6 | not started | | Its blocker, #101 (the web app and demo harness), merged 2026-12-07 |

## Decisions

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
  written and read by nobody and a revocation revokes nothing. S5 is marked *needs rework*
  rather than quietly rewritten, because what replaces it (how fast a withdrawn role must stop
  working, and what pays for that) is a decision, not a detail.
- **S3b needs a table S1 did not build.** A product-owned session is a row somewhere, and that
  makes Question 3 — plaintext or hash — govern two bearer-token tables rather than one. It has
  to be answered before S3b, not before S4.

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
3. **Is `gate_sessions.sid` the bearer value or a hash of it?** It is stored in plaintext today,
   copying the demo. The brief's own reasoning in §7 — a secret at rest is a credential at rest —
   applies to a session id as readily as to a one-time code, and anyone who can read the table can
   impersonate an open gate. *Recommended:* store a hash and compare on lookup, decided before S4
   writes the first real session rather than after. *Decides:* the product owner. **Now due before
   S3b**, not S4: a product-owned auth session is a second table of bearer values, and answering
   this once covers both.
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

## Out of scope

- The bucket layout, soft-delete settings and the deletion ledger's home: brief §2 and §5, and
  Question 12 there, which the ADR narrowed but did not close.
- Anything about model training, evaluation or registration: `mvp-cloud-deploy`.
- The web app's screens: they are #101, and S5 is the only slice here that adds one.
