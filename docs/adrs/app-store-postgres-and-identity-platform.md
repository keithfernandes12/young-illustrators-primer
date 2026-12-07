---
title: The app store is Postgres; Identity Platform holds the parent credential
type: adr
created: 2026-12-06
status: accepted
author: rishiparekh
jira: [KAN-164]
tags: [serving, persistence, postgres, auth, migrations, privacy, coppa]
related: [app-database-and-bookshelf, mvp-cloud-deploy]
---

# The app store is Postgres; Identity Platform holds the parent credential

## Context

`app-database-and-bookshelf` designed the app's persistence on Firestore and assumed Firebase Auth,
and flagged both. Section 3 confirms Firestore *"conditional on the nesting below and on Question
1"*. The assumptions section says of the identity provider that **"no source in this repo says
so"** (Question 13). Question 15 left the one-time code unresolved, between a six-digit code we
issue and the provider's own emailed link.

Three things since make the choice concrete rather than theoretical.

**A working relational mirror already exists.** `tools/demo/store.py` — **SQLite**, on
`feat/KAN-164-demo-harness` at `f6e84ee` (PR #101, which is stacked on #93 and not on `main`) — is
this brief's schema as SQL: the brief's field names, the brief's state machines, flat tables with a
`child_id` column standing in for the path segment, and `books_shelf` already an ordinary btree
index — `(child_id, review_state, approved_at DESC)`, three columns — where §4 has to declare a
composite index and reason about which of them Firestore will accept.

Be exact about what that proves. It proves the shape is relational and the state machines close —
the question nobody had asked. It is **not** the Postgres schema: its own first line says "Not the
production store", every column is `TEXT`/`INTEGER` with ISO strings and JSON in `TEXT`, and the
port to `timestamptz`, `uuid`, `jsonb` and real enums is work rather than a copy. Its docstring
names four shortcuts — `password_hash` exists, the deletion ledger is written but nothing consumes
it, pseudonymity is approximated, there is no word jar — and the ledger is the hard half of §5.
SQLite has no roles and no `GRANT`, so it does not exercise the Question 12 answer below either.

**The owner has asked for things a document store does not have.** A database per developer,
created and seeded from scratch by a migration, and a deployed database kept separate from it.
Firestore has no DDL. "Migration" there means a backfill script plus a version of the security
rules: not reviewable as a diff, not runnable in CI, not runnable on deploy.

**Local development carries a toolchain cost nobody had priced.** That this repo has **no Node
toolchain** is checked, not recalled: no `package.json`, `package-lock.json`, `.nvmrc` or
`node_modules` on `main`, on #101's branch or on #93's, and no node or npm step in
`.github/workflows/`; `app/` is deliberately dependency-free ES modules, tested from pytest. The
**Auth** emulator ships only in `firebase-tools`, a Node CLI, so a local sign-in flow puts Node on
every member's machine and in CI *(verify)*. The **Firestore** emulator is the weaker half of this
argument, and saying so is the point: it also ships as a `gcloud` component
(`gcloud emulators firestore start` — a JDK, no Node) and as a container, and `gcloud` is assumed
everywhere in this repo already *(verify)*. So the toolchain cost is real for Auth and avoidable
for Firestore, which is why this is the third reason here and not the first.

What breaks if nothing is decided: two data layers are maintained side by side — the SQL one the
product demonstrates on and the Firestore one it is meant to ship on — for the rest of the project,
with no date at which either is retired.

## Options considered

### A. Firestore for data, Firebase Auth for credentials — the brief's design

**Benefit.** No instance to pay for while the project is idle, which for a course project that sits
unused for days is the strongest single argument and the one section 3 leads with. Every
request-path access is a key-path read into one parent's subtree. A recursive subtree delete.
`mvp-cloud-deploy` S1 provisioned it, so it cost no new infrastructure decision *(this branch
changed S1 to a Cloud SQL instance, which is the cost the Decision below accepts)*.

**Cost.** No referential integrity, so the brief's orphaning rule is application code plus a test
rather than a constraint. Deletion is a client-side walk that can fail halfway. IAM is roughly
database-wide — section 3 calls this *"the single biggest argument against Firestore here"*, and it
is the whole reason Question 12 must find the deletion ledger a separate home. No migrations. Node
and a JDK on every machine. And the demo's SQL store stays a parallel implementation indefinitely.

### B. Postgres for data, our own credential handling

**Benefit.** One system. No external identity dependency, no network needed in local development,
and nothing that can drift out of step with our own tables.

**Cost.** We would hold password hashes — which section 10 lists among the things that must never
be stored, and which `tools/demo/store.py` itself calls *"the first thing to delete when Auth
arrives"*. We would own password reset, lockout, timing-safe comparison and breach response, and we
would still need a transactional email provider before we could send anything at all. For a
five-person team on a course deadline, credential security is the wrong thing to own.

### C. Postgres for data, Identity Platform for credentials — chosen

**Benefit.** Alembic migrations are the literal artefact the owner asked for: reviewable in a pull
request, runnable in CI against a throwaway database, runnable on deploy. A database per developer
costs one compose file — `postgres:16` is already in `infra/mlflow/docker-compose.yml` — and needs
no Node, no JDK and no network. `tools/demo/store.py` stops being a parallel implementation and
becomes the **reference** the product's schema is written from — not the store itself, because
it is SQLite, has no migrations, no row-level security and no concurrent writers. A transactional cascade turns **one** of section 3's stated costs into
a constraint — not two: §5's Option C orphaning also sets `source_deleted_at` and marks the book
not-rebuildable, which `ON DELETE SET NULL` does not do, so that rule stays application code plus
the test §3 asked for. Per-table `GRANT`s let the deletion ledger be readable by a role with no
privilege on the book tables, which **narrows** Question 12 rather than answering it: it removes
the need for a second database and leaves open whether the ledger should live outside the app's
database anyway, so that it outlives a restore of it. The grant isolates only while no consumer
holds project-level `roles/cloudsql.admin`, which can reset the superuser password — an S1 IAM
requirement, not a schema one *(verify)*. And credentials stay with a provider whose job is to hash
and hold them, so no password hash enters our schema.

**Cost.** An instance that bills while idle. Google's own pricing page prints the shared-core
tier as a line item: **`db-f1-micro` at $0.0105 an hour**, which is about **$7.70 a month** at
730 hours, under a table headed *Instance pricing* whose footnote is also where the **no SLA**
comes from — *"Shared CPU machine types (db-f1-micro and db-g1-small) are not covered by the
Cloud SQL SLA"* (<https://cloud.google.com/sql/pricing>, read 2026-12-06). Two caveats worth
keeping: the table sits under a region selector and prints no region beside the figure, so read
it as the selector's first region (Iowa, `us-central1`) rather than as a quote for ours; and it
it sits under the heading *MySQL and PostgreSQL pricing*, which is what makes it a quote for
PostgreSQL — SQL Server is priced in its own section further down. `db-g1-small` is $0.035 an
hour on the same table. <https://www.bytebase.com/dbcost/cloudsql/instance/db-f1-micro/> (table dated
2026-11-02, read 2026-12-06) says about $8 a month, which corroborates it from a second
source. **Storage, backups, IOPS and egress
are billed on top** — the page lists them as separate charges and prices used backup storage at
$0.000109589 per GiB-hour — so **$7.70 is the floor**, not the bill; re-price it against the
team's credits before anyone runs `apply`. Firestore at this volume is effectively
free. Section 3's argument is not wrong here; it is outweighed.

Three further costs, written down so they are not discovered later:

- **Connections.** Section 3's second objection to Cloud SQL was "a connection pool in front of
  Cloud Run's scale-to-zero", and this decision does not dissolve it: a shared-core instance has a
  low connection cap, and Cloud Run scaling out is the ordinary way to exhaust it. S-db13 owns the
  answer — the Cloud SQL Python Connector, an Auth Proxy sidecar, or a capped `max_instances` —
  and it is not optional.
- **Dependencies.** `sqlalchemy`, `alembic` and a `psycopg` are three additions to
  `pyproject.toml`, and the local instance needs Docker. The Node toolchain is counted against
  Firestore above, so these are counted here.
- **Two systems instead of one**, so the provider's user record and our `parents` row can drift
  and need a create-on-first-request path and a reconcile.

And the Firestore-shaped parts of the brief have to be re-read as tables.

## Decision

Decided by the product owner on 2026-12-06, and `status: accepted` because of it —
`docs/adrs/AGENTS.md` says what that status means and when `draft` is the right one instead.

1. **The app's operational data lives in Postgres** — local to each developer for development, one
   Cloud SQL instance for the deployed environment. The parent-owned subtree becomes tables keyed
   on `uid` and `child_id`, as `tools/demo/store.py` already has them.
2. **Schema changes are Alembic migrations**, committed in the same pull request as the code that
   needs them, run in CI against a throwaway database and run on deploy. No schema is created by
   application code at startup.
3. **Google Identity Platform (Firebase Auth) is the sole holder of parent credentials.** No
   password, and no hash of one, appears in our schema. This answers Question 13: yes.
4. **Email verification uses the provider's built-in emailed link**, not a numeric code we issue.
   This answers Question 15, with the owner's agreement that the requirement was email
   verification and never the six digits specifically. `verifications`, its hashing, its attempt
   counter and its resend limiter are deleted rather than ported.
5. **Staff are not parents.** A `staff` table keyed on the same provider UID carries the role.
   `parents` carries no privilege column, so the sign-up path — the most public and least trusted
   endpoint there is — has no write access to the table that grants privilege. Postgres is the
   source of truth, and **every authorization decision reads it**; the provider's custom claim
   is a hint for the UI and nothing else.
   *Note, 2026-12-07 (decision unchanged):* `docs/plans/app-database.md` now mints no claim at
   all, because the session is this product's own cookie and the admin check reads `staff`
   on each request. Where the connection question (S-db13) is left open above, the plan has
   since decided it: the Cloud SQL Python Connector with IAM database authentication, a capped
   `max_instances` and a small pool.

   **Withdrawing a role cannot be left to the provider**, which is why the claim is only a
   hint. Firebase's own pages, read 2026-12-06: setting a claim revokes nothing — *"The new
   custom claims will propagate to the user's ID token the next time a new one is issued"*;
   *"Firebase ID tokens are short lived and last for an hour"*; `revokeRefreshTokens` is a
   separate call against refresh tokens; and even after it, *"the additional `checkRevoked`
   boolean flag has to be passed to `verifyIdToken`"* or the outstanding token still passes.
   Anything that waits for the provider therefore leaves a withdrawn staff role live for up
   to an hour.
   (<https://firebase.google.com/docs/auth/admin/custom-claims>,
   <https://firebase.google.com/docs/auth/admin/manage-sessions>.)

   Authorizing off `staff` on every request closes the window without depending on any of
   that, which is what "Postgres is the source of truth" was supposed to mean. S-db14 needs a
   **second** test for it: a role withdrawn in Postgres is refused on the next request, with
   the provider's token unchanged. Not a replacement for the one it already has — "the staff
   role cannot read a child row" is the only proof of the separate rule below, that the admin
   pages never read children, drawings or books. A role can be revoked correctly on the next
   request and still read a child row for as long as it is valid; the two tests fail for
   different reasons and neither covers the other.
6. **There is no second GCP project.** "Dev" is a developer's own machine; "prod" is the single
   deployed environment `mvp-cloud-deploy` S1 provisions, which that plan deliberately does not
   pair with a staging project. **One** Cloud SQL instance, in the shared project, for the deployed
   environment; development is local Postgres and no instance, so the cost above is paid once and
   not twice. Identity Platform holds one set of credentials for the deployed environment and one
   for development, both in the shared project — whether development is a separate GCIP **tenant**
   (multi-tenancy is a billed feature and is not in the cost above) or simply a second set of test
   users is **for S-db4 to settle, and this ADR names no default** *(verify)*. Naming one would
   decide it: the cheaper answer puts seeded test families in the same Identity Platform pool as
   real parents' credentials, which is a privacy question wearing a billing question's clothes.
   S-db4 weighs the tenant's cost against that. The development
   credentials are shared by the team, because what needs per-developer isolation is the data, not
   the credentials — and that is what removes the emulator, and with it the Node dependency.

## Consequences

**Easier.** A developer gets a working, seeded database with one command, no new toolchain and no
cloud account for the *data*. Signing in still needs the shared development credentials, so the
cloud dependency is moved rather than removed — the offline alternative is the Auth emulator,
which puts Node back, and that trade is why it was not taken. Deleting a child becomes `ON DELETE CASCADE` inside a transaction instead of a walk
that can stop halfway — though the brief's ordering still matters for the bucket objects, which no
constraint reaches. The ledger's isolation is a `GRANT` rather than a second database. The demo
harness and the product converge on one schema instead of diverging from two.

**Harder.** The deployed instance bills whether or not anyone uses it, which is a new standing cost
on a credit budget. Two systems must be kept in step: a provider user with no `parents` row, or a
`parents` row whose provider user was deleted, are both reachable states and need a reconcile path.
The verification email comes from `noreply@<project>.firebaseapp.com` and lands on a Google-hosted
page unless someone configures a sender domain and a custom action handler — a trust question for a
product aimed at parents, not a technical one.

**What others must now do.**

- Never add a column holding a **parent sign-in credential**, in any table, in any environment.
  The demo's `password_hash` is deleted when Identity Platform lands, not kept "just for local".
  The one deliberate exception is the **parent gate's PIN hash** (`gates.pin_hash`; brief §1 and
  §7). It is not a sign-in credential and the provider has nothing that fits it — §7 works out why
  the ID token's `auth_time` cannot carry a PIN — so it stays ours, hashed, in its own table,
  never on the `parents` row, with the server-side backoff and lockout §7 specifies.
- Never grant the role behind the admin pages any read on children, drawings or books. Model health
  and app tracking are aggregate-only. Creating test families in development is done by signing in
  as a seeded parent or by running the seed script — not by an endpoint that would then exist in
  the deployed build.
- Ship every new table or column as a migration in the same pull request. A schema that only exists
  because someone ran something by hand is not reproducible for the next person.
- Read §5's **ordering rule** as it stands — ledger first, then the mark, then the bucket objects,
  so a half-finished deletion is still correct — but read its step 4 and its retention table as
  store-specific and now wrong. Step 4 is one cascading `DELETE` in a transaction, not a Firestore
  walk. The recovery window comes from Cloud SQL's automated backups and PITR, not Firestore's,
  and that is not cosmetic: §5 says the deletion promise has to name the window, so the number in
  a sentence parents will read now comes off a different product. The ledger write and the GCS
  deletes stay **outside** the cascade's transaction, so the surviving failure modes are a ledger
  entry for a row that was not deleted (harmless) and a committed cascade with objects still in
  the bucket (what the orphan sweeper is for).
- Read §2 the same way. The bytes still live in GCS and that does not change, but its placement
  reasons are Firestore's: the 1 MiB document limit it cites for embeddings and keypoints does not
  exist here, so that row needs its own reason or a different home, and its CMEK note is written
  per Firestore edition.
- Re-word `tools/demo/store.py`'s module docstring when this merges. It opens by saying the brief
  "designs the real thing on Firestore" and calls `password_hash` "the first thing to delete when
  Auth arrives"; the first becomes false here and the second should cite this ADR. That is a
  change to #101, not to this PR.
