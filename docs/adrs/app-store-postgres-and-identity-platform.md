---
title: The app store is Postgres; Identity Platform holds the parent credential
type: adr
created: 2026-12-06
status: draft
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

**A working relational implementation already exists.** `tools/demo/store.py` (KAN-164, PR #101) is
this brief's schema as SQL: the brief's field names, the brief's state machines, flat tables with a
`child_id` column standing in for the path segment. It runs the whole product end to end. It was
written as a throwaway, and in doing so it answered the question nobody had asked — whether this
design works relationally. It does.

**The owner has asked for things a document store does not have.** A database per developer,
created and seeded from scratch by a migration, and a deployed database kept separate from it.
Firestore has no DDL. "Migration" there means a backfill script plus a version of the security
rules: not reviewable as a diff, not runnable in CI, not runnable on deploy.

**Local development carries a toolchain cost nobody had priced.** The Firestore emulator and the
Auth emulator are Node CLIs, and the Firestore one also wants a JDK. This repo has no Node
toolchain at all — `app/` is deliberately dependency-free ES modules, tested from pytest — so
choosing Firestore for local development means putting Node on every member's machine and in CI.

What breaks if nothing is decided: two data layers are maintained side by side — the SQL one the
product demonstrates on and the Firestore one it is meant to ship on — for the rest of the project,
with no date at which either is retired.

## Options considered

### A. Firestore for data, Firebase Auth for credentials — the brief's design

**Benefit.** No instance to pay for while the project is idle, which for a course project that sits
unused for days is the strongest single argument and the one section 3 leads with. Every
request-path access is a key-path read into one parent's subtree. A recursive subtree delete.
`mvp-cloud-deploy` S1 already provisions it, so it costs no new infrastructure decision.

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
becomes the product's store. Referential integrity and transactional deletes turn two of section
3's stated costs into constraints. Per-table `GRANT`s let the deletion ledger be readable by a role
with no access to books, which answers Question 12 without a second database. And credentials stay
with a provider whose job is to hash and hold them, so no password hash enters our schema.

**Cost.** An instance that bills while idle: the smallest shared-core Cloud SQL Postgres is roughly
$8–10 a month and carries no SLA, where Firestore at this volume is effectively free *(verify
against current pricing and against the team's credits before `apply`)*. Section 3's argument is
not wrong here; it is outweighed. Two systems instead of one, so the provider's user record and our
`parents` row can drift and need a create-on-first-request path and a reconcile. And the
Firestore-shaped parts of the brief have to be re-read as tables.

## Decision

Decided by the product owner on 2026-12-06.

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
   source of truth; the provider's custom claims are a cache of it, and revoking a role revokes
   refresh tokens rather than waiting for one to expire.
6. **There is no second GCP project.** "Dev" is a developer's own machine; "prod" is the single
   deployed environment `mvp-cloud-deploy` S1 provisions, which that plan deliberately does not
   pair with a staging project. One Cloud SQL instance and one Identity Platform tenant per
   environment, both inside the shared project. The dev tenant is shared by the team, because what
   needs per-developer isolation is the data, not the credentials — a shared dev tenant holds test
   logins and nothing else, and it is what removes the Node dependency entirely.

## Consequences

**Easier.** A developer gets a working, seeded database with one command, no cloud account and no
new toolchain. Deleting a child becomes `ON DELETE CASCADE` inside a transaction instead of a walk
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

- Never add a credential column, in any table, in any environment. The demo's `password_hash` is
  deleted when Identity Platform lands, not kept "just for local".
- Never grant the role behind the admin pages any read on children, drawings or books. Model health
  and app tracking are aggregate-only. Creating test families in development is done by signing in
  as a seeded parent or by running the seed script — not by an endpoint that would then exist in
  the deployed build.
- Ship every new table or column as a migration in the same pull request. A schema that only exists
  because someone ran something by hand is not reproducible for the next person.
- Read sections 2 and 5 of `app-database-and-bookshelf` unchanged: the bytes still live in GCS, and
  the deletion design is unaffected by the store beneath it.
