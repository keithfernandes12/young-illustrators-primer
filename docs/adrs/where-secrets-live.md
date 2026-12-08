---
title: Secret Manager for what machines read, a password manager for what people type
type: adr
created: 2026-12-07
status: accepted
author: rishiparekh
jira: [KAN-51, KAN-68]
tags: [security, secrets, iam, serving, deployment]
related: [app-store-postgres-and-identity-platform, app-database, mvp-cloud-deploy]
---

# Secret Manager for what machines read, a password manager for what people type

## Context

This project is about to hold its first real credentials. Until 2026-12-06 it held none: the
models are public weights, the buckets are reached with a developer's own `gcloud` login, and the
one secret in the repository's history is the absence of secrets. From the Identity Platform
tenant onward there are several — an API key the server sends on every identity call, a Postgres
superuser password created at instance creation, and whatever a deployed `yip-api` needs to reach
them.

The repository says almost nothing about where these go. `docs/engineering/review-checklist.md`
forbids a credential in a diff, `.gitignore` excludes `.env`, and that is the whole of it. A rule
that exists only in a conversation is a rule that the next person breaks without knowing it
existed, and the failure here is not recoverable by review: a key in a commit is public from the
moment it is pushed, whatever the repository's visibility, and the fix is rotation rather than
deletion.

The decision is also cheap to take now and expensive to retrofit. Every secret this project will
hold is about to be created for the first time.

## Options considered

**One store for everything (Secret Manager).** Simple to state and simple to audit. The cost is
that a person cannot read a Secret Manager entry at the moment they need it — creating a Cloud SQL
instance asks for a password in a form, and a human-typed value put somewhere only a service
account reads is a value nobody can retrieve when the console asks for it again.

**A password manager for everything.** Fits the human half, fails the machine half: a Cloud Run
service cannot open a password manager, so the value would end up pasted into an environment
variable, which is the outcome this ADR exists to prevent.

**Split by reader, and prefer granting access to passing values.** Two stores, each holding what
only it can serve, and a third rule above both: where a machine can be given an *identity* instead
of a secret, give it the identity. More moving parts to explain; it is the only option that covers
both readers and the only one that makes some secrets stop existing.

## Decision

Split by reader, and prefer IAM to any secret at all.

1. **Secret Manager holds what a machine reads.** The Identity Platform API key is the first
   entry (`primer-identity-api-key`). A service is granted `roles/secretmanager.secretAccessor`
   on the one secret it needs, never on the project.
2. **A password manager holds what a person types.** The Cloud SQL `postgres` password is the
   first of these. No machine reads it, so Secret Manager would be the wrong home: it would add a
   reader nobody wants and still leave the person unable to retrieve it conveniently.
3. **Prefer an IAM grant to a shared value.** Where a service can be given an identity rather than
   a secret, give it the identity. This is not aspirational — it is already the live example:
   `app-database`'s revised decision 2 means `yip-api` authenticates to Postgres as itself through
   IAM database authentication, so **the application holds no database password at all**. A secret
   that does not exist cannot leak, cannot rotate late, and cannot appear in a diff.
4. **`.env` is local only, and never committed.** `.env.example` carries names and warnings, never
   values. This is existing practice; it is written here so it is a rule rather than a habit.
5. **Anything that leaves its boundary is rotated, not reasoned about.** A value pasted into a
   chat, a log, a screenshot, or a commit is burned. Rotate it and move on. Judging whether an
   exposure "probably didn't matter" is not a step in this process.

## Consequences

**Easier.** There is one answer to "where does this go?", and it is decided by who reads the
value rather than by how sensitive it feels. A deployed service's access becomes reviewable: an
IAM binding on a named secret is visible in `terraform plan`, while a value pasted into an
environment variable is visible to nobody.

**Harder.** Two stores mean two places to look, and the rule has to be applied at the moment a
secret is created, which is usually the moment someone is in a hurry. Local development no longer
connects the way Cloud Run does — Cloud Run authenticates as a service account and compose uses a
password — and `src/primer/serving/db.py` is the only module permitted to know the difference.

**What others must now do.**

- Put a new machine-read secret in Secret Manager, and grant the one service that needs it.
- Put a new human-typed secret in a password manager. Do not put it in Secret Manager so that it
  "is all in one place".
- Before adding a secret at all, check whether an IAM grant removes the need for it.
- Never paste a secret into a pull request, an issue, a chat with an agent, or a terminal
  recording. If one is pasted, rotate it.
- Agents: never ask a person to send a secret value, and never read one into a transcript. Ask for
  the secret's *name*, and have the person grant access to it.
