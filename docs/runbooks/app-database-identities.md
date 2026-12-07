---
title: Create the app database's two identities and set their privileges
type: runbook
created: 2026-12-07
status: active
author: rishiparekh
tags: [serving, persistence, postgres, iam, security]
related: [app-database, mvp-cloud-deploy, where-secrets-live, app-store-postgres-and-identity-platform]
---

# Create the app database's two identities and set their privileges

## When to use it

Once per environment, after the Cloud SQL instance exists and before anything connects to it. Also
when a reviewer or a new teammate asks what was actually done to the live database by hand, since
that is a question no code answers.

It covers **only what a migration cannot do**: creating identities, and the one-time privilege
split that a migration cannot perform on itself. The default privileges that govern every *future*
table belong to the grants migration (`app-database`, 2026-12-07), not here. If you find yourself
running `ALTER DEFAULT PRIVILEGES` from this runbook, something has gone wrong.

## Before you start

- `gcloud` authenticated as a project owner, and the instance from `app-database`'s Verified facts.
- The `postgres` password from the owner's password manager. **Person-only**: `where-secrets-live`
  says no machine reads it, and every `psql` step below runs as `postgres`, so none of this can be
  automated into a deploy without breaking that ADR.
- The environment's two service-account names. For the shared project these are `yip-api` and
  `yip-migrate`; the database-user form drops the `.gserviceaccount.com` suffix, which is correct
  and not a typo.

```bash
export PROJECT=young-illustrators-primer
export INSTANCE=yip-db
export API=yip-api@${PROJECT}.iam
export MIGRATE=yip-migrate@${PROJECT}.iam
```

## Steps

### 1. Create the migration identity

```bash
gcloud iam service-accounts create yip-migrate \
  --display-name="Runs the database migrations" --project=$PROJECT
gcloud projects add-iam-policy-binding $PROJECT \
  --member="serviceAccount:yip-migrate@${PROJECT}.iam.gserviceaccount.com" \
  --role="roles/cloudsql.instanceUser"
gcloud projects add-iam-policy-binding $PROJECT \
  --member="serviceAccount:yip-migrate@${PROJECT}.iam.gserviceaccount.com" \
  --role="roles/cloudsql.client"
```

### 2. Give it a database user

The two IAM roles let the account reach the instance; they do not make it a Postgres role. Without
this step the connection fails at authentication time, which reads like a credentials problem.

```bash
gcloud sql users create $MIGRATE --instance=$INSTANCE \
  --type=cloud_iam_service_account --project=$PROJECT
```

### 3. Split the privileges

Connect as `postgres` and switch to the application database:

```bash
gcloud sql connect $INSTANCE --user=postgres --project=$PROJECT
```

```sql
\c primer
```

Run the whole block in one sitting. The first two statements take privileges away and the rest put
the right ones back; stopping in between leaves `yip-api` unable to connect.

```sql
REVOKE ALL ON DATABASE primer FROM "yip-api@young-illustrators-primer.iam";
REVOKE ALL ON SCHEMA public FROM "yip-api@young-illustrators-primer.iam";

GRANT CONNECT ON DATABASE primer TO "yip-migrate@young-illustrators-primer.iam";
GRANT CREATE ON DATABASE primer TO "yip-migrate@young-illustrators-primer.iam";
GRANT USAGE, CREATE ON SCHEMA public TO "yip-migrate@young-illustrators-primer.iam";

GRANT CONNECT ON DATABASE primer TO "yip-api@young-illustrators-primer.iam";
GRANT USAGE ON SCHEMA public TO "yip-api@young-illustrators-primer.iam";
```

Three things that are easy to get wrong here:

- **The database-level `REVOKE` matters on its own.** `ALL` on a *database* includes `CREATE`,
  which is the privilege to add a schema. Revoking only `ON SCHEMA public` leaves `yip-api` able
  to create a schema of its own and own everything in it.
- **`yip-api` keeps `USAGE` on the schema.** Without it, it cannot see a table even when it has
  been granted rights on that table.
- **`CREATE` on the schema is not implied in PostgreSQL 15 and later**, which removed it from
  `PUBLIC`. `yip-migrate` is granted it explicitly above. Check the instance's major version if a
  migration later fails with "permission denied for schema public".

No table grants appear here. There are no tables yet, and the grants migration gives `yip-api`
its rights on every table it creates.

### 4. Check that the separation is real

An IAM identity that can impersonate another *is* that other identity. If `yip-api` holds
`roles/iam.serviceAccountUser` or `roles/iam.serviceAccountTokenCreator` on `yip-migrate`, the
whole split is decoration:

```bash
gcloud iam service-accounts get-iam-policy \
  yip-migrate@${PROJECT}.iam.gserviceaccount.com --project=$PROJECT
```

`yip-api` must not appear. Neither role is granted today; this check exists because the failure is
silent and nothing else would catch it.

### 5. Record what you did

Add a dated line to `app-database`'s Verified facts saying the split is applied, and remove the
"the plan is ahead of the database" entry that says it is not. A runbook that is run and not
recorded leaves the next reader unable to tell this page from a proposal.

## If it goes wrong

- **"must be member of role"** — you are running `ALTER DEFAULT PRIVILEGES FOR ROLE`. That belongs
  to the migration, which runs as `yip-migrate` and therefore needs no membership. Stop.
- **`yip-api` cannot connect after step 3** — the block was interrupted between the revokes and
  the grants. Re-run it from the top; it is idempotent.
- **A migration fails with "permission denied for schema public"** — step 3's `GRANT USAGE, CREATE
  ON SCHEMA public` was skipped, or the instance is PostgreSQL 15 or later and something assumed
  the old default.

## What this does not do

`yip-api` keeps `SELECT, INSERT, UPDATE, DELETE`. It can still empty a table with one unqualified
statement. This runbook removes `DROP`, `TRUNCATE` and `ALTER` from the request-serving identity —
schema loss, not row loss. Row loss is the business of backups and of review.
