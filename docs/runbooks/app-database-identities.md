---
title: Create the app database's two identities and split their privileges
type: runbook
created: 2026-12-07
updated: 2026-12-07
status: active
author: rishiparekh
tags: [serving, persistence, postgres, iam, security]
related: [app-database, mvp-cloud-deploy, where-secrets-live, app-store-postgres-and-identity-platform]
---

# Create the app database's two identities and split their privileges

## When to use it

Once per environment, after the Cloud SQL instance exists and before anything connects to it. Also
when someone asks what was done to the live database by hand, which is a question no code answers.

It covers **only what a migration cannot do**: creating identities, and the one-time privilege
split that a migration cannot perform on itself. The default privileges that govern every *future*
table belong to the grants migration (`app-database` S7), not here. If you find yourself running
`ALTER DEFAULT PRIVILEGES` from this page, stop — you are in the wrong document.

**Every step below is person-only.** They all run as `postgres`, or as a project owner, and
`where-secrets-live` keeps that password out of every machine's reach. An agent may prepare these
commands; a person runs them with the `!` prefix.

## Before you start

- `gcloud` authenticated as a project owner.
- The `postgres` password, from the owner's password manager.
- A local `psql`, and an instance reachable from where you are sitting. `gcloud sql connect` adds
  your current IP to the instance's authorized networks and then connects **over the public IP**;
  an instance with no public IP, or a machine with no `psql` on its `PATH`, needs Cloud Shell or
  the Auth Proxy instead. This is the step that most often fails first.

```bash
export PROJECT=young-illustrators-primer      # the environment you are setting up
export INSTANCE=yip-db
export DB=primer
export API="yip-api@${PROJECT}.iam"           # the database-user form: no .gserviceaccount.com
export MIGRATE="yip-migrate@${PROJECT}.iam"
```

### Check the server version first

Step 3 differs by major version, so read it rather than assume it:

```bash
gcloud sql instances describe $INSTANCE --project=$PROJECT --format="value(databaseVersion)"
```

**Expected:** `POSTGRES_16`, matching `infra/app/docker-compose.yml`. On **14 or earlier**, step 3
has an extra statement, marked below; on 15 and later it is harmless but unnecessary.

## Steps

### 1. Create the migration identity — person-only

`app-database` Q9 and `mvp-cloud-deploy` S1 both expect this account to exist by hand and to be
**imported** by Terraform afterwards. Creating it in both places is a collision, so if S1 has
already run, skip to step 3.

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

**Expected:** `Created service account [yip-migrate]`, then two `Updated IAM policy for project`
lines. Confirm with:

```bash
gcloud projects get-iam-policy $PROJECT --flatten="bindings[].members" \
  --filter="bindings.members:yip-migrate@${PROJECT}.iam.gserviceaccount.com" \
  --format="value(bindings.role)"
```

**Expected:** exactly `roles/cloudsql.client` and `roles/cloudsql.instanceUser`.

**To undo:** `gcloud projects remove-iam-policy-binding` for each role, then
`gcloud iam service-accounts delete`. A deleted service account's name is reserved for 30 days.

### 2. Give it a database user — person-only

The IAM roles let the account reach the instance; they do not make it a Postgres role. Without
this, the connection fails at authentication, which reads like a credentials problem.

```bash
gcloud sql users create $MIGRATE --instance=$INSTANCE \
  --type=cloud_iam_service_account --project=$PROJECT
```

**Expected:** `Creating Cloud SQL user...done.` Confirm:

```bash
gcloud sql users list --instance=$INSTANCE --project=$PROJECT \
  --format="table(name,type)"
```

**Expected:** both `yip-api@…` and `yip-migrate@…` with type `CLOUD_IAM_SERVICE_ACCOUNT`.

**To undo:** `gcloud sql users delete $MIGRATE --instance=$INSTANCE`. Objects the role owns block
the delete, which is the behaviour you want.

### 3. Split the privileges — person-only

Connect as `postgres` and switch to the application database:

```bash
gcloud sql connect $INSTANCE --user=postgres --project=$PROJECT
```

```sql
\c primer
```

First, find out who owns what. **Ownership survives every `REVOKE` below**, so an owner keeps the
rights this step is trying to remove:

```sql
SELECT datdba::regrole AS db_owner FROM pg_database WHERE datname = 'primer';
SELECT nspowner::regrole AS schema_owner FROM pg_namespace WHERE nspname = 'public';
```

**Expected:** neither resolves to `yip-api@…`. Do not expect two literal names: on PostgreSQL 15
and later the `public` schema is owned by **`pg_database_owner`**, a predefined role that resolves
to whichever role owns the current database, and the database itself is typically
`cloudsqlsuperuser` on Cloud SQL. A run on 2026-12-07 returned exactly that pair, and an earlier
version of this page would have had the reader treat a correct result as a mismatch. **The stop
condition is "it resolves to `yip-api`"**, not "it is not one of these two names". If it does,
stop: the revokes below will not constrain an owner, and ownership has to be reassigned first with
`ALTER DATABASE … OWNER TO` / `ALTER SCHEMA … OWNER TO`.

**Ownership is not the only way rights survive a revoke.** A role that is a *member* of
`cloudsqlsuperuser`, of `pg_database_owner`, or of any role holding privileges here inherits them,
and step 3 revokes nothing from a group. Check membership too:

```sql
SELECT r.rolname FROM pg_auth_members m
  JOIN pg_roles r ON r.oid = m.roleid
  JOIN pg_roles u ON u.oid = m.member
 WHERE u.rolname = 'yip-api@young-illustrators-primer.iam';
```

**Expected:** no rows, or `cloudsqliamuser` alone — the group every Cloud SQL IAM user belongs to.
Anything else is a path around the whole split, and the revokes below will not close it.

Then run the block. It is idempotent, so a re-run is safe.

```sql
REVOKE ALL ON DATABASE primer FROM "yip-api@young-illustrators-primer.iam";
REVOKE ALL ON SCHEMA public FROM "yip-api@young-illustrators-primer.iam";

-- PostgreSQL 14 and earlier ONLY: PUBLIC holds CREATE on schema public there, and `yip-api`
-- inherits it however much you revoke from the role itself. Harmless to run on 15+.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

GRANT CONNECT ON DATABASE primer TO "yip-migrate@young-illustrators-primer.iam";
GRANT USAGE, CREATE ON SCHEMA public TO "yip-migrate@young-illustrators-primer.iam";

GRANT CONNECT ON DATABASE primer TO "yip-api@young-illustrators-primer.iam";
GRANT USAGE ON SCHEMA public TO "yip-api@young-illustrators-primer.iam";
```

What is deliberately **not** here:

- **No `GRANT CREATE ON DATABASE`.** `CREATE` on a database is the right to add a *schema*; Alembic
  creates tables, which needs `CREATE` on the schema only. Granting it would hand `yip-migrate`
  more than its job needs.
- **No table grants.** There are no tables yet, and `app-database` S7's migration grants
  `yip-api` its rights on every table it creates. Note that a blanket
  `GRANT … ON ALL TABLES IN SCHEMA public` would include `alembic_version`, which the DML role has
  no business writing.

**Expected**, checked by asking Postgres rather than by reading the output above:

```sql
SELECT has_database_privilege('yip-api@young-illustrators-primer.iam', 'primer', 'CREATE') AS api_can_create_schema,
       has_schema_privilege('yip-api@young-illustrators-primer.iam', 'public', 'USAGE') AS api_usage,
       has_schema_privilege('yip-api@young-illustrators-primer.iam', 'public', 'CREATE') AS api_create,
       has_schema_privilege('yip-migrate@young-illustrators-primer.iam', 'public', 'CREATE') AS migrate_create;
```

**Expected:** `f`, `t`, `f`, `t`. The second column is the one people get wrong: `yip-api` **must**
keep `USAGE`, or it cannot see a table it has rights on.

**To undo:** there is no rollback for a revoke — re-grant explicitly
(`GRANT ALL ON DATABASE primer TO "yip-api@…"; GRANT ALL ON SCHEMA public TO "yip-api@…";`), which
restores the pre-split arrangement. Write down that you did, because the plan will then be wrong
again.

> A note on an earlier version of this page, kept because it is a trap: it claimed that stopping
> between the revokes and the grants leaves `yip-api` unable to connect, and that it would lose
> schema access. Both are probably false — `PUBLIC` holds `CONNECT` on a database and `USAGE` on
> `public` by default, and a role inherits those. Check with the query above rather than trusting
> either claim; if `datacl` has been tightened, the original warning becomes true again.

### 4. Check that the separation is real — person-only

An identity that can impersonate another **is** that other identity, so this is not optional
hardening. Impersonation can be granted on the service account *or* at the project level, and the
two listings do not overlap:

```bash
gcloud iam service-accounts get-iam-policy \
  yip-migrate@${PROJECT}.iam.gserviceaccount.com --project=$PROJECT

gcloud projects get-iam-policy $PROJECT --flatten="bindings[].members" \
  --filter="bindings.members:yip-api@${PROJECT}.iam.gserviceaccount.com" \
  --format="value(bindings.role)"
```

**Expected:** `yip-api` appears nowhere in the first, and the second lists neither
`roles/iam.serviceAccountUser` nor `roles/iam.serviceAccountTokenCreator`.

**To undo:** nothing to undo — this step only reads.

### 5. Record what is now true

`app-database`'s Verified facts carries a "the plan is ahead of the database" entry. **Replace it
with a dated note of exactly what this runbook applied** — the identities and the one-time split —
and say that the default privileges are still pending, because they arrive with S7's migration and
not with this page. Claiming "the split is applied" would overclaim: until S7 runs, no table has
been granted to anybody.

`mvp-cloud-deploy` S1 cites that entry by name, so update the citation if you rename it.

## If something goes wrong

- **`gcloud sql connect` hangs or cannot find `psql`** — see *Before you start*: it needs a public
  IP, your IP authorized, and a local client. Cloud Shell avoids all three.
- **"must be member of role"** — you are running `ALTER DEFAULT PRIVILEGES FOR ROLE`. That belongs
  to S7's migration, which runs as `yip-migrate` and needs no membership. Stop.
- **A migration fails with "permission denied for schema public"** — step 3's
  `GRANT USAGE, CREATE ON SCHEMA public` was skipped, or the migration is not connecting as
  `yip-migrate`.
- **A request fails on a table that exists** — the S7 migration has not run, or it ran with
  `PRIMER_DML_ROLE` unset. S7's migration refuses to run silently, so check its output rather than
  assuming it was a no-op.

## What this does not do

`yip-api` keeps `SELECT, INSERT, UPDATE, DELETE`. It can still empty a table with one unqualified
statement. This split removes `DROP`, `TRUNCATE` and `ALTER` from the request-serving identity —
schema loss, not row loss. Row loss is the business of backups and of review.
