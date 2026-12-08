# infra/: the shared project in Terraform

The `*.tf` files here describe the hand-made resources of the team's shared GCP project,
`young-illustrators-primer` (mvp-cloud-deploy S1, Jira KAN-165). The folders beside them
(`airflow/`, `illustration/`, `mlflow/`, …) are images and service definitions, not Terraform.

Everything here already existed before the Terraform did. It was made in the console, with
`gcloud`, or by the bootstrap scripts and runbooks. So `imports.tf` adopts each resource rather
than creating it, and the first apply creates, changes and destroys nothing.

**Who runs what.** Agents and CI only `fmt`, `validate` and `plan`. CI's `terraform` job runs fmt
and validate, with no credentials. A person runs `apply`: S1 is person-only for apply.

## What is managed

| File | Resources |
|---|---|
| `services.tf` | the 19 APIs the code and deploys call. `disable_on_destroy = false`, so removing one never switches it off |
| `storage.tf` | buckets `young-illustrators-primer-data`, `yip-models`, `yip-mlflow-artifacts`, `yip-user-content`, with their lifecycle and soft-delete rules |
| `service_accounts.tf` | the 16 service accounts the team made |
| `iam.tf` | every grant those accounts hold on the project, the buckets and each other |
| `registry_secrets_tasks.tf` | Artifact Registry `yip`, secret `primer-identity-api-key` (the secret, not its value), Cloud Tasks queue `yip-books` |
| `database.tf` | Cloud SQL `yip-db`, database `primer`, and the IAM database users for `yip-api` and `yip-migrate` |
| `workload_identity.tf` | the `github` pool and its `github-repo` provider |
| `mlflow.tf` | the `mlflow` VM and its two IAP firewall rules |
| `budget.tf` | "Primer credits budget" |

`prevent_destroy` is set on everything that cannot be made again with its contents: the buckets,
the database instance, the VM (its disk holds MLflow's Postgres), the service accounts and the
secret. Any plan that would destroy or replace one of them fails instead.

**Grants are additive only.** Every grant is an `*_iam_member`, which adds one member to one role
and leaves the rest of the policy alone. The authoritative `*_iam_policy` and `*_iam_binding`
resources are never used: they would remove every grant not written here, and the people's own
grants are not written here.

**yip-api cannot become yip-migrate.** `yip-migrate` holds DDL, and anything that can act as it
holds DDL too. So nothing is granted `roles/iam.serviceAccountUser` or
`roles/iam.serviceAccountTokenCreator` on `yip-migrate`, and neither role is granted project-wide.
`tests/infra/test_terraform.py` fails if either changes.

## Left out, on purpose

- **People.** This repository is public, so no member's email is written here. People's roles
  (project owner, `serviceAccountUser` on a worker account) are granted by hand, and the additive
  grants above leave them alone.
- **Google's own accounts and resources.** The Compute Engine default service account, the
  Firebase agent, the Cloud Build buckets, the default network and its default firewall rules.
  One grant on the Compute Engine default account is managed (`iam.tf`).
- **What the deploy scripts own.** The Cloud Run services and their IAM, Cloud Monitoring alert
  policies, and the illustration Cloud Build trigger. Managing them here too would mean two
  owners for one thing.
- **Values.** Secret versions and the `postgres` user's password. A value written in Terraform
  sits in plain text in its state (`docs/adrs/where-secrets-live.md`).
- **The `postgres` user and database** that every Cloud SQL instance comes with.
- **The other ~50 enabled APIs.** The console switched them on as dependencies of the 19 above.
- **Identity Platform's settings.** They were set in the console (`app-database`, 2026-12-07).
- **`yip-app-postgres-root`.** This secret is named for the `yip-app` instance that was made and
  deleted on 2026-12-07; the instance is not imported either. If the secret is a leftover, a
  person deletes it by hand.

## Plan, read-only

The billing account is not in the repository, so the budget reads it from
`TF_VAR_billing_account`. A `plan` writes no state: with no backend block, a plan's imports exist
only in that plan.

```bash
export TF_VAR_billing_account=$(gcloud billing projects describe young-illustrators-primer \
  --format='value(billingAccountName)' | sed 's#^billingAccounts/##')
export GOOGLE_OAUTH_ACCESS_TOKEN=$(gcloud auth print-access-token)   # or ADC: gcloud auth application-default login
terraform -chdir=infra init
terraform -chdir=infra plan
```

The plan must end with **`Plan: 103 to import, 0 to add, 0 to change, 0 to destroy.`** That was
the result on 2026-12-08, against the live project. Anything else means the project and these
files have drifted apart. Read the diff and fix the files to match the project; changing the
project to match the files is a separate decision.

## Before the first apply (a person's decisions)

1. **Where the state lives.** There is no `backend` block yet, so an apply now keeps the state on
   the applier's machine, where nobody else can see it. The usual choice is a `gcs` backend in a
   versioned bucket of its own. State holds every resource's attributes, so the bucket needs to be
   readable only by the people who apply.
2. **Apply** the plan above, once it shows only imports. Keep `imports.tf` afterwards: an import
   block whose resource is already in the state does nothing, and the tests require one for every
   resource, so a new resource that Terraform would create is a decision someone makes on purpose.
3. **From then on, change these resources here.** If a setting written here is changed with
   `gcloud`, the next plan offers to put it back. A grant written here and removed by hand is
   offered back too. A new grant made by hand, by a runbook or by a bootstrap script (for example
   `infra/illustration/bootstrap-runtime.sh`) is invisible to Terraform, because the grants are
   additive.

## How it differs from the S1 plan

The plan's S1 text (`docs/plans/mvp-cloud-deploy.md`) describes a target. This is what exists:

- **The budget** alerts at 50%, 75% and 100% (the plan says 50/90/100). It emails the billing
  account's admins, which is the default when no notifications rule is set; there is no list of
  addresses.
- **No Pub/Sub topics exist.** yip-api's queue is the Cloud Tasks queue `yip-books`.
- **No per-member compute projects** are here. Each member's own project is theirs, not the
  shared project's.
- **The data bucket's labels** (`project`, `purpose`) are not written in `storage.tf`. The
  provider would plan an update to set them to the values they already have.
