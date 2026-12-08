# Every resource in this directory already exists: it was made by hand before this Terraform did.
# These blocks adopt each one into the state on the first `apply`, so that apply creates nothing.
#
# The first plan must read "N to import, 0 to add, 0 to change, 0 to destroy" (README.md). Keep
# this file after the apply: an import block whose resource is already in the state does nothing,
# and tests/infra/test_terraform.py requires one per resource, so a resource added later without
# one (one Terraform would create) fails the tests until someone decides that on purpose.

locals {
  project_path = "projects/${var.project_id}"
}

# APIs

import {
  for_each = local.services
  to       = google_project_service.enabled[each.key]
  id       = "${var.project_id}/${each.key}"
}

# Storage

import {
  to = google_storage_bucket.data
  id = "young-illustrators-primer-data"
}

import {
  to = google_storage_bucket.models
  id = "yip-models"
}

import {
  to = google_storage_bucket.mlflow_artifacts
  id = "yip-mlflow-artifacts"
}

import {
  to = google_storage_bucket.user_content
  id = "yip-user-content"
}

# Service accounts and their grants

import {
  for_each = local.service_accounts
  to       = google_service_account.sa[each.key]
  id       = "${local.project_path}/serviceAccounts/${each.key}@${local.sa_domain}"
}

import {
  for_each = local.project_grants
  to       = google_project_iam_member.sa[each.key]
  id       = "${var.project_id} ${each.value.role} serviceAccount:${each.value.account}@${local.sa_domain}"
}

import {
  for_each = local.bucket_grants
  to       = google_storage_bucket_iam_member.sa[each.key]
  id = join(" ", compact([
    "b/${local.buckets[each.value.bucket]}",
    each.value.role,
    "serviceAccount:${each.value.account}@${local.sa_domain}",
    try(each.value.condition.title, ""),
  ]))
}

import {
  for_each = local.sa_grants
  to       = google_service_account_iam_member.sa[each.key]
  id       = "${local.project_path}/serviceAccounts/${each.value.target}@${local.sa_domain} ${each.value.role} ${each.value.member}"
}

import {
  to = google_service_account_iam_member.compute_default_for_asr_deployer
  id = "${local.project_path}/serviceAccounts/${local.project_number}-compute@developer.gserviceaccount.com roles/iam.serviceAccountUser serviceAccount:yip-asr-deployer@${local.sa_domain}"
}

# Artifact Registry, Secret Manager, Cloud Tasks

import {
  to = google_artifact_registry_repository.yip
  id = "${local.project_path}/locations/${var.region}/repositories/yip"
}

import {
  for_each = toset(["yip-api-deployer", "yip-asr-deployer", "yip-story-build"])
  to       = google_artifact_registry_repository_iam_member.writer[each.key]
  id       = "${local.project_path}/locations/${var.region}/repositories/yip roles/artifactregistry.writer serviceAccount:${each.key}@${local.sa_domain}"
}

import {
  to = google_secret_manager_secret.identity_api_key
  id = "${local.project_path}/secrets/primer-identity-api-key"
}

import {
  to = google_secret_manager_secret_iam_member.identity_key_for_api
  id = "${local.project_path}/secrets/primer-identity-api-key roles/secretmanager.secretAccessor serviceAccount:yip-api@${local.sa_domain}"
}

import {
  to = google_cloud_tasks_queue.books
  id = "${local.project_path}/locations/${var.region}/queues/yip-books"
}

import {
  to = google_cloud_tasks_queue_iam_member.enqueuer
  id = "${local.project_path}/locations/${var.region}/queues/yip-books roles/cloudtasks.enqueuer serviceAccount:yip-api@${local.sa_domain}"
}

# Cloud SQL

import {
  to = google_sql_database_instance.app
  id = "${local.project_path}/instances/yip-db"
}

import {
  to = google_sql_database.primer
  id = "${local.project_path}/instances/yip-db/databases/primer"
}

import {
  for_each = toset(["yip-api", "yip-migrate"])
  to       = google_sql_user.iam[each.key]
  id       = "${var.project_id}/yip-db/${each.key}@${var.project_id}.iam"
}

# Workload Identity Federation

import {
  to = google_iam_workload_identity_pool.github
  id = "${local.project_path}/locations/global/workloadIdentityPools/github"
}

import {
  to = google_iam_workload_identity_pool_provider.github_repo
  id = "${local.project_path}/locations/global/workloadIdentityPools/github/providers/github-repo"
}

# MLflow

import {
  to = google_compute_instance.mlflow
  id = "${local.project_path}/zones/${var.region}-a/instances/mlflow"
}

import {
  to = google_compute_firewall.allow_iap_mlflow
  id = "${local.project_path}/global/firewalls/allow-iap-mlflow"
}

import {
  to = google_compute_firewall.deny_non_iap_mlflow
  id = "${local.project_path}/global/firewalls/deny-non-iap-mlflow"
}

# Budget (the ID is the budget's, from `gcloud billing budgets list`)

import {
  to = google_billing_budget.credits
  id = "billingAccounts/${var.billing_account}/budgets/3d98d631-3898-4f72-b19d-b8656e6d716c"
}
