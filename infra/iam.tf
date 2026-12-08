# What each service account may do, copied from the live policies.
#
# Only *_iam_member resources: each adds one grant and leaves the rest of the policy alone. The
# authoritative kinds (*_iam_policy, *_iam_binding) would remove every grant not written here,
# including the people's own, which this public repository does not list. People's access is
# granted by hand (README.md).
#
# Not here: roles on the Cloud Run services and alert policies, which the deploy scripts own.

locals {
  # Project-level roles.
  project_roles = {
    "roles/cloudbuild.builds.editor"          = ["yip-asr-deployer", "yip-story-deployer"]
    "roles/cloudsql.client"                   = ["yip-api", "yip-migrate"]
    "roles/cloudsql.instanceUser"             = ["yip-api", "yip-migrate"]
    "roles/compute.viewer"                    = ["yip-asr-deployer"]
    "roles/iap.tunnelResourceAccessor"        = ["yip-asr-deployer"]
    "roles/logging.logWriter"                 = ["yip-asr-deployer", "yip-story-build", "yip-trainer"]
    "roles/logging.viewer"                    = ["yip-asr-deployer", "yip-story-deployer", "yip-story-monitor"]
    "roles/serviceusage.serviceUsageConsumer" = ["yip-asr-deployer", "yip-story-deployer", "yip-story-monitor"]
  }

  project_grants = merge([
    for role, accounts in local.project_roles : {
      for account in accounts : "${role} ${account}" => { role = role, account = account }
    }
  ]...)

  # Bucket roles. A condition limits the grant to object paths; its title is how GCP tells two
  # conditional grants of the same role apart, so it is part of each grant's import ID.
  bucket_grants_list = [
    { bucket = "data", role = "roles/storage.objectAdmin", account = "primer-pipeline" },
    { bucket = "data", role = "roles/storage.objectViewer", account = "yip-eval-job" },
    { bucket = "data", role = "roles/storage.objectViewer", account = "yip-story-deployer" },
    { bucket = "data", role = "roles/storage.objectViewer", account = "yip-story-monitor" },
    { bucket = "data", role = "roles/storage.objectViewer", account = "yip-trainer" },

    { bucket = "mlflow_artifacts", role = "roles/storage.objectAdmin", account = "mlflow-server" },

    { bucket = "user_content", role = "roles/storage.objectUser", account = "yip-api" },
    { bucket = "user_content", role = "roles/storage.objectViewer", account = "yip-drawing" },

    { bucket = "models", role = "roles/storage.legacyBucketReader", account = "yip-asr" },
    { bucket = "models", role = "roles/storage.legacyBucketReader", account = "yip-illustrate" },
    { bucket = "models", role = "roles/storage.objectViewer", account = "yip-trainer" },
    {
      bucket = "models", role = "roles/storage.objectAdmin", account = "yip-asr-deployer"
      condition = {
        title      = "speech-packages-and-monitoring"
        expression = "resource.name.startsWith(\"projects/_/buckets/yip-models/objects/models/speech/\") || resource.name.startsWith(\"projects/_/buckets/yip-models/objects/monitoring/speech/\")"
      }
    },
    {
      bucket = "models", role = "roles/storage.objectCreator", account = "yip-illustrate"
      condition = {
        title      = "illustration-staging-output"
        expression = "resource.name.startsWith('projects/_/buckets/yip-models/objects/illustration-staging/pages/')"
      }
    },
    {
      bucket = "models", role = "roles/storage.objectUser", account = "yip-story-deployer"
      condition = {
        title      = "story-production-record"
        expression = "resource.name.startsWith('projects/_/buckets/yip-models/objects/models/story/')"
      }
    },
    {
      bucket = "models", role = "roles/storage.objectUser", account = "yip-story-monitor"
      condition = {
        title      = "story-production-record"
        expression = "resource.name.startsWith('projects/_/buckets/yip-models/objects/models/story/')"
      }
    },
    {
      bucket = "models", role = "roles/storage.objectUser", account = "yip-trainer"
      condition = {
        title      = "write-drawing-runs"
        expression = "resource.name.startsWith('projects/_/buckets/yip-models/objects/runs/drawing/')"
      }
    },
    {
      bucket = "models", role = "roles/storage.objectViewer", account = "yip-asr"
      condition = {
        title      = "speech-model-packages"
        expression = "resource.name.startsWith(\"projects/_/buckets/yip-models/objects/models/speech/\")"
      }
    },
    {
      bucket = "models", role = "roles/storage.objectViewer", account = "yip-drawing"
      condition = {
        title      = "drawing-worker-read"
        expression = "resource.name.startsWith(\"projects/_/buckets/yip-models/objects/models/drawing/\") || resource.name.startsWith(\"projects/_/buckets/yip-models/objects/drawing-staging/\")"
      }
    },
    {
      bucket = "models", role = "roles/storage.objectViewer", account = "yip-illustrate"
      condition = {
        title      = "illustration-model-and-synthetic-input"
        expression = "resource.name.startsWith('projects/_/buckets/yip-models/objects/models/illustration/') || resource.name.startsWith('projects/_/buckets/yip-models/objects/illustration-staging/input/')"
      }
    },
  ]

  buckets = {
    data             = google_storage_bucket.data.name
    models           = google_storage_bucket.models.name
    mlflow_artifacts = google_storage_bucket.mlflow_artifacts.name
    user_content     = google_storage_bucket.user_content.name
  }

  bucket_grants = {
    for g in local.bucket_grants_list :
    join(" ", compact([g.bucket, g.role, g.account, try(g.condition.title, "")])) => merge({ condition = null }, g)
  }

  # Who may act as (deploy as, or impersonate) which account. principalSet members are GitHub
  # Actions runs, through the Workload Identity pool in workload_identity.tf.
  #
  # yip-migrate is deliberately absent as a target: it holds DDL, and anything that can act as it
  # holds DDL too (app-database, 2026-12-07). tests/infra/test_terraform.py keeps it that way.
  github_main = "principalSet://iam.googleapis.com/projects/${local.project_number}/locations/global/workloadIdentityPools/github/attribute.ref/refs/heads/main"
  github_repo = "principalSet://iam.googleapis.com/projects/${local.project_number}/locations/global/workloadIdentityPools/github/attribute.repository/${var.github_repository}"

  sa_grants_list = [
    { target = "yip-api", role = "roles/iam.serviceAccountUser", member = "serviceAccount:yip-api-deployer@${local.sa_domain}" },
    { target = "yip-api", role = "roles/iam.serviceAccountUser", member = "serviceAccount:yip-api@${local.sa_domain}" },
    { target = "yip-api-deployer", role = "roles/iam.workloadIdentityUser", member = local.github_main },
    { target = "yip-asr", role = "roles/iam.serviceAccountUser", member = "serviceAccount:yip-asr-deployer@${local.sa_domain}" },
    { target = "yip-asr-deployer", role = "roles/iam.workloadIdentityUser", member = local.github_repo },
    { target = "yip-story", role = "roles/iam.serviceAccountUser", member = "serviceAccount:yip-story-deployer@${local.sa_domain}" },
    { target = "yip-story-build", role = "roles/iam.serviceAccountUser", member = "serviceAccount:yip-story-deployer@${local.sa_domain}" },
    { target = "yip-story-deployer", role = "roles/iam.workloadIdentityUser", member = local.github_main },
    { target = "yip-story-monitor", role = "roles/iam.workloadIdentityUser", member = local.github_main },
  ]

  sa_grants = { for g in local.sa_grants_list : "${g.target} ${g.role} ${g.member}" => g }
}

resource "google_project_iam_member" "sa" {
  for_each = local.project_grants

  project = var.project_id
  role    = each.value.role
  member  = "serviceAccount:${google_service_account.sa[each.value.account].email}"
}

resource "google_storage_bucket_iam_member" "sa" {
  for_each = local.bucket_grants

  bucket = local.buckets[each.value.bucket]
  role   = each.value.role
  member = "serviceAccount:${google_service_account.sa[each.value.account].email}"

  dynamic "condition" {
    for_each = each.value.condition == null ? [] : [each.value.condition]
    content {
      title      = condition.value.title
      expression = condition.value.expression
    }
  }
}

resource "google_service_account_iam_member" "sa" {
  for_each = local.sa_grants

  service_account_id = google_service_account.sa[each.value.target].name
  role               = each.value.role
  member             = each.value.member
}

# A grant on the Compute Engine default account, which Google owns and service_accounts.tf leaves
# out. It is in the live policy; nothing in this repository says which deploy step needs it, so it
# is imported as found and worth a look when someone next touches the yip-asr deploy.
resource "google_service_account_iam_member" "compute_default_for_asr_deployer" {
  service_account_id = "projects/${var.project_id}/serviceAccounts/${local.project_number}-compute@developer.gserviceaccount.com"
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.sa["yip-asr-deployer"].email}"
}
