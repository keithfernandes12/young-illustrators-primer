# Artifact Registry, Secret Manager and Cloud Tasks: the containers and who may use them.

resource "google_artifact_registry_repository" "yip" {
  repository_id = "yip"
  location      = var.region
  format        = "DOCKER"
}

resource "google_artifact_registry_repository_iam_member" "writer" {
  for_each = toset(["yip-api-deployer", "yip-asr-deployer", "yip-story-build"])

  location   = google_artifact_registry_repository.yip.location
  repository = google_artifact_registry_repository.yip.name
  role       = "roles/artifactregistry.writer"
  member     = "serviceAccount:${google_service_account.sa[each.key].email}"
}

# Only the secret itself. Its versions hold the value, and that is never in Terraform: a value
# written here would sit in plain text in the state (where-secrets-live).
#
# Not here: yip-app-postgres-root, named for the yip-app instance that was deleted on 2026-12-07
# (README.md, "Left out").
resource "google_secret_manager_secret" "identity_api_key" {
  secret_id = "primer-identity-api-key"

  replication {
    auto {}
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_secret_manager_secret_iam_member" "identity_key_for_api" {
  secret_id = google_secret_manager_secret.identity_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.sa["yip-api"].email}"
}

# yip-api's book queue: one dispatch at a time, three tries, 30 s to 300 s apart.
resource "google_cloud_tasks_queue" "books" {
  name     = "yip-books"
  location = var.region

  rate_limits {
    max_concurrent_dispatches = 1
    max_dispatches_per_second = 500
  }

  retry_config {
    max_attempts  = 3
    min_backoff   = "30s"
    max_backoff   = "300s"
    max_doublings = 16
  }
}

resource "google_cloud_tasks_queue_iam_member" "enqueuer" {
  location = google_cloud_tasks_queue.books.location
  name     = google_cloud_tasks_queue.books.name
  role     = "roles/cloudtasks.enqueuer"
  member   = "serviceAccount:${google_service_account.sa["yip-api"].email}"
}
