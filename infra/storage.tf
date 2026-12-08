# The four buckets. Their location is fixed at creation, so prevent_destroy stops a plan that would
# replace one: a replaced bucket is an empty bucket.

resource "google_storage_bucket" "data" {
  name     = "young-illustrators-primer-data"
  location = "US-CENTRAL1"

  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # Its labels (project, purpose) are not written here. The provider adopts an imported bucket's
  # labels as unmanaged, so listing them would plan an update that changes nothing; they stay as set.

  versioning {
    enabled = true
  }

  # Old copies of metadata/ (profiles, anomalies, reports) go after 30 days; data generations stay.
  lifecycle_rule {
    action {
      type = "Delete"
    }
    condition {
      days_since_noncurrent_time = 30
      with_state                 = "ARCHIVED"
      matches_prefix             = ["metadata/"]
    }
  }

  soft_delete_policy {
    retention_duration_seconds = 604800
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_storage_bucket" "models" {
  name     = "yip-models"
  location = "US-CENTRAL1"

  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # Illustration staging output is scratch (illustration-runtime setup, 2026-12-05).
  lifecycle_rule {
    action {
      type = "Delete"
    }
    condition {
      age            = 30
      matches_prefix = ["illustration-staging/pages/"]
    }
  }

  soft_delete_policy {
    retention_duration_seconds = 604800
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_storage_bucket" "mlflow_artifacts" {
  name     = "yip-mlflow-artifacts"
  location = "US-CENTRAL1"

  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  soft_delete_policy {
    retention_duration_seconds = 604800
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_storage_bucket" "user_content" {
  name     = "yip-user-content"
  location = "US-CENTRAL1"

  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # Children's drawings are kept 30 days and are not recoverable after deletion: soft delete is off.
  lifecycle_rule {
    action {
      type = "Delete"
    }
    condition {
      age            = 30
      matches_prefix = ["drawings/"]
    }
  }

  soft_delete_policy {
    retention_duration_seconds = 0
  }

  lifecycle {
    prevent_destroy = true
  }
}
