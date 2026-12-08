# Cloud SQL for PostgreSQL: the app's database (app-database plan). Its region and edition are
# fixed at creation, so prevent_destroy stops any plan that would replace it.
#
# Not here: the built-in postgres user, whose password no machine reads (where-secrets-live), and
# the postgres database every instance comes with.

resource "google_sql_database_instance" "app" {
  name             = "yip-db"
  database_version = "POSTGRES_16"
  region           = var.region

  # Terraform's own guard against `destroy`, separate from GCP's setting below.
  deletion_protection = true

  settings {
    tier              = "db-f1-micro"
    edition           = "ENTERPRISE"
    availability_type = "ZONAL"
    pricing_plan      = "PER_USE"
    activation_policy = "ALWAYS"

    disk_type             = "PD_SSD"
    disk_size             = 10
    disk_autoresize       = true
    disk_autoresize_limit = 0

    # GCP's own deletion protection is off today; turning it on is a change, so it is a decision
    # for the applier rather than part of the import (README.md).
    deletion_protection_enabled = false
    enable_dataplex_integration = true
    connector_enforcement       = "NOT_REQUIRED"

    location_preference {
      zone = "us-central1-c"
    }

    # Both service accounts sign in with IAM, not a password (app-database, 2026-12-07).
    database_flags {
      name  = "cloudsql.iam_authentication"
      value = "on"
    }

    backup_configuration {
      enabled                        = false
      start_time                     = "06:00"
      transaction_log_retention_days = 7
      backup_retention_settings {
        retained_backups = 7
        retention_unit   = "COUNT"
      }
    }

    ip_configuration {
      ipv4_enabled   = true
      ssl_mode       = "ALLOW_UNENCRYPTED_AND_ENCRYPTED"
      server_ca_mode = "GOOGLE_MANAGED_INTERNAL_CA"
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_sql_database" "primer" {
  name     = "primer"
  instance = google_sql_database_instance.app.name
}

# The two database users, one per service account: yip-api holds DML, yip-migrate holds DDL.
# Their privileges inside Postgres are granted by docs/runbooks/app-database-identities.md, not here.
resource "google_sql_user" "iam" {
  for_each = toset(["yip-api", "yip-migrate"])

  # Cloud SQL names an IAM service-account user by its email without ".gserviceaccount.com".
  name     = trimsuffix(google_service_account.sa[each.key].email, ".gserviceaccount.com")
  instance = google_sql_database_instance.app.name
  type     = "CLOUD_IAM_SERVICE_ACCOUNT"
}
