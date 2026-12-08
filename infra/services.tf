# The APIs the project's own code, deploys and runbooks call. The project has about 70 enabled,
# most of them switched on by the console as dependencies of these; they are left alone.
#
# disable_on_destroy = false: removing a line here stops Terraform managing that API, and never
# switches it off under a running service.
locals {
  services = toset([
    "aiplatform.googleapis.com",       # Vertex AI training jobs
    "artifactregistry.googleapis.com", # the yip image registry
    "billingbudgets.googleapis.com",   # budget.tf
    "cloudbuild.googleapis.com",       # image builds and the illustration trigger
    "cloudresourcemanager.googleapis.com",
    "cloudtasks.googleapis.com", # yip-api's book queue
    "compute.googleapis.com",    # the MLflow VM
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",  # Workload Identity Federation token exchange
    "iap.googleapis.com",             # SSH and the MLflow UI through IAP
    "identitytoolkit.googleapis.com", # Identity Platform sign-in
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "run.googleapis.com", # the Cloud Run services
    "secretmanager.googleapis.com",
    "serviceusage.googleapis.com",
    "sqladmin.googleapis.com", # Cloud SQL yip-db
    "storage.googleapis.com",
    "sts.googleapis.com", # Workload Identity Federation
  ])
}

resource "google_project_service" "enabled" {
  for_each = local.services

  service            = each.key
  disable_on_destroy = false
}
