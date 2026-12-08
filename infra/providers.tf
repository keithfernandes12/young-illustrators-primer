provider "google" {
  project = var.project_id
  region  = var.region

  # The budget API bills its calls to a project of the caller's choosing, and refuses user
  # credentials without one, so every call names the shared project.
  billing_project       = var.project_id
  user_project_override = true
}

data "google_project" "this" {
  project_id = var.project_id
}

locals {
  project_number = data.google_project.this.number
  sa_domain      = "${var.project_id}.iam.gserviceaccount.com"
}
