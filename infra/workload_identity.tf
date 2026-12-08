# Workload Identity Federation: GitHub Actions runs sign in as a service account with a short-lived
# token instead of a key (no service-account keys exist for this project).
#
# The provider accepts tokens from this one repository only. Which branch may act as which account
# is in iam.tf (the principalSet members).

resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github"
  display_name              = "GitHub Actions"
}

resource "google_iam_workload_identity_pool_provider" "github_repo" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-repo"

  attribute_condition = "assertion.repository=='${var.github_repository}'"
  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.ref"        = "assertion.ref"
    "attribute.repository" = "assertion.repository"
  }

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}
