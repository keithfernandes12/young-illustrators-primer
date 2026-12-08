# The team's shared GCP project, as Terraform (mvp-cloud-deploy S1, KAN-165).
#
# Everything here was first made by hand (console, gcloud, the bootstrap scripts and runbooks), so
# imports.tf adopts it rather than creating it. See infra/README.md before running anything: a
# person runs `apply`; agents and CI only `fmt`, `validate` and `plan`.

terraform {
  # 1.7 is the first release whose import blocks take for_each (imports.tf).
  required_version = ">= 1.7"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }

  # No backend block yet: where the team's state lives is the applier's decision (README.md).
  # Until one is added, state is local to whoever applies, and `plan` writes none.
}
