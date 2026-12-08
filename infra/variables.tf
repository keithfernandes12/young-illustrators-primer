variable "project_id" {
  description = "The team's shared project, which holds every durable resource."
  type        = string
  default     = "young-illustrators-primer"
}

variable "region" {
  description = "Where the regional resources live. Buckets and Cloud SQL cannot move once made."
  type        = string
  default     = "us-central1"
}

variable "github_repository" {
  description = "The only repository whose GitHub Actions tokens the Workload Identity provider accepts."
  type        = string
  default     = "keithfernandes12/young-illustrators-primer"
}

variable "billing_account" {
  description = <<-EOT
    The billing account the budget belongs to, in the form XXXXXX-XXXXXX-XXXXXX. It has no
    default so that it is not in this public repository: set TF_VAR_billing_account (README.md
    says how to read it).
  EOT
  type        = string
}
