# One service account per job, as they exist today. Google-made accounts (the Compute Engine
# default and the Firebase agent) are not listed: Google creates and owns them.
#
# Display names and descriptions are copied from the live accounts; null means the account has none.
locals {
  service_accounts = {
    "mlflow-server"      = { display_name = null, description = null }
    "primer-pipeline"    = { display_name = "Primer data pipeline", description = "Runs the data pipeline. Read and write on the data bucket only." }
    "yip-api"            = { display_name = "yip-api gateway (runtime)", description = null }
    "yip-api-deployer"   = { display_name = "yip-api deploys (GitHub main only)", description = null }
    "yip-asr"            = { display_name = "Private read-aloud ASR worker", description = null }
    "yip-asr-deployer"   = { display_name = "GitHub Actions: yip-asr deploy and monitor", description = null }
    "yip-ci"             = { display_name = null, description = null }
    "yip-drawing"        = { display_name = null, description = null }
    "yip-eval-job"       = { display_name = null, description = null }
    "yip-illustrate"     = { display_name = "Private illustration worker", description = null }
    "yip-migrate"        = { display_name = "Runs the database migrations", description = null }
    "yip-story"          = { display_name = "yip-story runtime", description = null }
    "yip-story-build"    = { display_name = "yip-story image builds", description = null }
    "yip-story-deployer" = { display_name = "yip-story deploys (GitHub main only)", description = null }
    "yip-story-monitor"  = { display_name = "yip-story drift and retrain monitor (GitHub Actions, main only)", description = null }
    "yip-trainer"        = { display_name = "Vertex AI training jobs", description = "Runs Vertex AI custom training jobs; reads training data, writes gs://yip-models" }
  }
}

resource "google_service_account" "sa" {
  for_each = local.service_accounts

  account_id   = each.key
  display_name = each.value.display_name
  description  = each.value.description

  lifecycle {
    # Deleting an account breaks every grant that names it, and a new account of the same name
    # does not get them back.
    prevent_destroy = true
  }
}
