#!/usr/bin/env bash
# A PERSON runs this once, after yip-asr's first revision exists (docs/runbooks/speech-deployment.md,
# step 4), so the GitHub workflows can deploy, monitor and (with approval) promote it. Never from an
# agent session: it writes IAM and repository settings.
#
# Creates yip-asr-deployer, a CI identity with only what speech-deploy, speech-monitor and
# speech-promote use, reached through the repository's existing Workload Identity pool (no keys).
# Unlike the shared yip-ci it gets run.developer on the yip-asr service only, and bucket rights only on
# the speech prefixes.
#
#   REVIEWERS=github-login[,github-login] bash infra/speech/setup_ci.sh
set -euo pipefail
: "${REVIEWERS:?set REVIEWERS to the GitHub logins who may approve a promotion, e.g. REVIEWERS=keithfernandes12,rishiparekh}"
PROJECT="${YIP_SHARED_PROJECT:-young-illustrators-primer}"
REGION="${YIP_REGION:-us-central1}"
REPO=keithfernandes12/young-illustrators-primer
SA="yip-asr-deployer@$PROJECT.iam.gserviceaccount.com"
RUNTIME="yip-asr@$PROJECT.iam.gserviceaccount.com"
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
POOL="projects/$NUMBER/locations/global/workloadIdentityPools/github"

# 1. The pool must map attribute.repository, or the binding below would match nothing (KAN-190).
MAPPING="$(gcloud iam workload-identity-pools providers describe github-repo --workload-identity-pool=github \
  --location=global --project "$PROJECT" --format='value(attributeMapping."attribute.repository")')"
if [[ "$MAPPING" != "assertion.repository" ]]; then
  echo "refusing: provider github-repo does not map attribute.repository (found '$MAPPING')" >&2
  exit 1
fi

# 2. The identity, impersonable only by workflows from this repository.
if [[ -z "$(gcloud iam service-accounts list --project "$PROJECT" --filter="email:$SA" --format='value(email)')" ]]; then
  gcloud iam service-accounts create yip-asr-deployer --project "$PROJECT" --display-name "GitHub Actions: yip-asr deploy and monitor"
fi
gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT" \
  --role roles/iam.workloadIdentityUser --member "principalSet://iam.googleapis.com/$POOL/attribute.repository/$REPO"

# 3. What the workflows do, and nothing more.
gcloud run services add-iam-policy-binding yip-asr --region "$REGION" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/run.developer          # deploy and promote yip-asr only
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/iam.serviceAccountUser  # run revisions as yip-asr
gcloud artifacts repositories add-iam-policy-binding yip --location "$REGION" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/artifactregistry.writer
for role in roles/cloudbuild.builds.editor roles/logging.logWriter roles/logging.viewer \
            roles/iap.tunnelResourceAccessor roles/compute.viewer; do
  # Cloud Build, the deploy log, reading request logs, and the MLflow tunnel (mlflow-server.md).
  gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" --role "$role" --condition=None
done
gcloud storage buckets add-iam-policy-binding gs://yip-models --member "serviceAccount:$SA" \
  --role roles/storage.objectAdmin \
  --condition 'expression=resource.name.startsWith("projects/_/buckets/yip-models/objects/models/speech/") || resource.name.startsWith("projects/_/buckets/yip-models/objects/monitoring/speech/"),title=speech-packages-and-monitoring'

# 4. The repository variable the workflows read.
gh variable set GCP_ASR_DEPLOYER_SA --repo "$REPO" --body "$SA"

# 5. The approval gate speech-promote.yml checks for. It fails closed if this is missing.
IDS="$(IFS=,; for login in $REVIEWERS; do printf '{"type":"User","id":%s},' "$(gh api "users/$login" --jq .id)"; done)"
gh api -X PUT "repos/$REPO/environments/yip-asr-production" --input - <<EOF
{"reviewers":[${IDS%,}],"prevent_self_review":false,"deployment_branch_policy":{"protected_branches":false,"custom_branch_policies":true}}
EOF
gh api -X POST "repos/$REPO/environments/yip-asr-production/deployment-branch-policies" -f name=main -f type=branch >/dev/null || true

echo "SETUP_CI: $SA ready; GCP_ASR_DEPLOYER_SA set; yip-asr-production needs approval from $REVIEWERS"
