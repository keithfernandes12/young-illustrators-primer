#!/usr/bin/env bash
# One-time CI setup for yip-story: DEPLOY.md, "One-time cloud setup", steps 1, 3 and 4 (step D 1-4).
# A person runs this; it changes IAM. Safe to re-run: what exists is skipped, and adding a binding
# that is already there changes nothing.
#
#   bash src/primer/story/deploy/setup_ci.sh
#
# Needs: the accounts yip-ci, yip-story and yip-story-build, and the service yip-story (the first
# deploy). Granting roles needs IAM admin on the project; if a step is refused, Keith (S1) can run it.
# The GitHub variables and secrets (step D5) are separate: DEPLOY.md, step 5.
set -euo pipefail

PROJECT=young-illustrators-primer
PROJECT_NUMBER=163092123071
REGION=us-central1
REPO=keithfernandes12/young-illustrators-primer
CI=yip-ci@$PROJECT.iam.gserviceaccount.com
RUNTIME=yip-story@$PROJECT.iam.gserviceaccount.com
BUILDER=yip-story-build@$PROJECT.iam.gserviceaccount.com

POOL=github
PROVIDER=github-repo
MAIN_ONLY="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.ref/refs/heads/main"

step() { echo; echo "==> $*"; }
grant() { echo "    $*"; }

echo "project=$PROJECT ($PROJECT_NUMBER) region=$REGION repo=$REPO"
echo "ci=$CI runtime=$RUNTIME builder=$BUILDER"

step "0/4 preconditions: the three accounts and the yip-story service exist"
for account in "$CI" "$RUNTIME" "$BUILDER"; do
  gcloud iam service-accounts describe "$account" --project="$PROJECT" --format=none \
    || { echo "missing account $account: create it first (DEPLOY.md, step 2)" >&2; exit 1; }
  echo "    ok: $account"
done
gcloud run services describe yip-story --region="$REGION" --project="$PROJECT" --format=none \
  || { echo "missing service yip-story: do the first deploy first (DEPLOY.md, \"First deploy\")" >&2; exit 1; }
echo "    ok: service yip-story"

step "1/4 STS API (Workload Identity Federation exchanges GitHub tokens through it)"
gcloud services enable sts.googleapis.com --project="$PROJECT"
echo "    enabled: sts.googleapis.com"

step "2/4 Workload Identity pool '$POOL' and provider '$PROVIDER' (runbook step 5, plus attribute.ref)"
if gcloud iam workload-identity-pools describe "$POOL" --location=global --project="$PROJECT" --format=none 2>/dev/null; then
  echo "    exists: pool $POOL"
else
  gcloud iam workload-identity-pools create "$POOL" --location=global --project="$PROJECT" \
    --display-name="GitHub Actions"
  echo "    created: pool $POOL"
fi
if gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --project="$PROJECT" --format=none 2>/dev/null; then
  echo "    exists: provider $PROVIDER (left as it is; check its condition names $REPO)"
  gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --project="$PROJECT" --format='value(attributeCondition,attributeMapping)'
  # The drawing runbook's step 5 creates this provider without attribute.ref. Then step 3's main-only
  # binding matches no token and story-deploy cannot sign in, so stop here rather than report DONE.
  mapping="$(gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --project="$PROJECT" --format='value(attributeMapping)')"
  if [[ "$mapping" != *"attribute.ref="* ]]; then
    {
      echo "provider $PROVIDER does not map attribute.ref, so the main-only binding (step 3) would match"
      echo "no token. Add the mapping (the repository binding keeps working), then re-run this script:"
      echo "  gcloud iam workload-identity-pools providers update-oidc $PROVIDER --location=global \\"
      echo "    --workload-identity-pool=$POOL --project=$PROJECT \\"
      echo "    --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref"
    } >&2
    exit 1
  fi
  echo "    ok: provider $PROVIDER maps attribute.ref"
else
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --issuer-uri=https://token.actions.githubusercontent.com \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="assertion.repository=='$REPO'" --project="$PROJECT"
  echo "    created: provider $PROVIDER (only $REPO may sign in)"
fi

step "3/4 only this repository's main branch may act as yip-ci"
gcloud iam service-accounts add-iam-policy-binding "$CI" --project="$PROJECT" \
  --role=roles/iam.workloadIdentityUser --member="$MAIN_ONLY" --format=none
grant "roles/iam.workloadIdentityUser on $CI for refs/heads/main"

step "4/4 what yip-ci may do"
for role in roles/run.developer roles/cloudbuild.builds.editor roles/serviceusage.serviceUsageConsumer roles/logging.viewer; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$CI" --role="$role" \
    --condition=None --format=none
  grant "$role on project $PROJECT"
done
for account in "$RUNTIME" "$BUILDER"; do
  gcloud iam service-accounts add-iam-policy-binding "$account" --project="$PROJECT" \
    --member="serviceAccount:$CI" --role=roles/iam.serviceAccountUser --format=none
  grant "roles/iam.serviceAccountUser on $account"
done
gcloud storage buckets add-iam-policy-binding "gs://${PROJECT}_cloudbuild" \
  --member="serviceAccount:$CI" --role=roles/storage.admin >/dev/null
grant "roles/storage.admin on gs://${PROJECT}_cloudbuild (upload build source)"
gcloud storage buckets add-iam-policy-binding gs://young-illustrators-primer-data \
  --member="serviceAccount:$CI" --role=roles/storage.objectViewer >/dev/null
grant "roles/storage.objectViewer on gs://young-illustrators-primer-data (rebuild validation requests)"
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member="serviceAccount:$CI" --role=roles/storage.objectAdmin \
  --condition="expression=resource.name.startsWith('projects/_/buckets/yip-models/objects/models/story/'),title=story-production-record" >/dev/null
grant "roles/storage.objectAdmin on gs://yip-models/models/story/ only (the production record)"
gcloud run services add-iam-policy-binding yip-story --region="$REGION" --project="$PROJECT" \
  --member="serviceAccount:$CI" --role=roles/run.invoker --format=none
grant "roles/run.invoker on service yip-story (smoke tests)"

echo
echo "SETUP_CI: DONE. Next: the GitHub variables and secrets (DEPLOY.md, step 5), then merge and run"
echo "story-deploy once by hand. GCP_WIF_PROVIDER is:"
echo "  projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER"
