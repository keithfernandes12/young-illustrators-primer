#!/usr/bin/env bash
# One-time CI setup for yip-story: DEPLOY.md, "One-time cloud setup", steps 1, 3 and 4.
# A person runs this; it creates an account and changes IAM. Safe to re-run: what exists is skipped,
# and adding a binding that is already there changes nothing.
#
#   bash src/primer/story/deploy/setup_ci.sh
#
# The story workflows act as their own account, yip-story-deployer, not the shared yip-ci (PR #104
# review F5): it can be used only from this repository's main branch, and its Cloud Run role is on the
# yip-story service alone, so it can deploy to and move traffic on nothing else.
#
# Needs: the accounts yip-story and yip-story-build, and the service yip-story (the first deploy).
# Granting roles needs IAM admin on the project; if a step is refused, Keith (S1) can run it.
# The GitHub variables and the yip-story environment are separate: DEPLOY.md, step 5.
set -euo pipefail

PROJECT=young-illustrators-primer
PROJECT_NUMBER=163092123071
REGION=us-central1
REPO=keithfernandes12/young-illustrators-primer
DEPLOYER_NAME=yip-story-deployer
DEPLOYER=$DEPLOYER_NAME@$PROJECT.iam.gserviceaccount.com
RUNTIME=yip-story@$PROJECT.iam.gserviceaccount.com
BUILDER=yip-story-build@$PROJECT.iam.gserviceaccount.com

POOL=github
PROVIDER=github-repo
MAIN_ONLY="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.ref/refs/heads/main"
MAPPING="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref"

step() { echo; echo "==> $*"; }
grant() { echo "    $*"; }

echo "project=$PROJECT ($PROJECT_NUMBER) region=$REGION repo=$REPO"
echo "deployer=$DEPLOYER runtime=$RUNTIME builder=$BUILDER"

step "0/5 preconditions: the runtime and build accounts and the yip-story service exist"
for account in "$RUNTIME" "$BUILDER"; do
  gcloud iam service-accounts describe "$account" --project="$PROJECT" --format=none \
    || { echo "missing account $account: create it first (DEPLOY.md, step 2)" >&2; exit 1; }
  echo "    ok: $account"
done
gcloud run services describe yip-story --region="$REGION" --project="$PROJECT" --format=none \
  || { echo "missing service yip-story: do the first deploy first (DEPLOY.md, \"First deploy\")" >&2; exit 1; }
echo "    ok: service yip-story"

step "1/5 STS API (Workload Identity Federation exchanges GitHub tokens through it)"
gcloud services enable sts.googleapis.com --project="$PROJECT"
echo "    enabled: sts.googleapis.com"

step "2/5 Workload Identity pool '$POOL' and provider '$PROVIDER', with attribute.ref mapped"
if gcloud iam workload-identity-pools describe "$POOL" --location=global --project="$PROJECT" --format=none 2>/dev/null; then
  echo "    exists: pool $POOL"
else
  gcloud iam workload-identity-pools create "$POOL" --location=global --project="$PROJECT" \
    --display-name="GitHub Actions"
  echo "    created: pool $POOL"
fi
if gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --project="$PROJECT" --format=none 2>/dev/null; then
  ref_mapping="$(gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --project="$PROJECT" --format=json \
    | python3 -c 'import json,sys; print(json.load(sys.stdin).get("attributeMapping", {}).get("attribute.ref", ""))')"
  if [[ "$ref_mapping" != "assertion.ref" ]]; then
    # The drawing runbook's step 5 creates this provider without attribute.ref. Then the main-only
    # binding below matches no token, and the workflows cannot sign in (review F15, KAN-190). The
    # provider is shared, so this script does not change it: a person adds the mapping, which leaves
    # the drawing runbook's repository binding working, and re-runs this script.
    echo "provider $PROVIDER exists but does not map attribute.ref (got '${ref_mapping:-nothing}')." >&2
    echo "Add the mapping (it keeps attribute.repository), then re-run this script:" >&2
    echo "  gcloud iam workload-identity-pools providers update-oidc $PROVIDER --location=global \\" >&2
    echo "    --workload-identity-pool=$POOL --project=$PROJECT --attribute-mapping=\"$MAPPING\"" >&2
    exit 1
  fi
  echo "    exists: provider $PROVIDER, maps attribute.ref"
  # The main-only binding names a ref, not a repository: `refs/heads/main` means *this* repository's
  # main only because the provider admits this repository alone, and no other provider is in the pool.
  condition="$(gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --project="$PROJECT" --format='value(attributeCondition)')"
  if [[ "$condition" != "assertion.repository=='$REPO'" ]]; then
    echo "provider $PROVIDER admits '${condition:-any repository}', not only $REPO: the main-only binding" >&2
    echo "would let another repository's main act as $DEPLOYER_NAME. Stopping; ask the pool's owner." >&2
    exit 1
  fi
  echo "    ok: provider $PROVIDER admits only $REPO"
else
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --issuer-uri=https://token.actions.githubusercontent.com \
    --attribute-mapping="$MAPPING" \
    --attribute-condition="assertion.repository=='$REPO'" --project="$PROJECT"
  echo "    created: provider $PROVIDER (only $REPO may sign in)"
fi
providers="$(gcloud iam workload-identity-pools providers list --location=global --workload-identity-pool="$POOL" \
  --project="$PROJECT" --format='value(name.basename())')"
if [[ "$providers" != "$PROVIDER" ]]; then
  echo "pool $POOL holds providers other than $PROVIDER: $(echo "$providers" | tr '\n' ' ')" >&2
  echo "A ref binding is pool-wide, so another provider's main could act as $DEPLOYER_NAME. Stopping." >&2
  exit 1
fi
echo "    ok: $PROVIDER is the pool's only provider"

step "3/5 the deploy account $DEPLOYER_NAME"
if gcloud iam service-accounts describe "$DEPLOYER" --project="$PROJECT" --format=none 2>/dev/null; then
  echo "    exists: $DEPLOYER"
else
  gcloud iam service-accounts create "$DEPLOYER_NAME" --project="$PROJECT" \
    --display-name="yip-story deploys (GitHub main only)"
  echo "    created: $DEPLOYER"
fi

step "4/5 only this repository's main branch may act as $DEPLOYER_NAME"
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER" --project="$PROJECT" \
  --role=roles/iam.workloadIdentityUser --member="$MAIN_ONLY" --format=none
grant "roles/iam.workloadIdentityUser on $DEPLOYER for refs/heads/main"

step "5/5 what $DEPLOYER_NAME may do"
# Cloud Run: deploy revisions of yip-story and move its traffic, and call it for smoke tests. On the
# service only, so no other Cloud Run service in the project is reachable.
gcloud run services add-iam-policy-binding yip-story --region="$REGION" --project="$PROJECT" \
  --member="serviceAccount:$DEPLOYER" --role=roles/run.developer --format=none
grant "roles/run.developer on service yip-story only"
gcloud run services add-iam-policy-binding yip-story --region="$REGION" --project="$PROJECT" \
  --member="serviceAccount:$DEPLOYER" --role=roles/run.invoker --format=none
grant "roles/run.invoker on service yip-story (smoke tests)"
# Cloud Build has no per-resource roles, so submitting a build is project-wide. The build itself runs
# as yip-story-build, which holds only what the build needs (DEPLOY.md, step 2).
for role in roles/cloudbuild.builds.editor roles/serviceusage.serviceUsageConsumer roles/logging.viewer; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$DEPLOYER" --role="$role" \
    --condition=None --format=none
  grant "$role on project $PROJECT"
done
for account in "$RUNTIME" "$BUILDER"; do
  gcloud iam service-accounts add-iam-policy-binding "$account" --project="$PROJECT" \
    --member="serviceAccount:$DEPLOYER" --role=roles/iam.serviceAccountUser --format=none
  grant "roles/iam.serviceAccountUser on $account"
done
# Upload the build source. objectUser reads and writes objects but cannot change the bucket's IAM
# (storage.admin could); legacyBucketReader adds buckets.get, which `gcloud builds submit` checks.
for role in roles/storage.objectUser roles/storage.legacyBucketReader; do
  gcloud storage buckets add-iam-policy-binding "gs://${PROJECT}_cloudbuild" \
    --member="serviceAccount:$DEPLOYER" --role="$role" >/dev/null
  grant "$role on gs://${PROJECT}_cloudbuild (build source)"
done
gcloud storage buckets add-iam-policy-binding gs://young-illustrators-primer-data \
  --member="serviceAccount:$DEPLOYER" --role=roles/storage.objectViewer >/dev/null
grant "roles/storage.objectViewer on gs://young-illustrators-primer-data (rebuild validation requests)"
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member="serviceAccount:$DEPLOYER" --role=roles/storage.objectUser \
  --condition="expression=resource.name.startsWith('projects/_/buckets/yip-models/objects/models/story/'),title=story-production-record" >/dev/null
grant "roles/storage.objectUser on gs://yip-models/models/story/ only (the production record)"

echo
echo "SETUP_CI: DONE. Next: DEPLOY.md, step 5 (GitHub variables and the yip-story environment)."
echo "  GCP_WIF_PROVIDER = projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER"
echo "  GCP_STORY_DEPLOYER_SA = $DEPLOYER"
