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
#   PART=cloud bash infra/speech/setup_ci.sh                     # Google Cloud: a project admin
#   PART=github REVIEWERS=login[,login] bash infra/speech/setup_ci.sh  # GitHub: a repository admin
#   REVIEWERS=login[,login] bash infra/speech/setup_ci.sh        # both, if one person is both
#
# The halves are separate because the people differ: the speech owner administers the project but not
# the repository. The GitHub half needs only `gh`, signed in as a repository admin.
set -euo pipefail
PART="${PART:-all}"
[[ "$PART" == all || "$PART" == cloud || "$PART" == github ]] || { echo "PART must be cloud, github or all" >&2; exit 2; }
PROJECT="${YIP_SHARED_PROJECT:-young-illustrators-primer}"
REGION="${YIP_REGION:-us-central1}"
REPO=keithfernandes12/young-illustrators-primer
SA="yip-asr-deployer@$PROJECT.iam.gserviceaccount.com"
RUNTIME="yip-asr@$PROJECT.iam.gserviceaccount.com"
if [[ "$PART" != cloud ]]; then
  : "${REVIEWERS:?set REVIEWERS to the GitHub logins who may approve a promotion, e.g. REVIEWERS=keithfernandes12,rishiparekh}"
  # Checked before anything is written, so `all` never stops half way for want of repository rights.
  if [[ "$(gh api "repos/$REPO" --jq .permissions.admin)" != "true" ]]; then
    echo "refusing: the GitHub half needs a repository admin of $REPO. Run PART=cloud yourself and ask" >&2
    echo "an admin to run: PART=github REVIEWERS=$REVIEWERS bash infra/speech/setup_ci.sh" >&2
    exit 1
  fi
fi

if [[ "$PART" != github ]]; then
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
POOL="projects/$NUMBER/locations/global/workloadIdentityPools/github"

# 1. The binding below names a branch, not a repository (review of #116, F2), so the shared provider
# must map attribute.ref, and must admit this repository alone: `refs/heads/main` then means this
# repository's main. Both are checked, as story's setup_ci.sh (#104) does; the provider is shared, so
# a person changes it, not this script.
PROVIDER=(github-repo --workload-identity-pool=github --location=global --project "$PROJECT")
MAPPING="$(gcloud iam workload-identity-pools providers describe "${PROVIDER[@]}" \
  --format='value(attributeMapping."attribute.ref")')"
if [[ "$MAPPING" != "assertion.ref" ]]; then
  echo "refusing: provider github-repo does not map attribute.ref (found '$MAPPING'), so a main-only" >&2
  echo "binding would match no token. A pool admin adds it, then re-run this:" >&2
  echo "  gcloud iam workload-identity-pools providers update-oidc github-repo --workload-identity-pool=github --location=global \\" >&2
  echo "    --project=$PROJECT --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" >&2
  exit 1
fi
CONDITION="$(gcloud iam workload-identity-pools providers describe "${PROVIDER[@]}" --format='value(attributeCondition)')"
if [[ "$CONDITION" != "assertion.repository=='$REPO'" ]]; then
  echo "refusing: provider github-repo admits '${CONDITION:-any repository}', not only $REPO, so a main-only" >&2
  echo "binding would let another repository's main act as the deployer. Ask the pool's owner." >&2
  exit 1
fi

# 2. The identity, impersonable only by workflows running on main: a pull request or any other branch
# cannot get it, so the workflows' `if: github.ref == 'refs/heads/main'` is not the only guard. The
# earlier repository-wide binding (any branch) is removed.
if [[ -z "$(gcloud iam service-accounts list --project "$PROJECT" --filter="email:$SA" --format='value(email)')" ]]; then
  gcloud iam service-accounts create yip-asr-deployer --project "$PROJECT" --display-name "GitHub Actions: yip-asr deploy and monitor"
fi
gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT" \
  --role roles/iam.workloadIdentityUser --member "principalSet://iam.googleapis.com/$POOL/attribute.ref/refs/heads/main"
ANY_BRANCH="principalSet://iam.googleapis.com/$POOL/attribute.repository/$REPO"
gcloud iam service-accounts remove-iam-policy-binding "$SA" --project "$PROJECT" \
  --role roles/iam.workloadIdentityUser --member "$ANY_BRANCH" >/dev/null 2>&1 || true   # absent on a fresh setup
# Checked, not assumed: a failed removal would leave every branch able to deploy.
if grep -qF "$ANY_BRANCH" <<<"$(gcloud iam service-accounts get-iam-policy "$SA" --project "$PROJECT" --format=json)"; then
  echo "refusing to report ready: the any-branch binding $ANY_BRANCH is still on $SA; remove it by hand" >&2
  exit 1
fi

# 3. What the workflows do, and nothing more.
gcloud run services add-iam-policy-binding yip-asr --region "$REGION" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/run.developer          # deploy and promote yip-asr only
gcloud run services add-iam-policy-binding yip-asr --region "$REGION" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/run.invoker            # the smoke test calls the canary URL
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/iam.serviceAccountUser  # run revisions as yip-asr
gcloud artifacts repositories add-iam-policy-binding yip --location "$REGION" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/artifactregistry.writer
for role in roles/cloudbuild.builds.editor roles/logging.logWriter roles/logging.viewer \
            roles/serviceusage.serviceUsageConsumer; do
  # Cloud Build, the deploy log, reading request logs, and serviceusage.services.use, which a federated
  # identity needs to call the project's APIs at all (the story CI accounts hold it for the same reason).
  gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" --role "$role" --condition=None
done
# The MLflow tunnel (docs/runbooks/mlflow-server.md) on the mlflow VM only, not every VM in the project
# (review of #116, F10).
for role in roles/iap.tunnelResourceAccessor roles/compute.viewer; do
  gcloud compute instances add-iam-policy-binding mlflow --zone us-central1-a --project "$PROJECT" \
    --member "serviceAccount:$SA" --role "$role"
done
# `gcloud builds submit` stages the source in gs://<project>_cloudbuild and runs the build as the
# project's default build account, which the caller must be allowed to act as. A person's admin
# rights hid both on the first deploys; this account has neither by default.
gcloud storage buckets add-iam-policy-binding "gs://${PROJECT}_cloudbuild" --member "serviceAccount:$SA" \
  --role roles/storage.admin   # this bucket only: it holds build sources, nothing else
BUILD_SA="$(gcloud builds get-default-service-account --project "$PROJECT" --format='value(serviceAccountEmail)')"
BUILD_SA="${BUILD_SA##*/}"   # the answer is projects/<project>/serviceAccounts/<email>
gcloud iam service-accounts add-iam-policy-binding "$BUILD_SA" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/iam.serviceAccountUser
gcloud storage buckets add-iam-policy-binding gs://yip-models --member "serviceAccount:$SA" \
  --role roles/storage.objectAdmin \
  --condition 'expression=resource.name.startsWith("projects/_/buckets/yip-models/objects/models/speech/") || resource.name.startsWith("projects/_/buckets/yip-models/objects/monitoring/speech/"),title=speech-packages-and-monitoring'
# A listing is checked against the bucket, not an object, so the condition above never grants
# `storage.objects.list`; without this, "is the package there?" is a 403, not "no" (review of #116, F15).
# The expression has commas, which --condition would split on, so it goes through a file.
LIST_CONDITION="$(mktemp)"
cat > "$LIST_CONDITION" <<'YAML'
title: list-speech-prefixes
expression: >-
  resource.name == "projects/_/buckets/yip-models"
  && (api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("models/speech/")
  || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("monitoring/speech/"))
YAML
gcloud storage buckets add-iam-policy-binding gs://yip-models --member "serviceAccount:$SA" \
  --role roles/storage.objectViewer --condition-from-file "$LIST_CONDITION"
rm -f "$LIST_CONDITION"

echo "SETUP_CI: $SA ready in Google Cloud"
fi
[[ "$PART" != cloud ]] || exit 0

# 4. The repository variable the workflows read.
gh variable set GCP_ASR_DEPLOYER_SA --repo "$REPO" --body "$SA"

# 5. The approval gate speech-promote.yml checks for. It fails closed if this is missing. The person who
# starts a promotion cannot approve it (review of #116, F7), so name at least two reviewers.
IDS="$(IFS=,; for login in $REVIEWERS; do printf '{"type":"User","id":%s},' "$(gh api "users/$login" --jq .id)"; done)"
gh api -X PUT "repos/$REPO/environments/yip-asr-production" --input - <<EOF
{"reviewers":[${IDS%,}],"prevent_self_review":true,"deployment_branch_policy":{"protected_branches":false,"custom_branch_policies":true}}
EOF
gh api -X POST "repos/$REPO/environments/yip-asr-production/deployment-branch-policies" -f name=main -f type=branch >/dev/null || true

echo "SETUP_CI: $SA ready; GCP_ASR_DEPLOYER_SA set; yip-asr-production needs approval from $REVIEWERS"
