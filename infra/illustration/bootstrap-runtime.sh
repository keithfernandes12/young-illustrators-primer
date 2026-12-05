#!/usr/bin/env bash
# A PERSON runs this after the project owner approves staging IAM. Never run from an agent session.
# No GPU or serving resource is created by this script.
set -euo pipefail
: "${DEPLOYER_MEMBER:?set the deploying user or serviceAccount IAM member}"
PROJECT=young-illustrators-primer
SA="yip-illustrate@$PROJECT.iam.gserviceaccount.com"
EXISTING="$(gcloud iam service-accounts list --project "$PROJECT" --filter="email:$SA" --format='value(email)')"
if [[ -z "$EXISTING" ]]; then
  gcloud iam service-accounts create yip-illustrate --project "$PROJECT" --display-name "Private illustration worker"
fi
# FUSE needs bucket metadata and listing; the prefix-conditioned object reader cannot grant list.
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member "serviceAccount:$SA" --role roles/storage.legacyBucketReader --condition=None
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member "serviceAccount:$SA" --role roles/storage.objectViewer \
  --condition 'expression=resource.name.startsWith("projects/_/buckets/yip-models/objects/models/illustration/") || resource.name.startsWith("projects/_/buckets/yip-models/objects/illustration-staging/input/"),title=illustration-model-and-synthetic-input'
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member "serviceAccount:$SA" --role roles/storage.objectCreator \
  --condition 'expression=resource.name.startsWith("projects/_/buckets/yip-models/objects/illustration-staging/pages/"),title=illustration-staging-output'
gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT" \
  --member "$DEPLOYER_MEMBER" --role roles/iam.serviceAccountUser
