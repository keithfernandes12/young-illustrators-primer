#!/usr/bin/env bash
# A PERSON runs this once, after the project owner approves the IAM. Never from an agent session.
# Creates the yip-asr runtime account and lets it read ONLY the speech model packages. It writes
# nothing: the worker stores no audio (children's recordings are scored in memory and discarded).
set -euo pipefail
: "${DEPLOYER_MEMBER:?set the deploying user, e.g. DEPLOYER_MEMBER=user:you@example.com}"
PROJECT="${YIP_SHARED_PROJECT:-young-illustrators-primer}"
SA="yip-asr@$PROJECT.iam.gserviceaccount.com"
EXISTING="$(gcloud iam service-accounts list --project "$PROJECT" --filter="email:$SA" --format='value(email)')"
if [[ -z "$EXISTING" ]]; then
  gcloud iam service-accounts create yip-asr --project "$PROJECT" --display-name "Private read-aloud ASR worker"
fi
# GCS FUSE needs bucket metadata and listing, which a prefix-conditioned object reader cannot grant.
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member "serviceAccount:$SA" --role roles/storage.legacyBucketReader --condition=None
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member "serviceAccount:$SA" --role roles/storage.objectViewer \
  --condition 'expression=resource.name.startsWith("projects/_/buckets/yip-models/objects/models/speech/"),title=speech-model-packages'
gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT" \
  --member "$DEPLOYER_MEMBER" --role roles/iam.serviceAccountUser
echo "BOOTSTRAP: $SA can read gs://yip-models/models/speech/ only"
