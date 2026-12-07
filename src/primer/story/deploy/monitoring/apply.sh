#!/usr/bin/env bash
# Create or update yip-story's monitoring as code: 4 log-based metrics, an email notification channel,
# a dashboard and 3 alert policies. A person runs this (it changes cloud resources):
#
#   ALERT_EMAIL=<team address> bash src/primer/story/deploy/monitoring/apply.sh
#
# Alert policies are only in `gcloud alpha` and notification channels in `gcloud beta`; install both
# once with `gcloud components install alpha beta` (the script stops first if they are missing).
#
# Idempotent: each resource is looked up by name or display name and updated if it exists, so a rerun
# after editing a file updates instead of duplicating. Log metrics only start counting once they exist,
# so apply this before (or right after) the first deploy. Runbook: src/primer/story/DEPLOY.md.
set -euo pipefail

PROJECT="${YIP_SHARED_PROJECT:?set YIP_SHARED_PROJECT}"
: "${ALERT_EMAIL:?set ALERT_EMAIL to the address alerts go to}"
HERE="$(cd "$(dirname "$0")" && pwd)"
for track in alpha beta; do
  gcloud "$track" --help >/dev/null 2>&1 || { echo "missing: gcloud components install alpha beta" >&2; exit 1; }
done
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for file in "$HERE"/metrics/*.yaml; do
  name="$(basename "$file" .yaml)"
  if gcloud logging metrics describe "$name" --project "$PROJECT" --format=none 2>/dev/null; then
    gcloud logging metrics update "$name" --config-from-file "$file" --project "$PROJECT"
  else
    gcloud logging metrics create "$name" --config-from-file "$file" --project "$PROJECT"
  fi
done

CHANNEL_NAME="yip-story alerts"
CHANNEL="$(gcloud beta monitoring channels list --project "$PROJECT" \
  --filter="displayName=\"$CHANNEL_NAME\"" --format='value(name)' | head -1)"
if [[ -z "$CHANNEL" ]]; then
  CHANNEL="$(gcloud beta monitoring channels create --project "$PROJECT" --display-name="$CHANNEL_NAME" \
    --type=email --channel-labels="email_address=$ALERT_EMAIL" --format='value(name)')"
fi
echo "notification channel: $CHANNEL"

DASHBOARD="$(gcloud monitoring dashboards list --project "$PROJECT" \
  --filter='displayName="yip-story (KAN-39)"' --format='value(name)' | head -1)"
if [[ -n "$DASHBOARD" ]]; then
  # An update needs the current etag, or it is refused as a conflicting edit.
  etag="$(gcloud monitoring dashboards describe "$DASHBOARD" --project "$PROJECT" --format='value(etag)')"
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d["etag"]=sys.argv[2]; json.dump(d, open(sys.argv[3], "w"))' \
    "$HERE/dashboard.json" "$etag" "$TMP/dashboard.json"
  gcloud monitoring dashboards update "$DASHBOARD" --config-from-file "$TMP/dashboard.json" --project "$PROJECT"
else
  gcloud monitoring dashboards create --config-from-file "$HERE/dashboard.json" --project "$PROJECT"
fi

for file in "$HERE"/alerts/*.json; do
  sed "s#\${CHANNEL}#$CHANNEL#" "$file" > "$TMP/policy.json"
  display="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["displayName"])' "$TMP/policy.json")"
  existing="$(gcloud alpha monitoring policies list --project "$PROJECT" \
    --filter="displayName=\"$display\"" --format='value(name)' | head -1)"
  if [[ -n "$existing" ]]; then
    gcloud alpha monitoring policies update "$existing" --policy-from-file "$TMP/policy.json" --project "$PROJECT"
  else
    gcloud alpha monitoring policies create --policy-from-file "$TMP/policy.json" --project "$PROJECT"
  fi
done
echo "MONITORING_APPLIED: metrics=$(ls "$HERE"/metrics/*.yaml | wc -l | tr -d ' ') policies=$(ls "$HERE"/alerts/*.json | wc -l | tr -d ' ')"
