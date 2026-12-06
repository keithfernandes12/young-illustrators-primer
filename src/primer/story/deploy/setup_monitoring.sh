#!/usr/bin/env bash
# One-time (and re-runnable) monitoring setup for yip-story: DEPLOY.md, "Monitoring" (step C).
# A person runs this; it creates or updates cloud resources.
#
#   bash src/primer/story/deploy/setup_monitoring.sh <alert email address>
#
# Installs the gcloud alpha and beta components if they are missing (alert policies are only in
# alpha, notification channels only in beta), then runs monitoring/apply.sh, which creates or
# updates the 4 log-based metrics, the email channel, the dashboard and the 3 alert policies.
set -euo pipefail

PROJECT=young-illustrators-primer
PROJECT_NUMBER=163092123071
REGION=us-central1
REPO=keithfernandes12/young-illustrators-primer
DEPLOYER=yip-story-deployer@$PROJECT.iam.gserviceaccount.com
RUNTIME=yip-story@$PROJECT.iam.gserviceaccount.com
BUILDER=yip-story-build@$PROJECT.iam.gserviceaccount.com

ALERT_EMAIL="${1:?usage: setup_monitoring.sh <alert email address>}"
HERE="$(cd "$(dirname "$0")" && pwd)"

step() { echo; echo "==> $*"; }

echo "project=$PROJECT ($PROJECT_NUMBER) region=$REGION repo=$REPO"
echo "accounts: deployer=$DEPLOYER runtime=$RUNTIME builder=$BUILDER (not changed by this script)"

step "1/2 gcloud alpha and beta components"
missing=()
for track in alpha beta; do
  if gcloud "$track" --help >/dev/null 2>&1; then echo "$track: installed"; else missing+=("$track"); fi
done
if (( ${#missing[@]} )); then
  echo "installing: ${missing[*]}"
  if ! gcloud components install "${missing[@]}" --quiet; then
    # A package-manager install (Homebrew, apt) cannot use `gcloud components`; it says so above.
    echo "Could not install ${missing[*]}. If gcloud came from a package manager, install them that way" >&2
    echo "(for example: sudo apt-get install google-cloud-cli-alpha google-cloud-cli-beta), then re-run." >&2
    exit 1
  fi
fi

step "2/2 metrics, email channel, dashboard and alert policies (monitoring/apply.sh)"
YIP_SHARED_PROJECT="$PROJECT" ALERT_EMAIL="$ALERT_EMAIL" bash "$HERE/monitoring/apply.sh"

echo
echo "SETUP_MONITORING: DONE. Dashboard: Cloud Console -> Monitoring -> Dashboards -> \"yip-story (KAN-39)\"."
echo "Google emails $ALERT_EMAIL once to verify the channel only if the address needs it; check that inbox."
