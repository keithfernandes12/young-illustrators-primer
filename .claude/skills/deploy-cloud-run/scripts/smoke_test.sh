#!/usr/bin/env bash
# Usage: smoke_test.sh <service> [tag]   -> prints SMOKE_RESULT: PASS|FAIL
source "$(dirname "$0")/_common.sh"
SERVICE="$1"; TAG="${2:-canary}"
# SMOKE_URL points the same checks at a service that is not on Cloud Run, such as a local container:
#   SMOKE_URL=http://127.0.0.1:8080 smoke_test.sh yip-api
URL="${SMOKE_URL:-$(tag_url "$SERVICE" "$TAG")}"
[[ -z "$URL" ]] && { echo "no URL for tag $TAG"; echo "SMOKE_RESULT: FAIL"; exit 1; }
TOKEN="$(gcloud auth print-identity-token 2>/dev/null || true)"
AUTH=(); [[ -n "$TOKEN" ]] && AUTH=(-H "Authorization: Bearer $TOKEN")
ok=1
code=$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" "$URL/healthz" || echo 000)
echo "GET /healthz -> $code"; [[ "$code" == "200" ]] || ok=0
ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
FIXTURE="$ROOT/tests/fixtures/smoke_book_request.json"
if [[ "$SERVICE" == "yip-api" ]]; then
  # Fail rather than skip. A missing fixture used to make the whole smoke test pass on /healthz
  # alone, so an API with broken book generation reported SMOKE_RESULT: PASS.
  if [[ ! -f "$FIXTURE" ]]; then
    echo "missing smoke fixture: $FIXTURE" >&2
    echo "SMOKE_RESULT: FAIL"; exit 1
  fi
  BODY="$STATE_DIR/$SERVICE.smoke.json"   # per-service, inside the repo, not a shared /tmp name
  code=$(curl -s -o "$BODY" -w '%{http_code}' "${AUTH[@]}" -H 'Content-Type: application/json' \
         -X POST --data @"$FIXTURE" "$URL/v1/books:dryRun" || echo 000)
  echo "POST /v1/books:dryRun -> $code"; head -c 400 "$BODY"; echo
  [[ "$code" == "200" ]] || ok=0
fi
if [[ $ok -eq 1 ]]; then echo "SMOKE_RESULT: PASS"; else echo "SMOKE_RESULT: FAIL"; exit 1; fi
