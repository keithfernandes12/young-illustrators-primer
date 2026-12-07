#!/usr/bin/env bash
# Build, push and canary-deploy yip-story, then smoke-test the canary. Never moves traffic.
#
#   bash src/primer/story/deploy/deploy.sh                    # build + push + 0% canary + smoke test
#   bash src/primer/story/deploy/deploy.sh --build-only       # build + push; prints IMAGE
#   bash src/primer/story/deploy/deploy.sh --image <image>    # skip the build; canary + smoke test
#   bash src/primer/story/deploy/deploy.sh --print-bootstrap <image>
#                                                             # print (never run) the first deploy
#
# Promotion is a separate step that a person approves: they run
# .claude/skills/deploy-cloud-run/scripts/promote.sh yip-story themselves, or approve it in the
# story-deploy workflow's `yip-story` environment. A canary that fails its smoke test holds 0% traffic,
# so it needs no rollback; a person rolls back a promoted revision with rollback.sh.
# This script reuses the shared deploy-cloud-run scripts (deploy_canary.sh, smoke_test.sh) rather than
# repeating them, and adds the story-specific part: the serving choice and a real POST /story.
#
# The serving choice (model, temperature, token budget) and its label come, in order, from STORY_MODEL /
# STORY_TEMPERATURE / STORY_MAX_NEW_TOKENS / STORY_LABEL in the environment (the retraining job sets
# them), then the production record gs://$YIP_MODELS_BUCKET/models/story/production.json, then
# story_serve.yaml. It is always passed in full, so a revision never inherits a stale choice from the
# one before it.
#
# Every step appends a `DEPLOY_STATUS:` line to .local-data/deploy/yip-story.deploy.log and stdout.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
SCRIPTS="$ROOT/.claude/skills/deploy-cloud-run/scripts"
# shellcheck source=/dev/null
source "$SCRIPTS/_common.sh"   # PROJECT, REGION, G, STATE_DIR, PY, tag_url

SERVICE=yip-story
BUCKET="${YIP_MODELS_BUCKET:-yip-models}"
RECORD="gs://$BUCKET/models/story/production.json"
HERE="$ROOT/src/primer/story/deploy"
LOG="$STATE_DIR/$SERVICE.deploy.log"
RUNTIME_SA="yip-story@$PROJECT.iam.gserviceaccount.com"
# CPU sizing (DEPLOY.md, "Model choice"): 8 vCPU, because 1.5B took 35.5 s a story on 4 M4 threads and a
# Cloud Run vCPU is slower; 16 GiB fits 1.5B in fp32 (~6 GB) with room; concurrency 1 because one
# generation uses every vCPU; 600 s covers three attempts.
THREADS=8
SERVICE_FLAGS=(--service-account "$RUNTIME_SA" --cpu "$THREADS" --memory 16Gi --concurrency 1
  --timeout 600 --min-instances 0 --max-instances 2 --cpu-boost --execution-environment gen2
  --port 8080 --no-allow-unauthenticated)

status() {
  local line
  line="DEPLOY_STATUS: $(date -u +%Y-%m-%dT%H:%M:%SZ) $SERVICE $*"
  echo "$line"
  echo "$line" >> "$LOG"
}

image_for() { echo "$REGION-docker.pkg.dev/$PROJECT/yip/$SERVICE:$1"; }

build() {
  local tag
  tag="$(git rev-parse --short HEAD)"
  status "build start tag=$tag"
  gcloud builds submit "$ROOT" --project "$PROJECT" --region "$REGION" \
    --config "$HERE/cloudbuild.yaml" --ignore-file "src/primer/story/deploy/.gcloudignore" \
    --substitutions "_TAG=$tag,_REGION=$REGION"
  IMAGE="$(image_for "$tag")"
  status "build done image=$IMAGE"
}

load_choice() {
  # Where the serving choice comes from: `env` (STORY_MODEL given), `record` (the production record),
  # or `config` (no record yet: story_serve.yaml). Called once, before the build, in this shell (not a
  # subshell) so RECORD_JSON and CHOICE_SOURCE stay set. A record that exists but cannot be read stops
  # the deploy: deploying the original choice instead would undo a promoted retrain (PR #104 review F26).
  RECORD_JSON=""
  if [[ -n "${STORY_MODEL:-}" ]]; then
    CHOICE_SOURCE="env"
    return 0
  fi
  local out="$STATE_DIR/$SERVICE.production.json" found
  mkdir -p "$STATE_DIR"
  found="$(bash "$HERE/read_record.sh" "$RECORD" "$PROJECT" "$out")" || {
    status "FAIL the production record $RECORD could not be read; nothing was built or deployed"
    exit 1
  }
  if [[ "$found" == "RECORD_SOURCE: record" ]]; then
    CHOICE_SOURCE="record"
    RECORD_JSON="$(cat "$out")"
  else
    CHOICE_SOURCE="config"
  fi
}

serving_env() {
  # Prints ^@^KEY=VALUE@... for --set-env-vars: the serving choice and its label, plus the thread count.
  # `^@^` makes @ the separator (gcloud topic escaping), since the label holds commas. Needs load_choice.
  RECORD_JSON="$RECORD_JSON" "$PY" - "$THREADS" <<'PY'
import json, os, sys
env = {"STORY_TORCH_THREADS": sys.argv[1]}
record = json.loads(os.environ["RECORD_JSON"]) if os.environ.get("RECORD_JSON") else {}
for key, field in (("STORY_MODEL", "model"), ("STORY_TEMPERATURE", "temperature"),
                   ("STORY_MAX_NEW_TOKENS", "max_new_tokens"), ("STORY_LABEL", "label")):
    value = os.environ.get(key) or record.get(field)
    if value not in (None, ""):
        env[key] = str(value)
if any("@" in v for v in env.values()):
    sys.exit("serving_env: a value contains @, the --set-env-vars separator")
print("^@^" + "@".join(f"{k}={v}" for k, v in env.items()))
PY
}

identity_token() {
  # A service account (CI, through Workload Identity Federation) needs the audience; a person's
  # account refuses --audiences, so fall back to the plain token.
  gcloud auth print-identity-token --audiences="$1" 2>/dev/null || gcloud auth print-identity-token 2>/dev/null || true
}

story_smoke() {
  local url token code body
  url="$(tag_url "$SERVICE" canary)"
  [[ -z "$url" ]] && { status "story-smoke FAIL no canary URL"; return 1; }
  token="$(identity_token "$url")"
  body="$STATE_DIR/$SERVICE.story-smoke.json"

  code=$(curl -s -o "$body" -w '%{http_code}' --max-time 60 -H "Authorization: Bearer $token" "$url/health" || echo 000)
  if [[ "$code" != 200 ]] || ! "$PY" -c 'import json,sys; b=json.load(open(sys.argv[1])); sys.exit(0 if b["status"]=="ok" and b["gate_passing"] is False and "demo only" in b["label"] else 1)' "$body"; then
    status "story-smoke FAIL GET /health -> $code"; return 1
  fi
  status "story-smoke GET /health -> 200 $("$PY" -c 'import json,sys; b=json.load(open(sys.argv[1])); print("model=%s revision=%s label=%r" % (b["model"], b["model_revision"][:12], b["label"]))' "$body")"

  # One real story. 200 (a story) and 422 with status generation_failed (no attempt passed the checks)
  # both prove the model loaded, generated and was checked; the model's quality is the gate's job, not
  # the smoke test's, and this configuration returns a story for about 1 request in 5.
  code=$(curl -s -o "$body" -w '%{http_code}' --max-time 600 -H "Authorization: Bearer $token" \
    -H 'Content-Type: application/json' --data @"$HERE/smoke_story_request.json" "$url/story" || echo 000)
  if [[ "$code" == 200 ]] || { [[ "$code" == 422 ]] && grep -q '"generation_failed"' "$body"; }; then
    status "story-smoke POST /story -> $code $("$PY" -c 'import json,sys; b=json.load(open(sys.argv[1])); print("status=%s attempts=%d latency_s=%s" % (b["status"], len(b["attempts"]), b["latency_s"]))' "$body")"
    return 0
  fi
  status "story-smoke FAIL POST /story -> $code"; return 1
}

MODE=deploy; IMAGE=""
case "${1:-}" in
  --build-only) MODE=build ;;
  --image) IMAGE="${2:?--image needs an image}" ;;
  --print-bootstrap) MODE=bootstrap; IMAGE="${2:?--print-bootstrap needs an image}" ;;
  "") ;;
  *) echo "unknown argument: $1 (see the header of $0)" >&2; exit 2 ;;
esac

if [[ "$MODE" != build ]]; then
  load_choice
fi

if [[ "$MODE" == bootstrap ]]; then
  # Printed, never run: the first revision takes all traffic, which is a person's action.
  echo "gcloud run deploy $SERVICE --project $PROJECT --region $REGION --image $IMAGE \\"
  echo "  --set-env-vars '$(serving_env)' \\"
  echo "  ${SERVICE_FLAGS[*]}"
  exit 0
fi

[[ -z "$IMAGE" ]] && build
if [[ "$MODE" == build ]]; then
  echo "IMAGE: $IMAGE"
  exit 0
fi

ENV_VARS="$(serving_env)"
status "canary start image=$IMAGE choice_from=$CHOICE_SOURCE env=$ENV_VARS"
bash "$SCRIPTS/deploy_canary.sh" "$SERVICE" "$IMAGE" --set-env-vars "$ENV_VARS" "${SERVICE_FLAGS[@]}"
status "canary deployed revision=$(cat "$STATE_DIR/$SERVICE.canary") previous=$(cat "$STATE_DIR/$SERVICE.prev")"

if bash "$SCRIPTS/smoke_test.sh" "$SERVICE" canary && story_smoke; then
  status "SMOKE PASS revision=$(cat "$STATE_DIR/$SERVICE.canary") -- promote with promote.sh $SERVICE"
  echo "STORY_SMOKE_RESULT: PASS"
else
  status "SMOKE FAIL revision=$(cat "$STATE_DIR/$SERVICE.canary") -- the canary holds 0% traffic; nothing changed for callers"
  echo "STORY_SMOKE_RESULT: FAIL"
  exit 1
fi
