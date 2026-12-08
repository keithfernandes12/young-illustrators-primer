#!/usr/bin/env bash
# Deploy the read-aloud worker (yip-asr) to Cloud Run as a zero-traffic canary, end to end.
#
#   infra/speech/deploy_asr.sh                       # the model on the registry's `candidate` alias
#   infra/speech/deploy_asr.sh --alias production    # redeploy what is in production (e.g. after a code fix)
#   infra/speech/deploy_asr.sh --recognizer FILE     # a recognizer.json from disk instead of the registry
#   infra/speech/deploy_asr.sh --first ...           # the service's first revision; takes all traffic
#
# Steps, each logged as a DEPLOY_STATUS line to .local-data/deploy/yip-asr.deploy.log and to Cloud
# Logging (log name yip-deploy):
#   1. resolve  pull recognizer.json from the MLflow registry and check it against its hash tag
#   2. package  download the pinned weights, write and verify the manifest (src/primer/speech/artifact.py)
#   3. upload   copy the package to gs://yip-models/models/speech/<id>/, unless it is already there
#   4. build    Cloud Build: image yip-asr:<git sha>, then its immutable digest
#   5. render   infra/speech/prepare_service.py: all traffic stays on the serving revision
#   6. apply    gcloud run services replace: the new revision is tagged `canary` at 0%
#   7. smoke    src/primer/speech/release.py against the canary URL, checking the model hash
#
# A PERSON runs this: `run services replace` can move traffic, so the agent hook refuses it by name, and
# the script refuses to run inside an agent session (CLAUDECODE set) unless YIP_ALLOW_PROD=1. The name
# is unique on purpose: a hook matching "deploy.sh" by path could be stepped around with `cd`.
# The script never promotes. After SMOKE_RESULT: PASS a person runs the shared promote.sh, which moves
# traffic to the exact revision tested here, then moves MLflow's `production` alias to the same model
# version (both commands are printed at the end); rollback.sh moves traffic back. Needs gcloud signed
# in, and for --alias, MLFLOW_TRACKING_URI pointing at the shared server (docs/runbooks/mlflow-server.md).
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
SCRIPTS="$ROOT/.claude/skills/deploy-cloud-run/scripts"
export YIP_SHARED_PROJECT="${YIP_SHARED_PROJECT:-young-illustrators-primer}"
# shellcheck source=/dev/null
source "$SCRIPTS/_common.sh"   # PROJECT, REGION, G, STATE_DIR, PY, serving_revision, tagged_revision, tag_url

SERVICE=yip-asr
BUCKET="${YIP_MODEL_BUCKET:-yip-models}"
RUNTIME_SA="yip-asr@$PROJECT.iam.gserviceaccount.com"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="$PY"
ALIAS=candidate
RECOGNIZER=""
FIRST=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --alias) ALIAS="$2"; shift 2 ;;
    --recognizer) RECOGNIZER="$2"; shift 2 ;;
    --first) FIRST=1; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Hooks never see the gcloud calls inside a script, and a caller such as Python's subprocess never
# shows the hook a command at all, so the script checks for an agent session itself (review of #114, F8).
if [[ -n "${CLAUDECODE:-}" && "${YIP_ALLOW_PROD:-}" != 1 ]]; then
  echo "[yip-asr] refusing: this is an agent session (CLAUDECODE is set). A person runs the deploy from their own terminal." >&2
  exit 3
fi

# `--first` renders a service with no traffic block, so on an existing service `services replace` would
# route everything to a revision nobody tested. Only "the service does not exist" lets it through: any
# other answer, a permission error included, refuses.
if [[ $FIRST -eq 1 ]]; then
  if DESCRIBED="$(gcloud run services describe "$SERVICE" "${G[@]}" --format='value(metadata.name)' 2>&1)"; then
    echo "[yip-asr] refusing --first: $SERVICE already exists ($DESCRIBED); deploy a canary without --first" >&2
    exit 1
  elif ! grep -qi "cannot find service\|not found" <<<"$DESCRIBED"; then
    echo "[yip-asr] refusing --first: could not tell whether $SERVICE exists: $DESCRIBED" >&2
    exit 1
  fi
fi

GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD)"
# Everything the image copies (serve.Dockerfile), not only the speech folders (review of #114, F10).
if [[ -n "$(git -C "$ROOT" status --porcelain -- pyproject.toml README.md src infra/speech)" ]]; then
  echo "[yip-asr] refusing: pyproject.toml, README.md, src or infra/speech has uncommitted changes; the image would not match $GIT_SHA" >&2
  exit 1
fi
LOG="$STATE_DIR/$SERVICE.deploy.log"
RUN="$STATE_DIR/$SERVICE.$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"

status() { # status <step> <result> [detail]: one line to the local log, stdout and Cloud Logging
  local line
  line="DEPLOY_STATUS: $(date -u +%FT%TZ) $SERVICE step=$1 result=$2 git=$GIT_SHA ${3:-}"
  echo "$line" | tee -a "$LOG"
  gcloud logging write yip-deploy \
    "{\"service\":\"$SERVICE\",\"step\":\"$1\",\"result\":\"$2\",\"git_sha\":\"$GIT_SHA\",\"detail\":\"${3:-}\"}" \
    --payload-type=json --severity="$([[ $2 == failed ]] && echo ERROR || echo INFO)" \
    --project "$PROJECT" >/dev/null 2>&1 || true
}
STEP=start
trap 'status "$STEP" failed "see the output above"' ERR
value() { sed -n "s/^$1: //p" "$2" | tail -n 1; }   # value <KEY> <file>: read a KEY: value line
refuse() { echo "[yip-asr] preflight: $*" >&2; false; }

# Everything an earlier deploy failed on after minutes of work (6-7 Dec 2026), checked before
# anything is built or applied.
STEP=preflight
if [[ -z "$RECOGNIZER" ]]; then
  [[ -n "${MLFLOW_TRACKING_URI:-}" ]] \
    || refuse "set MLFLOW_TRACKING_URI to the MLflow tunnel (docs/runbooks/mlflow-server.md), or pass --recognizer FILE"
  curl -sf --max-time 10 "$MLFLOW_TRACKING_URI/health" >/dev/null \
    || refuse "MLflow does not answer at $MLFLOW_TRACKING_URI: open the tunnel (docs/runbooks/mlflow-server.md) and keep it open"
fi
gcloud auth print-access-token >/dev/null 2>&1 || refuse "gcloud is not signed in: run gcloud auth login"
# Cloud Build uploads what gcloud's ignore rules let through, not what git tracks. Without a
# .gcloudignore it read .gitignore's `data/*` as any `data` folder, the image had no
# src/primer/data, and the worker crashed on its first scored clip. The image copies these paths.
gcloud meta list-files-for-upload "$ROOT" | sort > "$RUN/upload-files.txt"
MISSING="$(git -C "$ROOT" ls-files -- src pyproject.toml README.md infra/speech | sort | comm -23 - "$RUN/upload-files.txt")"
if [[ -n "$MISSING" ]]; then
  echo "$MISSING" | head -20 >&2
  refuse "the build upload would leave out the tracked files above, which the image needs: fix .gcloudignore"
fi
status preflight ok "mlflow, gcloud sign-in, build upload"

STEP=resolve
MODEL_VERSION=""
if [[ -n "$RECOGNIZER" ]]; then
  CONFIG_SHA="$("$PYTHON" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$RECOGNIZER")"
  status resolve ok "source=file sha=$CONFIG_SHA"
else
  "$PYTHON" -m primer.speech.artifact resolve --alias "$ALIAS" --out "$RUN/registry" | tee "$RUN/resolve.txt"
  RECOGNIZER="$(value RECOGNIZER "$RUN/resolve.txt")"
  CONFIG_SHA="$(value MODEL_CONFIG_SHA256 "$RUN/resolve.txt")"
  MODEL_VERSION="$(value MODEL_VERSION "$RUN/resolve.txt")"
  status resolve ok "source=registry alias=$ALIAS version=$MODEL_VERSION sha=$CONFIG_SHA"
fi

STEP=package
PACKAGES="$ROOT/.local-data/speech/packages"
PACKAGE_ID="${CONFIG_SHA:0:16}"
if [[ -d "$PACKAGES/$PACKAGE_ID" ]]; then
  "$PYTHON" -m primer.speech.artifact verify "$PACKAGES/$PACKAGE_ID" | tee "$RUN/package.txt"
else
  "$PYTHON" -m primer.speech.artifact package --recognizer "$RECOGNIZER" --out "$PACKAGES" | tee "$RUN/package.txt"
fi
[[ "$(value MODEL_CONFIG_SHA256 "$RUN/package.txt")" == "$CONFIG_SHA" ]] || { echo "package hash differs from the registry's" >&2; false; }
status package ok "id=$PACKAGE_ID"

STEP=upload
PREFIX="models/speech/$PACKAGE_ID"
# "Not there" and "not allowed to look" are different answers: only the first may upload (#116-F15).
if LISTED="$(gcloud storage ls "gs://$BUCKET/$PREFIX/manifest.json" --project "$PROJECT" 2>&1)"; then
  # Already there: trust it only if it is exactly the manifest built here.
  gcloud storage cp "gs://$BUCKET/$PREFIX/manifest.json" "$RUN/remote-manifest.json" --project "$PROJECT"
  "$PYTHON" -m primer.speech.artifact compare "$PACKAGES/$PACKAGE_ID/manifest.json" "$RUN/remote-manifest.json" \
    || { echo "gs://$BUCKET/$PREFIX holds a different package under this id; refusing to mount it" >&2; false; }
  status upload skipped "gs://$BUCKET/$PREFIX already holds this exact package"
elif ! grep -qi "matched no objects\|not found\|404" <<<"$LISTED"; then
  echo "$LISTED" >&2
  echo "could not tell whether gs://$BUCKET/$PREFIX holds a package; refusing to upload over it" >&2
  false
else
  # The manifest goes last, so its presence means the package is complete.
  gcloud storage cp -r "$PACKAGES/$PACKAGE_ID/weights" "$PACKAGES/$PACKAGE_ID/recognizer.json" "gs://$BUCKET/$PREFIX/" --project "$PROJECT"
  gcloud storage cp "$PACKAGES/$PACKAGE_ID/manifest.json" "gs://$BUCKET/$PREFIX/manifest.json" --project "$PROJECT"
  status upload ok "gs://$BUCKET/$PREFIX"
fi

STEP=build
TAGGED="$REGION-docker.pkg.dev/$PROJECT/yip/$SERVICE:$GIT_SHA"
gcloud builds submit "$ROOT" --config "$ROOT/infra/speech/cloudbuild.yaml" \
  --substitutions "_IMAGE=$TAGGED,_GIT_SHA=$GIT_SHA" --project "$PROJECT" --region "$REGION"
DIGEST="$(gcloud artifacts docker images describe "$TAGGED" --project "$PROJECT" --format='value(image_summary.digest)')"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/yip/$SERVICE@$DIGEST"
status build ok "image=$IMAGE"

STEP=render
SPEC="$RUN/service.yaml"
if [[ $FIRST -eq 1 ]]; then
  MODE=(--first)
else
  PREV="$(serving_revision "$SERVICE")"
  [[ -n "$PREV" ]] || { echo "no revision serves $SERVICE; a person creates the first one with --first" >&2; false; }
  echo "$PREV" > "$STATE_DIR/$SERVICE.prev"
  # A name of its own, so an apply that makes no new revision fails rather than tagging the serving
  # one as the canary (review of #114, F11).
  SUFFIX="$GIT_SHA-$(date -u +%m%d%H%M%S)"
  REV="$SERVICE-$SUFFIX"
  MODE=(--canary-of "$PREV" --revision-suffix "$SUFFIX")
fi
"$PYTHON" "$ROOT/infra/speech/prepare_service.py" --image "$IMAGE" --config-sha256 "$CONFIG_SHA" \
  --service-account "$RUNTIME_SA" --model-bucket "$BUCKET" --model-prefix "$PREFIX" "${MODE[@]}" --out "$SPEC"
status render ok "spec=$SPEC ${MODE[*]}"

STEP=apply
gcloud run services replace "$SPEC" "${G[@]}"
if [[ $FIRST -eq 1 ]]; then
  URL="$(gcloud run services describe "$SERVICE" "${G[@]}" --format='value(status.url)')"
  status apply ok "first revision, all traffic"
else
  TAGGED_REV="$(tagged_revision "$SERVICE" canary)"
  [[ "$TAGGED_REV" == "$REV" ]] || { echo "the canary tag is on $TAGGED_REV, not the new revision $REV" >&2; false; }
  echo "$REV" > "$STATE_DIR/$SERVICE.canary"   # promote.sh moves traffic to exactly this revision
  URL="$(tag_url "$SERVICE" canary)"
  status apply ok "canary=$REV traffic=0% serving=$PREV"
fi

STEP=smoke
"$PYTHON" -m primer.speech.release --url "$URL" --expect-sha "$CONFIG_SHA" | tee "$RUN/smoke.txt"
# speech-promote.yml's gate looks for this line, with the revision's name, before it promotes (#116-F4).
status smoke ok "$(value SMOKE_RESULT "$RUN/smoke.txt") canary=${REV:-first} url=$URL"

trap - ERR
if [[ $FIRST -eq 1 ]]; then
  echo "[yip-asr] first revision live at $URL (private: callers need roles/run.invoker)"
else
  echo "[yip-asr] canary $REV passed the smoke test and serves no traffic. A person promotes it in two steps:"
  echo "  1. YIP_SHARED_PROJECT=$PROJECT bash $SCRIPTS/promote.sh $SERVICE $REV"
fi
# The registry must name the version that now serves, or the next registration compares against the
# old one and `--alias production` deploys it (review of #114, F9).
PROMOTE_VERSION="${MODEL_VERSION:-<the registry version of $RECOGNIZER>}"
if [[ $FIRST -eq 1 ]]; then
  echo "[yip-asr] it serves now, so record it as production in the registry:"
  echo "  $PYTHON -m primer.speech.register --promote $PROMOTE_VERSION --confirm"
else
  echo "  2. $PYTHON -m primer.speech.register --promote $PROMOTE_VERSION --confirm"
fi
