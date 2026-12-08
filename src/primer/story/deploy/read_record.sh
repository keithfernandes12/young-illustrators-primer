#!/usr/bin/env bash
# Read the story production record, telling "there is none" from "it could not be read".
#
#   bash src/primer/story/deploy/read_record.sh <record gs:// URI> <project> <out file>
#
# Exit 0 and print `RECORD_SOURCE: record` with the record written to <out file>: a retrained choice
# was promoted and recorded.
# Exit 0 and print `RECORD_SOURCE: none` with <out file> removed: no record, which is right until the
# first retrained choice is promoted, so the caller falls back to configs/story_serve.yaml.
# Exit 1 on anything else (no permission, an expired token, a network error, a failed copy). Treating
# those as "no record" would quietly put the original choice back on a push deploy and make the
# monitor compare against a configuration that no longer serves (PR #104 review F26, #121 review F10).
#
# Limit: Cloud Storage answers a missing bucket with the same 404 as a missing object, so a wrong
# YIP_MODELS_BUCKET still reads as "none". Callers print the source so a person can see it.
set -euo pipefail

record="${1:?record URI}" project="${2:?project}" out="${3:?out file}"

rm -f "$out"   # never leave an earlier run's copy to be read as this run's answer
if ! err="$(gcloud storage objects describe "$record" --project "$project" --format=none 2>&1)"; then
  # Only gcloud's missing-object answer, as seen live on 2026-12-07 ("gs://... not found: 404."). A
  # looser "404" or "not found" would also match "default credentials were not found" or a missing
  # project, and read a broken sign-in as "no record" (PR #121 review, follow-up of F10).
  if [[ "$err" == *"not found: 404"* ]]; then
    echo "RECORD_SOURCE: none"
    exit 0
  fi
  echo "read_record: cannot tell whether $record exists, so stopping rather than assume it does not:" >&2
  echo "$err" >&2
  exit 1
fi
if ! gcloud storage cp "$record" "$out" --project "$project" >/dev/null; then
  echo "read_record: $record exists but could not be copied; stopping" >&2
  rm -f "$out"
  exit 1
fi
echo "RECORD_SOURCE: record"
