---
name: train-vertex
description: Launch, monitor, and evaluate training/fine-tuning jobs for Young Illustrator's Primer on Google Cloud (Vertex AI custom jobs or Cloud Run GPU jobs). Use for the story LLM LoRA, drawing recognizer fine-tune, readability scorer, safety classifier, and any hyperparameter sweep; when a /goal asks to "train until the golden gate passes"; or when checking a running job. Always logs to MLflow, records the DVC data version, and finishes with golden-gate.
---

# Train on Vertex AI

Repo skills: `verify`, `golden-gate`, `freeze-dataset-version`.

Nothing else is vendored here. Six skills were previously named as vendored -- `trl-training`,
`huggingface-vision-trainer`, `mlflow-onboarding`, `mlflow-trace-instrumentation`,
`agent-platform-model-registry` and `gcloud` -- and they are **not in this repository**. They are
optional user-level installs from the loop kit's tutorial; treat them as absent. What this skill
actually needs from them is inlined:

- **Validate before you run.** `gcloud help <command>` on every leaf command first. Flag names on
  the AI and Run surfaces change between releases, and a wrong flag on a GPU job costs credits.
- **LoRA/SFT shape.** 1-3B LoRA with 4-bit or bf16 plus gradient checkpointing; see the machine
  guidance below for what that fits on.
- **MLflow.** The tags, params and artifacts every run must log are listed under *Every run must*
  in this file, and in `docs/engineering/model-development.md`. That is the whole contract.
- **Registry.** Aliases are `candidate`, `production` and `rollback`; `register.py` in each area
  writes them. Only a gate-passing, reproducible run may be registered
  (`docs/adrs/bounded-local-training-for-agents.md`).

## Before launching anything

1. `python .claude/skills/verify/scripts/verify.py` passes.
2. Run a CPU smoke test with a tiny model and about 20 examples
   (`python -m primer.story.train --config configs/story_lora.yaml --smoke`). This is a
   seconds-long import-and-one-step check, not training. A job that crashes in step 1 on a GPU
   costs real credits, so it comes before every launch whoever is launching.

   An agent session may go further **locally**: bounded local training is allowed by
   `docs/adrs/bounded-local-training-for-agents.md`, within the area's `max_steps` and a 30-minute
   wall clock, on the machine the session runs on. That is for proving the wiring — whether the
   loss moves at all — not for producing a number anyone quotes. What an agent may not do, here or
   anywhere, is start a job in the cloud.
3. The training data is a frozen dataset version (`primer-data versions`; freezing is the
   `freeze-dataset-version` skill and a person runs the bucket write). Never train on unfrozen data.
4. Write the hypothesis for this run in the model's plan under "Verified facts" once it is checked.

Jobs run in **your own** project, `$YIP_COMPUTE_PROJECT`, burning your own credits. Everything
durable -- the data bucket, Artifact Registry, the models bucket and MLflow -- is in the shared
team project, `$YIP_SHARED_PROJECT` (`docs/engineering/model-development.md` section 6). Keeping
compute personal is what makes consolidation a one-line change later. The project owner has made two
exceptions, both of which run in the shared project: the drawing CI eval job (`yip-eval`), and the
drawing model's registered Vertex run (as `yip-trainer`). Both are recorded in
`docs/runbooks/drawing-candidate-ci-setup.md`, step 1. Make no other exception without the owner.

## Option A: Vertex AI custom job (preferred for training)

Write `infra/vertex/<run>.yaml` (template in `job_template.yaml` next to this file), then (the
drawing registered run is the exception: its commands name `$YIP_SHARED_PROJECT`, as
`docs/runbooks/drawing-vertex-training.md` gives them):

```bash
gcloud help ai custom-jobs create        # validate flags first, per the gcloud skill
gcloud ai custom-jobs create \
  --project "$YIP_COMPUTE_PROJECT" --region "${YIP_REGION:-us-central1}" \
  --display-name "story-lora-$(git rev-parse --short HEAD)" \
  --config infra/vertex/<run>.yaml
gcloud ai custom-jobs list --project "$YIP_COMPUTE_PROJECT" --region "${YIP_REGION:-us-central1}" --limit 5
gcloud ai custom-jobs stream-logs <JOB_ID> --project "$YIP_COMPUTE_PROJECT" --region "${YIP_REGION:-us-central1}"
```

Machine guidance: 1–3B LoRA fits on `g2-standard-8` + 1x `NVIDIA_L4` (24 GB) with 4-bit or
bf16 + gradient checkpointing. Use Spot scheduling when the job checkpoints to GCS every N
steps and can resume; confirm the current field name with `gcloud help ai custom-jobs create`
and the Vertex docs before relying on it. Check GPU quota in the region first.

## Option B: Cloud Run GPU job (short evals, batch illustration, small fine-tunes)

The example below is for your own compute project. The drawing CI eval job named `yip-eval` is the
exception: it runs in `$YIP_SHARED_PROJECT`, set up by `docs/runbooks/drawing-candidate-ci-setup.md`.

```bash
gcloud run jobs create yip-eval --project "$YIP_COMPUTE_PROJECT" --region "${YIP_REGION:-us-central1}" \
  --image "$IMAGE" --gpu 1 --gpu-type nvidia-l4 --cpu 8 --memory 32Gi \
  --no-gpu-zonal-redundancy --task-timeout 3600 --max-retries 0
gcloud run jobs execute yip-eval --project "$YIP_COMPUTE_PROJECT" --region "${YIP_REGION:-us-central1}" --wait
```

## Every run must

- Set `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME=yip-<component>`; log params, metrics,
  the git SHA, and `data_version` (the frozen version tag, e.g. `v1`).
- Write checkpoints and final adapters to a separate models bucket
  (`gs://$YIP_ARTIFACT_BUCKET/models/<component>/<run>/`), never into `gs://young-illustrators-primer-data`.
  The job's service account writes; the agent session does not.
- Finish with `golden-gate` on the golden split. Only a `GATE_RESULT: PASS` run may be
  registered as `candidate` in MLflow / Vertex Model Registry.
- A registration also has to be reproducible, per
  `docs/adrs/bounded-local-training-for-agents.md`: the run came from this area's container, on
  Vertex AI, against the frozen data version, logged to the shared MLflow with the tags above.
  A laptop run can motivate a registration; it cannot be one. **Launching the job is a person's
  action** — an agent prepares the config and stops.
- Record the result (run id, metrics, cost estimate, pass/fail, next idea) as a dated Verified fact in the plan.

## Loop budget rules

- **An agent session launches nothing in the cloud.**
  `docs/adrs/bounded-local-training-for-agents.md`: a Vertex or Cloud Run job is a person's
  action. Prepare the config, print the command, and hand it to a person. A capped local run to
  check the wiring first is allowed, and makes the handover worth more.
- For the person running them: at most 1 GPU job per component at a time, and at most
  `YIP_MAX_TRAIN_JOBS` (default 4) launches per goal, so a bad hypothesis cannot quietly spend
  a week of credits.
- Never cancel or delete another person's job. Never change thresholds to make a run pass.
