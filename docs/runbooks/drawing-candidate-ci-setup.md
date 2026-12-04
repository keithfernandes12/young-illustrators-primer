---
title: Set up GCP and GitHub so CI can compare and promote a drawing candidate
type: runbook
created: 2026-12-03
status: active
author: rishiparekh
tags: [drawing, ci, gcp, cloud-run, gpu, KAN-38]
related: [mvp-cloud-deploy, mlflow-server, model-development]
---

# Set up GCP and GitHub so CI can compare and promote a drawing candidate

## When to use it

This runbook unblocks `mvp-cloud-deploy` **S6j**: a GitHub Actions workflow that runs `python -m
primer.drawing.compare` (S6i) as a Cloud Run job on one L4 GPU. On a pass, the workflow promotes
the candidate, after the KAN-38 owner approves; on a fail, it blocks.

Every step here is **a person's**. Each one creates infrastructure, changes credentials or grants
access, and `guard_bash.py` / `guard_cloud.py` refuse these steps from an agent session. An agent
can prepare and check them; a person runs them.

**Do them in order:** each step depends on the ones before it. Step 6 is a decision, not a
command.

**Cost.** A comparison is a Cloud Run job, billed only while an execution runs. Each one costs
about **$0.35–0.47** (about 20 minutes on one L4). Storing the image and the weights while nothing
runs is **under $1 a month**. The figures and sources are in the plan's S6h–S6j section.

## Before you start

- **Your access:** owner or editor on `young-illustrators-primer`, and an admin of the GitHub
  repository.
- **Your tools:** `gcloud`, authenticated as yourself.
- **Name the project every time.** Every line below passes
  `--project=young-illustrators-primer`; the guard refuses a cloud write that doesn't.
- **Set these once in your shell.** In PowerShell, use `$env:NAME = "value"` instead of `export`.

  ```bash
  export PROJECT=young-illustrators-primer
  export REGION=us-central1
  export REPO=keithfernandes12/young-illustrators-primer
  export PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
  ```

- **Check every flag** against `gcloud <command> --help` before you run it. These lines were written
  on 2026-12-03 and checked against no live command.

## Steps

### 1. The artifact bucket (S1)

The candidate's weights go to `gs://$YIP_ARTIFACT_BUCKET/models/drawing/<run>/`
(`model-development.md`, "Registry and rollback"). **That bucket is S1's.** It is created by S1's
Terraform, which only a person applies. Don't create it by hand here.

- **Check it exists:**

  ```bash
  gcloud storage buckets list --project=$PROJECT --format='value(name)'
  ```

- **Expect:** a bucket beside `yip-mlflow-artifacts` and `young-illustrators-primer-data`. On
  2026-12-03 only those two existed.
- **This also unblocks S6h** (`register.py`), which the KAN-38 owner decided to build only once
  this bucket exists.

### 2. Artifact Registry, for the drawing image

On 2026-12-03 the Artifact Registry API was **not enabled** on the project.

1. **Enable the API:**

   ```bash
   gcloud services enable artifactregistry.googleapis.com --project=$PROJECT
   ```

2. **Create the repository** the conventions name (`yip`):

   ```bash
   gcloud artifacts repositories create yip --repository-format=docker \
     --location=$REGION --project=$PROJECT
   ```

**Expect:** `gcloud artifacts repositories list --project=$PROJECT` shows `yip`.

**Undo:**

```bash
gcloud artifacts repositories delete yip --location=$REGION --project=$PROJECT
```

That deletes every image in it. Disabling the API is a separate, later step.

### 3. The drawing image

`src/primer/drawing/Dockerfile` is still a **stub**: no CUDA base, and none of the area's
dependencies. Building it for real is its own code change, and pulling a CUDA base image is a
download the KAN-38 owner approves first. Once that change has merged:

```bash
gcloud auth configure-docker $REGION-docker.pkg.dev --project=$PROJECT
docker build -f src/primer/drawing/Dockerfile -t $REGION-docker.pkg.dev/$PROJECT/yip/drawing:$(git rev-parse --short HEAD) .
docker push $REGION-docker.pkg.dev/$PROJECT/yip/drawing:$(git rev-parse --short HEAD)
```

**Expect:** the tag listed under `gcloud artifacts docker images list
$REGION-docker.pkg.dev/$PROJECT/yip`.

### 4. Service accounts

- **`yip-eval-job`** is the job's own identity. It needs:
  - read on `young-illustrators-primer-data` (never write);
  - read on the artifact bucket's `models/drawing/`;
  - write on the outputs folder of that same bucket.
- **`yip-ci`** is what GitHub becomes. It needs to:
  - start an execution of the job;
  - act as `yip-eval-job`;
  - read the verdict back.

```bash
gcloud iam service-accounts create yip-eval-job --project=$PROJECT
gcloud iam service-accounts create yip-ci --project=$PROJECT
gcloud storage buckets add-iam-policy-binding gs://young-illustrators-primer-data \
  --member=serviceAccount:yip-eval-job@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectViewer
gcloud projects add-iam-policy-binding $PROJECT \
  --member=serviceAccount:yip-ci@$PROJECT.iam.gserviceaccount.com --role=roles/run.developer
gcloud iam service-accounts add-iam-policy-binding yip-eval-job@$PROJECT.iam.gserviceaccount.com \
  --member=serviceAccount:yip-ci@$PROJECT.iam.gserviceaccount.com --role=roles/iam.serviceAccountUser \
  --project=$PROJECT
```

Grant the artifact-bucket roles once step 1's bucket exists.

**Undo:** `gcloud iam service-accounts delete <email> --project=$PROJECT`. Remove the bindings first.

### 5. GitHub → GCP without a key: Workload Identity Federation

```bash
gcloud iam workload-identity-pools create github --location=global --project=$PROJECT
gcloud iam workload-identity-pools providers create-oidc github-repo --location=global \
  --workload-identity-pool=github --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository=='$REPO'" --project=$PROJECT
gcloud iam service-accounts add-iam-policy-binding yip-ci@$PROJECT.iam.gserviceaccount.com \
  --role=roles/iam.workloadIdentityUser --project=$PROJECT \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"
```

Then, in the GitHub repository's **Settings → Secrets and variables → Actions → Variables**, add:
- `GCP_WIF_PROVIDER` = `projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/providers/github-repo`
- `GCP_CI_SA` = `yip-ci@young-illustrators-primer.iam.gserviceaccount.com`

These are variables, not secrets: neither is a credential.

**The attribute condition** restricts the pool to this repository. Without it, any GitHub
repository could ask for tokens.

### 6. Decide how the job reaches MLflow

The server admits only IAP's range (`docs/runbooks/mlflow-server.md`, Network), so a Cloud Run
job has no path in. **The MLflow server's owner chooses one option** and records it there:

| Option | What changes | Cost or risk |
|---|---|---|
| **A. Direct VPC egress plus an internal rule** | The job runs on the VPC (`--network`, `--subnet` on the job), and one firewall rule admits that subnet to port 5000 on tag `mlflow`, at a priority above `deny-non-iap-mlflow` (lower than 900) | MLflow still has no login, so anything on that subnet can write to it. Keep the subnet to these jobs. |
| **B. The job logs nothing; a person does** | The job writes `verdict.json` and the charts to the artifact bucket; a person, with the tunnel open, logs them with `--mlflow` | No network change. Promotion waits for a person, which S6j's approval step already requires. |
| **C. An authenticating proxy in front of MLflow** | IAP for HTTPS, or a login proxy | The most work; it secures the server for every caller, not only this job. |

**Decided (the MLflow server's owner, 2026-12-04): option A**, with a dedicated subnet, not
`default`.

- **Why a dedicated subnet.** On 2026-12-04 the only subnet in us-central1 was `default`
  (`10.128.0.0/20`), shared by every VM in the project. Admitting it would let any of them write
  to MLflow, which has no login.
- **Why `10.20.0.0/26`.** It lies outside the default network's `10.128.0.0/9`, so
  `default-allow-internal` does not cover it and only the rule below admits it. `/26` is the
  smallest range the Cloud Run docs recommend for Direct VPC egress; check that against the current
  docs before running.
- **What the job connects to.** The MLflow VM's internal address, `10.128.0.2` on `default`, tag
  `mlflow`, read 2026-12-04. Re-read it before running, in case the VM was recreated:

  ```bash
  gcloud compute instances describe mlflow --zone=us-central1-a --project=$PROJECT \
    --format='value(networkInterfaces[0].networkIP)'
  ```

1. **The subnet, used by nothing but the eval job:**

   ```bash
   gcloud compute networks subnets create yip-eval --network=default --region=$REGION \
     --range=10.20.0.0/26 --project=$PROJECT
   ```

2. **One rule admitting only that range, only to MLflow's port.** It needs a priority between 800
   (`allow-iap-mlflow`) and 900 (`deny-non-iap-mlflow`), so it is checked before the deny:

   ```bash
   gcloud compute firewall-rules create allow-eval-mlflow --network=default --direction=INGRESS \
     --priority=850 --action=ALLOW --rules=tcp:5000 --source-ranges=10.20.0.0/26 \
     --target-tags=mlflow --project=$PROJECT
   ```

- **Expect:** `gcloud compute firewall-rules list --project=$PROJECT` shows `allow-eval-mlflow` at
  850, `10.20.0.0/26`, `mlflow`, `tcp:5000`, and the IAP and deny rules unchanged.
- **Record it** in `docs/runbooks/mlflow-server.md`, Network, which today says only IAP is
  admitted.
- **Undo:** delete the rule first, then the subnet. This closes MLflow to the job at once:

  ```bash
  gcloud compute firewall-rules delete allow-eval-mlflow --project=$PROJECT
  gcloud compute networks subnets delete yip-eval --region=$REGION --project=$PROJECT
  ```

- **The residual risk.** Anything that runs on `yip-eval` can write to MLflow. Keep the subnet
  for this one job, and run nothing else in it.

### 7. GPU quota

- **Check the quota.** In the Console: **IAM & Admin → Quotas**, Cloud Run, the L4 GPU quota
  without zonal redundancy, region `us-central1`.
- **What the docs say:** a project's first L4 deployment in a region is granted 3 automatically,
  "subject to availability", and us-central1 "might require a quota increase request". One
  comparison needs 1.
- **If it reads 0,** request an increase there.

### 8. The job definition

Use the template in `.claude/skills/train-vertex/SKILL.md` (`yip-eval`): one L4, at least 4 vCPU
and 16 GiB, and non-zonal redundancy, which GPU jobs require.

```bash
gcloud run jobs create yip-eval --project=$PROJECT --region=$REGION \
  --image=$REGION-docker.pkg.dev/$PROJECT/yip/drawing:<tag> --gpu=1 --gpu-type=nvidia-l4 \
  --no-gpu-zonal-redundancy --cpu=4 --memory=16Gi --max-retries=0 --task-timeout=3600 \
  --service-account=yip-eval-job@$PROJECT.iam.gserviceaccount.com \
  --network=default --subnet=yip-eval --vpc-egress=private-ranges-only \
  --set-env-vars=MLFLOW_TRACKING_URI=http://10.128.0.2:5000,MLFLOW_EXPERIMENT_NAME=yip-drawing
```

- **Network (step 6, option A).** `--network` and `--subnet` put the job on `yip-eval`.
  `--vpc-egress=private-ranges-only` sends only private addresses (MLflow) through the VPC; Hugging
  Face and Google APIs still go out directly.
- **Re-check MLflow's address** with step 6's command before creating the job.
- **A defined job costs nothing until it is executed.** Only S6j's workflow executes it.
- **`--max-retries=0`:** a failed comparison is read, not retried.
- **Undo:**

  ```bash
  gcloud run jobs delete yip-eval --region=$REGION --project=$PROJECT
  ```

### 9. The approval gate and the notification, in GitHub

1. **The environment.** Under **Settings → Environments**, create **`drawing-promotion`**, with
   **Required reviewers** set to the KAN-38 owner. S6j's promote step runs in this environment, so
   nothing is promoted without that click.
2. **Email.** GitHub emails the person who triggered a run when it fails. Each person who must hear
   about passes as well sets that in their own notification settings (**Settings → Notifications →
   Actions**). Cloud Monitoring email (S12) covers serving, not this workflow.

## If something goes wrong

- **Every create above can be undone** with the matching `delete`. Remove IAM bindings before
  deleting a service account, and delete the job before the image it runs.
- **Three steps cannot be cleanly undone:**
  - **an image pushed to a public mirror by mistake** (`yip` is private by default, so keep it so);
  - **a firewall change under option A** while MLflow has no login: anything that reached port 5000
    in the meantime could have written runs. Read the experiment's recent runs after removing the
    rule;
  - **a quota increase,** which stays granted; it costs nothing unused.
- **If a job execution hangs,** stop it rather than wait for its timeout, because it is billed while
  it runs:

  ```bash
  gcloud run jobs executions cancel <execution> --region=$REGION --project=$PROJECT
  ```
