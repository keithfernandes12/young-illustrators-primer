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

**Do them in order:** each step depends on the ones before it. Step 6 was decided on 2026-12-04
(option A); its commands are below.

**Git Bash only.** The commands use `$VAR`, `\` line continuations and `$(...)`, none of which
work in PowerShell.

**Cost.** A comparison is a Cloud Run job, billed only while an execution runs. Each one costs
about **$0.35–0.47** (about 20 minutes on one L4). Storing the image and the weights while nothing
runs is **under $1 a month**. The figures and sources are in the plan's S6h–S6j section.

## Before you start

- **Your access:** owner or editor on `young-illustrators-primer`, and an admin of the GitHub
  repository.
- **Your tools:** `gcloud`, authenticated as yourself.
- **Name the project every time.** Every line below passes
  `--project=young-illustrators-primer`; the guard refuses a cloud write that doesn't.
- **Set these once in your shell** (Git Bash):

  ```bash
  export PROJECT=young-illustrators-primer
  export REGION=us-central1
  export ARTIFACT_BUCKET=yip-models
  export REPO=keithfernandes12/young-illustrators-primer
  export PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
  ```

- **Check every flag** against `gcloud <command> --help` before you run it. These lines were written
  on 2026-12-03 and most were checked against no live command. Step 6's MLflow
  address was read on 2026-12-04, and nothing else in step 6 is applied. Step 4's training account
  and grants were applied and read back on 2026-12-04; the first real upload under them has not run.

## Steps

### 1. The artifact bucket (S1)

The candidate's weights go to `gs://$ARTIFACT_BUCKET/models/drawing/<run>/` (`gs://yip-models`;
`model-development.md`, "Registry and rollback"). **That bucket is S1's** to define in Terraform,
which only a person applies. This runbook does not create it; if S1's Terraform has not run, a
person has created it by hand (see below), and S1 must import it.

- **Check it exists:**

  ```bash
  gcloud storage buckets list --project=$PROJECT --format='value(name)'
  ```

- **Expect:** `yip-models` beside `yip-mlflow-artifacts` and `young-illustrators-primer-data`. On
  2026-12-03 only the other two existed; PR #85 records that a person created `yip-models` on
  2026-12-04. If so, S1's Terraform must import it rather than create it, and the same holds for
  the other resources steps 2, 4 and 5 create by hand (Artifact Registry `yip`, the service
  accounts, the Workload Identity pool), and the training resources step 4 records under "The
  training service account" (`yip-trainer`, its grants, and the enabled
  `aiplatform.googleapis.com`). **Decided 2026-12-04 (KAN-38 owner): Keith owns the
  Terraform (S1).** So Keith imports these hand-created resources into S1 rather than recreating
  them; tell him what a person created, and do not apply Terraform over them without him.
- **Project (decided 2026-12-04, KAN-38 owner): `yip-eval` lives in the shared project**,
  `young-illustrators-primer`, billed to the team, because the workflow runs under the repository's
  identity. This is an exception to `train-vertex`'s rule that jobs run in a member's
  `$YIP_COMPUTE_PROJECT`. The drawing registration run below is the only other one.
- **Project for the drawing registration run (decided 2026-12-04 by the project owner, at the
  launching member's request): the shared project too.** This is the Vertex AI custom job that
  `bounded-local-training-for-agents` clause 4 requires before a drawing model is registered: one
  hand-launched job, nothing on a schedule. It writes to `gs://yip-models`, which is already here.
  Every other Vertex training run still goes in a member's `$YIP_COMPUTE_PROJECT`. How to build
  the image, launch the job and log it to MLflow is `docs/runbooks/drawing-vertex-training.md`;
  its job spec is about 30 minutes on one `g2-standard-8` with one L4.
  The job's service account and its grants are under "The training service account" in step 4,
  and its quota is in step 7. **One L4, not a T4:** `train.py` stops every run at 30 minutes, and
  `drawing-vertex-training.md` says a T4 is too slow to finish inside that clock.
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

The drawing image's full build (CUDA wheels, the memory headroom it needs, a check on your GPU)
is in `docs/runbooks/drawing-vertex-training.md`, steps 1 and 2. The commands, from a clean
checkout, name the commit, because an installed package has no `.git`:

```bash
gcloud auth configure-docker $REGION-docker.pkg.dev --project=$PROJECT
docker build -f src/primer/drawing/Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) \
  -t $REGION-docker.pkg.dev/$PROJECT/yip/drawing:$(git rev-parse --short HEAD) .
docker push $REGION-docker.pkg.dev/$PROJECT/yip/drawing:$(git rev-parse --short HEAD)
```

**Expect:** the tag listed under `gcloud artifacts docker images list
$REGION-docker.pkg.dev/$PROJECT/yip`.

### 4. Service accounts

- **`yip-eval-job`** is the job's own identity. It needs:
  - read on `young-illustrators-primer-data` (never write);
  - read on the artifact bucket's `models/drawing/`;
  - write under `outputs/` of that same bucket. **This prefix is new to this runbook**; no other
    document names it. S6j decides how `compare`'s `--out-dir` reaches
    `outputs/drawing/<run>/` (uploaded or mounted).
- **`yip-ci`** is what GitHub becomes. It needs to:
  - start an execution of **the `yip-eval` job only**, not any other Cloud Run job or service (the
    serving gateway lives in the same project), pass it arguments, and read the execution's state;
  - act as `yip-eval-job`;
  - read the verdict back from `outputs/`.

  **Not granted here: promotion.** Promoting moves the aliases in `models/drawing/aliases.json`
  (S6h), which needs write on that prefix. The plan says CI promotes after the owner's approval;
  S6h's PR says a person runs it. Until the owner decides which, `yip-ci` has no write there. If CI
  promotes, add a write grant for `yip-ci` on `models/drawing/`, conditioned like the ones below.

IAM on a bucket is not folder-scoped, so "a folder" is an IAM condition on the object name prefix
(this needs uniform bucket-level access on the bucket; check that it is on).

```bash
gcloud iam service-accounts create yip-eval-job --project=$PROJECT
gcloud iam service-accounts create yip-ci --project=$PROJECT
gcloud storage buckets add-iam-policy-binding gs://young-illustrators-primer-data \
  --member=serviceAccount:yip-eval-job@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectViewer
gcloud iam service-accounts add-iam-policy-binding yip-eval-job@$PROJECT.iam.gserviceaccount.com \
  --member=serviceAccount:yip-ci@$PROJECT.iam.gserviceaccount.com --role=roles/iam.serviceAccountUser \
  --project=$PROJECT
```

Then, once step 1's bucket exists, the bucket roles, each limited to a prefix:

```bash
gcloud storage buckets add-iam-policy-binding gs://$ARTIFACT_BUCKET \
  --member=serviceAccount:yip-eval-job@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectViewer \
  --condition="expression=resource.name.startsWith('projects/_/buckets/$ARTIFACT_BUCKET/objects/models/drawing/'),title=read-drawing-models"
gcloud storage buckets add-iam-policy-binding gs://$ARTIFACT_BUCKET \
  --member=serviceAccount:yip-eval-job@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectUser \
  --condition="expression=resource.name.startsWith('projects/_/buckets/$ARTIFACT_BUCKET/objects/outputs/'),title=write-outputs"
gcloud storage buckets add-iam-policy-binding gs://$ARTIFACT_BUCKET \
  --member=serviceAccount:yip-ci@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectViewer \
  --condition="expression=resource.name.startsWith('projects/_/buckets/$ARTIFACT_BUCKET/objects/outputs/'),title=read-verdict"
```

**These grants allow reads and writes of exact object paths, not listing.** A condition on
`resource.name` does not match a bucket-level list call, so `gcloud storage ls` or a recursive copy
under the prefix is likely to be refused (403) even though `objectViewer` includes
`storage.objects.list`; this comes from how Cloud Storage conditions work and was not tested here.
S6i and S6h read named files (`aliases.json`, a run's `record.json`), which is why it can work. If a
step needs to list, add a clause on the `storage.googleapis.com/objectListPrefix` attribute, which
contains commas and so must go in a `--condition-from-file`; check the syntax against
`gcloud storage buckets add-iam-policy-binding --help` first.

The permission to start the job is granted in step 8, after the job exists, so that it names the job
and not the project.

**Undo:** `gcloud iam service-accounts delete <email> --project=$PROJECT`. Remove the bindings first.

#### The training service account (the registration run, not CI)

Step 1 puts the drawing registration run in this project. It runs as `yip-trainer`, which the
Vertex job spec, `infra/vertex/drawing-train-tuned.yaml`, names as its `serviceAccount`. **A person runs
the IAM grants** (`guard_cloud.py` refuses IAM writes); enabling the API and creating the account
need a person's go-ahead too. The first two blocks below were applied on 2026-12-04.

```bash
gcloud services enable aiplatform.googleapis.com --project=$PROJECT
gcloud iam service-accounts create yip-trainer --project=$PROJECT \
  --display-name="Vertex AI training jobs"
gcloud storage buckets add-iam-policy-binding gs://young-illustrators-primer-data \
  --member=serviceAccount:yip-trainer@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectViewer
gcloud projects add-iam-policy-binding $PROJECT \
  --member=serviceAccount:yip-trainer@$PROJECT.iam.gserviceaccount.com --role=roles/logging.logWriter
gcloud iam service-accounts add-iam-policy-binding yip-trainer@$PROJECT.iam.gserviceaccount.com \
  --member=user:<launching member's Google account> --role=roles/iam.serviceAccountUser --project=$PROJECT
```

**Then the `yip-models` grants (applied 2026-12-04).** The job only writes `runs/drawing/<run>/`.
Grant read on the bucket without a condition, because the upload checks whether a run's weights
already exist first, and a missing object can make the client list the bucket, which a
`resource.name` condition does not match (see above). Grant write only under the prefix. Never grant
`objectAdmin` on the whole bucket: it would let the training job overwrite
`models/drawing/aliases.json`, a write this step withholds even from `yip-ci` ("Not granted here:
promotion").

```bash
gcloud storage buckets add-iam-policy-binding gs://$ARTIFACT_BUCKET \
  --member=serviceAccount:yip-trainer@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectViewer
gcloud storage buckets add-iam-policy-binding gs://$ARTIFACT_BUCKET \
  --member=serviceAccount:yip-trainer@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectUser \
  --condition="expression=resource.name.startsWith('projects/_/buckets/$ARTIFACT_BUCKET/objects/runs/drawing/'),title=write-drawing-runs"
```

This has not been tested against a real upload. If the first job fails writing to `runs/drawing/`
with a 403, read the error before widening the grant.

**Then the launcher's grant (not applied).** Starting the job needs `aiplatform.customJobs.create`
in this project, which `roles/iam.serviceAccountUser` above does not carry. Unless the member
launching already holds Owner or Editor on the project (read `gcloud projects get-iam-policy
$PROJECT` first), a person grants `roles/aiplatform.user` to the same account. This was not
checked against live IAM.

```bash
gcloud projects add-iam-policy-binding $PROJECT \
  --member=user:<launching member's Google account> --role=roles/aiplatform.user
```

**History, not a step to repeat.** On 2026-12-04 the account was first given `objectAdmin` on the
whole of `gs://yip-models`, and the same day the two grants above replaced it. The command below
removed it; run it only if `get-iam-policy` still lists `yip-trainer` under `objectAdmin`, because
on a project that never had the grant it fails with "binding not found". It passes
`--condition=None`: once a policy holds a conditional binding, gcloud asks which binding a removal
means, and stops for an answer.

```bash
gcloud storage buckets remove-iam-policy-binding gs://$ARTIFACT_BUCKET \
  --member=serviceAccount:yip-trainer@$PROJECT.iam.gserviceaccount.com --role=roles/storage.objectAdmin \
  --condition=None
```

- **Expect:** `gcloud storage buckets get-iam-policy gs://$ARTIFACT_BUCKET` lists `yip-trainer`
  under `objectViewer`, and under `objectUser` with condition `write-drawing-runs`. It must not
  list it under `objectAdmin`. `gcloud iam service-accounts keys list --iam-account=yip-trainer@$PROJECT.iam.gserviceaccount.com --managed-by=user`
  prints nothing. Once the launcher's grant is applied, `gcloud projects get-iam-policy $PROJECT`
  lists the launching member under `roles/aiplatform.user` (or as Owner or Editor).
- **Undo:** remove each binding above with `remove-iam-policy-binding`, using the same member and
  role, and the same `--condition` where one was set (`--condition=None` for a binding without
  one). Remove the launcher's `roles/aiplatform.user` binding the same way. Then
  `gcloud iam service-accounts delete yip-trainer@$PROJECT.iam.gserviceaccount.com --project=$PROJECT`.
  Leave the API on: other jobs may use it, and it costs nothing while idle.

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
- `GCP_WIF_PROVIDER` = `projects/<number>/locations/global/workloadIdentityPools/github/providers/github-repo`,
  where `<number>` is the output of `echo $PROJECT_NUMBER` (GitHub does not expand shell variables)
- `GCP_CI_SA` = `yip-ci@young-illustrators-primer.iam.gserviceaccount.com`

These are variables, not secrets: neither is a credential.

**The attribute condition** restricts the pool to this repository. Without it, any GitHub
repository could ask for tokens.

**What it does not restrict.** Any branch or workflow in the repository can use the pool, and the
approval gate in step 9 covers only the promote step. So anyone who can push a workflow can start
the `yip-eval` job as `yip-ci` (a GPU bill, not a change to serving: `yip-ci` holds no project-level
Cloud Run role, only the job-level roles in step 8). To narrow it, add `&& assertion.ref=='refs/heads/main'` to the condition
(but then a pull-request run cannot authenticate), or bind `yip-ci` to the `drawing-promotion`
environment instead. Which one S6j needs depends on whether comparisons run on pull requests;
decide that when S6j is built.

### 6. Decide how the job reaches MLflow

The server admits only IAP's range (`docs/runbooks/mlflow-server.md`, Network), so a Cloud Run
job has no path in. Three options were weighed; the table is the rationale, and the decision is
below it:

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
  smallest range the Cloud Run docs allow for Direct VPC egress ("/26 or larger"); check that
  against the current docs before running. Also check that a **GPU** job supports Direct VPC egress:
  the GPU-jobs page does not mention it, so option A is untested for this job type. If it does not,
  fall back to option B.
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
- **The registration run's quota is a different one.** Vertex AI custom training has its own
  quota, separate from Cloud Run's: "Custom model training Nvidia L4 GPUs per region", region
  `us-central1`. It was requested from 0 to 1 on 2026-12-04 and granted: the Cloud Quotas API
  showed 1 granted on 2026-12-06. Granting it did not raise Cloud Run's L4 quota, which is still
  0. If a later request is refused, do not switch to a T4 (step 1 says why). Ask again, or try
  another region where `g2-standard-8` with an L4 is offered.

### 8. The job definition

Use the template in `.claude/skills/train-vertex/SKILL.md` (`yip-eval`): one L4, at least 4 vCPU
and 16 GiB, and non-zonal redundancy, which GPU jobs require.

```bash
gcloud run jobs create yip-eval --project=$PROJECT --region=$REGION \
  --image=$REGION-docker.pkg.dev/$PROJECT/yip/drawing:<tag> --gpu=1 --gpu-type=nvidia-l4 \
  --no-gpu-zonal-redundancy --cpu=4 --memory=16Gi --max-retries=0 --task-timeout=3600 \
  --service-account=yip-eval-job@$PROJECT.iam.gserviceaccount.com \
  --network=default --subnet=yip-eval --vpc-egress=private-ranges-only \
  --set-env-vars=MLFLOW_TRACKING_URI=http://10.128.0.2:5000,MLFLOW_EXPERIMENT_NAME=yip-drawing \
  --command=python --args=-m,primer.drawing.compare
```

- **What it runs.** The drawing image's ENTRYPOINT is `python -m` (it was a stub
  before the real Dockerfile), so `--command` and `--args` make a bare `gcloud run jobs execute yip-eval` run the comparison, not
  training. S6j passes the real flags per execution with `gcloud run jobs execute yip-eval
  --args=...`.
- **Let `yip-ci` start it, and only it.** The job exists now, so bind the permission to the job:

  ```bash
  gcloud run jobs add-iam-policy-binding yip-eval --region=$REGION --project=$PROJECT \
    --member=serviceAccount:yip-ci@$PROJECT.iam.gserviceaccount.com \
    --role=roles/run.jobsExecutorWithOverrides
  gcloud run jobs add-iam-policy-binding yip-eval --region=$REGION --project=$PROJECT \
    --member=serviceAccount:yip-ci@$PROJECT.iam.gserviceaccount.com --role=roles/run.viewer
  ```

  `roles/run.invoker` is not enough: it carries `run.jobs.run` only, without
  `run.jobs.runWithOverrides` (needed to pass `--args` per execution) or `run.executions.get`
  (needed to wait for or poll an execution). Per Google's Cloud Run roles reference, the first role
  adds the overrides and the second the read access; both are bound on this job, not the project.
  Confirm with `gcloud iam roles describe roles/run.jobsExecutorWithOverrides`.
- **The MLflow address is an ephemeral internal IP.** If the VM is recreated it changes. A static
  internal address or the VM's internal DNS name would remove that. That is a follow-up to open
  under KAN-38 (not opened yet); until then, re-read the address as above.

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
2. **Email.** GitHub emails only the person who triggered a run, and only about failures by
   default; it does not email other people about passes. What does reach the owner is the approval
   request: a run that waits on the `drawing-promotion` environment notifies its required
   reviewers. S6j's plan promises "emails the result either way"; that needs a step in the workflow
   itself (S6j's to build), or a person reading the run. Cloud Monitoring email (S12) covers
   serving, not this workflow.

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
