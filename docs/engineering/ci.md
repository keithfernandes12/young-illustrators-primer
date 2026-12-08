---
title: How CI works and the rules it enforces
type: engineering
created: 2026-10-25
updated: 2026-12-06
status: active
author: rishiparekh
tags: [ci, testing, github-actions, process, agents]
related: [ci-hardening, engineering-loop, review-checklist, documentation]
---

# How CI works and the rules it enforces

CI is the one check every change passes through, whoever wrote it — a person, an agent, or a person
who skipped the local hooks. This document says what runs, what blocks a merge, the principles
behind it, and the rules people and agents follow so CI stays trustworthy. Planned improvements are
tracked in `docs/plans/ci-hardening.md`; this file describes what is true now and is updated in the
same PR whenever that changes.

Each rule below is marked:
- **Enforced** — a check fails if it is broken.
- **Convention** — reviewers and the `review-pr` skill check it; no automated check yet.
- **Planned** — not in place yet; the plan slice that adds it is named.

## What runs today

| Workflow / job | Runs on | What it checks | Blocks merge? |
|---|---|---|---|
| `ci.yml` / `test` | every PR, every push to `main` | `pip install -e ".[dev,demo]"`, then `ruff check .` → `mypy src` → `pytest` (includes the hook tests, the no-GCS guard, the docs frontmatter check and `tests/app/`, which skips itself without the `demo` extra) | after `protect-main` requires it (framework plan, S3) |
| `pr-rules.yml` / `pr-rules` | PR opened, edited, new commits | PR title and every commit subject match `type(scope): summary (KAN-<n>)`; PR body has a Jira key. Commits from before the format existed (up to `6240f42`, see `PRE_FORMAT_TIP` in `scripts/check_pr.py`) are not checked | same |
| `checks-by-type.yml` / one job per file type | PRs and pushes to `main` that touch that type; everything on Mondays, on a manual run and when `checks-by-type.yml` itself changes | see [checks-by-type](#checks-by-type) below | no: warn-only (`continue-on-error`) on PRs, pushes and manual runs until its findings are fixed (principle 11); the Monday run fails on anything outside the known-red list (see below) |
| `speech-deploy.yml` / `test`, `canary` | pushes to `main` touching `src/primer/speech/**`, `infra/speech/**`, `pyproject.toml` or the shared modules speech imports; a manual run on `main` | `pytest tests/speech`, then `infra/speech/deploy_asr.sh`: the `production` model on a push (a code change), `candidate` or `production` by hand, as a named `yip-asr` revision tagged `canary` at 0% traffic, smoke-tested. Offers a revision for promotion only on `SMOKE_RESULT: PASS`. Never moves traffic | no: a deploy, not a gate |
| `speech-promote.yml` / `gate`, `promote` | a person, by hand, naming a revision and its model version | fails closed unless `yip-asr-production` exists with required reviewers and the revision's passed smoke test is logged; a different person approves; the shared promote script moves traffic to that exact revision, then `register.py --promote` moves MLflow's `production` alias | no |
| `speech-monitor.yml` / `check`, `holdout` | daily; the hold-out on Mondays | drift and decay on 7 days of `yip-asr` request logs against the serving model's own baseline; on a model breach, one retraining request by email per week. Nothing retrains or deploys | no |
| `story-deploy.yml` / `test`, `deploy`, `promote` | pushes to `main` that touch what the yip-story image holds (`src/primer/story/**` but not its `.md` files, `src/primer/safety/interface.py`, `src/primer/__init__.py`, `pyproject.toml`); a person's manual run; called by `story-monitor.yml` | story tests, then build → 0% canary → smoke test; `promote` waits for a reviewer on the `yip-story` environment | no: it runs after merge and deploys; see [Deploys that move traffic](#deploys-that-move-traffic) |
| `story-monitor.yml` / `drift`, `retrain`, `redeploy` | daily schedule; a person's manual run | yip-story drift and decay; on a trigger, re-runs the story grid on CPU (re-selection among pinned models, not training) and *proposes* a configuration that beats production, which then waits for the same approval | no: scheduled |

The full suite takes about 13 seconds, so `ci.yml` runs everything on every PR; there is no
"only affected tests" selection and none is needed at this size. Only the extra jobs in
`checks-by-type.yml` are path-gated, because each needs a heavy install (Airflow, torch, Docker
builds).

## checks-by-type

`ci.yml` covers Python. `checks-by-type.yml` covers the other file types in the repository, plus
the code `ci.yml` cannot reach, because its install carries none of the model extras. A first `changes` job lists what
a push touched (`dorny/paths-filter`), and each job below runs only for its own type. A change to
`checks-by-type.yml` itself runs every job, so a PR that edits the workflow tests what it edits.
Every job except `changes` is warn-only on PRs, pushes and manual runs: it reports on the PR but
does not fail the run. `changes` is not, because if it fails every other job is skipped. On the
Monday run the same jobs do fail the run, so a scheduled failure notifies instead of passing
silently. The one exception is a known-red list in `docker-build`: an image on it stays warn-only on
Mondays too, until the ticket that fixes it lands. The list is empty now that the drawing,
illustration and story images install their extras (KAN-106, KAN-143, KAN-146). CI changes go in
their own PR (see Changing CI), so after a Dockerfile fix merges, a CI-only PR removes its path from
the list; until then the smoke test prints a warning that a listed image passes.

These jobs cannot be made required one by one: a job skipped by its path filter never reports
(principle 2), and matrix job names change with the files and extras (principle 1). They become
blocking through the `ci-pass` summary job of ci-hardening S2, which must treat "skipped by the
filter" as passing and "skipped because `changes` failed" as failing. Once a job has run clean for a
week, remove its `continue-on-error` and, if S2 merges `checks-by-type.yml` into `ci.yml`, add it to
`ci-pass`'s needs; if `ci.yml` calls it as a reusable workflow instead, `ci-pass` needs the one
calling job and removing `continue-on-error` is enough (principle 11).

| Job | Runs when these change | What it checks | Run it locally |
|---|---|---|---|
| `workflows` | `.github/workflows/**` | actionlint, including shellcheck on every `run:` block | `docker run --rm -v "$PWD:/repo" -w /repo rhysd/actionlint:1.7.12` (CI pins it by digest) |
| `config` | `*.yml`, `*.yaml`, `*.json`, `*.dvc`, `.dvc/` | yamllint with `.yamllint.yaml` (syntax fails, style is relaxed); every JSON file parses | `pip install yamllint==1.38.0`, then `git ls-files -z -- '*.yml' '*.yaml' '*.dvc' ':!:.claude/**' \| xargs -0 yamllint` (not `yamllint .`, which also walks `.venv/`) |
| `shell` | `*.sh`, `*.bash`, `.githooks/` | `shellcheck -S warning` | `shellcheck -S warning <files>` |
| `hadolint` | a `Dockerfile` | hadolint; warnings are printed, errors fail | `docker run --rm -i hadolint/hadolint:v2.15.1 < <Dockerfile>` |
| `docker-build` | a `Dockerfile`; every image when `pyproject.toml`, `requirements.txt` or `.dockerignore` changes | builds the image (never pushes). Area images: `primer.<area>.train` (the ENTRYPOINT) imports and every package of the area's extra is installed, so an image built from `.[dev]` alone fails (KAN-106). Airflow: `import airflow, primer`. MLflow: `mlflow --version`. `app/Dockerfile` (not an area image) builds with `app/` as its context and renders its nginx config (`nginx -t`); see "Build context" below. Every run reads the build cache; only runs on `main` (pushes, the Monday run, a manual run from `main`) write it | `docker build -f <Dockerfile> .` |
| `compose` | `docker-compose*.y*ml`, `.env.example` | `docker compose config -q` for the Airflow stack (with and without the GCS override) and the nested stacks (`infra/mlflow`) | `docker compose --env-file .env.example -f docker-compose.yaml config -q` |
| `dags` | `dags/`, `src/primer/data/`, `configs/`, `infra/airflow/`, `tests/dags/`, `pyproject.toml` | `pytest tests/dags` on Python 3.12 with what `infra/airflow/Dockerfile` installs: `apache-airflow==3.3.2` under Airflow's constraints file, the image's lock `infra/airflow/requirements.txt`, then the package with `--no-deps`. The dev tools come after, constrained to the lock so they can't move a locked package; `tests/test_requirements.py` fails if the job and the image drift apart. `ci.yml` skips these tests because it does not install Airflow | `pip install "apache-airflow==3.3.2" -r infra/airflow/requirements.txt --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.3.2/constraints-3.12.txt`, then `pip install --no-deps -e .`, then `pip install "apache-airflow==3.3.2" -e ".[dev]" --constraint infra/airflow/requirements.txt && airflow db migrate && pytest tests/dags` (Linux/macOS; set `AIRFLOW_HOME` to a scratch folder) |
| `grants` | `alembic.ini`, `alembic/`, `src/primer/serving/`, `tests/serving/`, `pyproject.toml` | `pytest tests/serving/test_grants.py` against a `postgres:16` service: the request-serving role may write rows and may not drop a table, and a table created after the grants migration is reachable without a further grant. A step asserts the database is reachable **before** pytest runs, and the pytest step fails on any skip, because the Postgres-only tests skip themselves without a database and skips in a green job are the hole this closes (KAN-224) | bring up `infra/app/docker-compose.yml`, then `PRIMER_TEST_POSTGRES_URL=postgresql+psycopg://primer:primer@127.0.0.1:5433/primer pytest tests/serving/test_grants.py -rs` (5433 is the app stack's port; 5432 is often the Airflow stack's Postgres, and `127.0.0.1` rather than `localhost`, which hung on Windows) |
| `notebooks` | `*.ipynb` | committed without outputs (`nbstripout --verify`), so no child data or bucket listing lands in git | `nbstripout --verify <notebooks>` |
| `model-extras` | `pyproject.toml`, `src/primer/{drawing,illustration,speech,story}/`, the shared code they import (`primer.data`, `primer.evaluation`, `primer.safety`, `primer._git`), their tests and `tests/models/` | per extra (`drawing`, `sheet`, `consistency`, `illustration`, `story`, `speech`, `story-drift`): installs it on CPU torch (plus torchvision for `sheet` only; no torch for `story-drift`, whose Evidently needs pandas<3 and so is never beside the lock), imports every module of the area, runs the area's tests. A skipped test fails the job, because the tests `importorskip` the extra's packages. `HF_HUB_OFFLINE=1`, so nothing downloads weights (KAN-106) | `pip install --index-url https://download.pytorch.org/whl/cpu torch` (add `torchvision` for `sheet`; `torch==2.15.0` for `story`), `pip install -e ".[dev,<extra>]"` (for `story`, with `-c src/primer/story/constraints.txt`, the image's own pins, so the tests run on what ships), then `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest <tests> -rs` with `<tests>` `tests/drawing`, `tests/drawing/test_sheet.py`, `tests/models/test_consistency.py`, `tests/illustration`, `tests/story`, `tests/speech` or `tests/story_drift` (for `story-drift`, skip the torch line) |
| `terraform` | `*.tf` | `terraform fmt -check` and `validate` with no backend; never plans or applies | `terraform fmt -check -recursive` |
| `k8s` | `k8s/`, `infra/k8s/`, `*.k8s.yaml` | kubeconform, strict | `kubeconform -strict -summary <files>` |
| `frontend` | `app/` | when `app/package.json` exists: install, then `lint`, `test` and `build` if those scripts are defined | `cd app && npm ci && npm test` |

Terraform, Kubernetes and the frontend are not in the repository yet; their jobs check the first PR
that adds them.

### Build context

`docker-build` builds every Dockerfile with the repo root as its context, because the area images
and `docker-compose.yaml` expect it (they `COPY pyproject.toml`, `README.md` and `src/`). A
Dockerfile that is **not** an area image and copies only files beside itself needs its own
directory as the context instead. `app/Dockerfile` is the first (KAN-202): under the root context it
fails with `"/fonts": not found`, and prefixing its `COPY` paths with `app/` did not help while the
root `.dockerignore` excluded `app` to keep the Airflow build context small. That exclusion was
removed for `infra/serving/Dockerfile`, which copies the web app out of `app/` (KAN-136, #167): no
image uses `COPY . `, and the Airflow image copies only `pyproject.toml`, `README.md` and `src/`, so a
larger context changes nothing else. `app/Dockerfile` keeps its own directory as context regardless.

To add another such image: give it a context in `docker-build`'s `context:` expression, add a
`case` branch to its smoke test (an area image's `primer.<area>.train` check does not apply), and
keep the build command in the table's last column honest. Do not put a working image on the
known-red list to silence it: that excuses the image permanently and hides a real break later.

## Where each rule is enforced

A rule that matters is enforced in more than one place, because any single layer can be skipped:

| Layer | Catches | Can be skipped by |
|---|---|---|
| Agent guard hook (`.claude/hooks/guard_bash.py`) | agents merging, pushing to `main`, writing to the bucket, opening PRs without a Jira key | a person, or a session where the hook fails to start |
| Git hook (`.githooks/commit-msg`) | bad commit subjects, for everyone | a clone that never ran `git config core.hooksPath .githooks` |
| CI (`ci.yml`, `pr-rules.yml`) | failing tests, lint, types, bad titles/commits/bodies — whoever pushed | nothing, once required, unless a bypass actor is added to the ruleset (below) |
| Branch protection (`protect-main` ruleset) | **not applied** (checked 2026-12-02: no rulesets, `main` unprotected). As written it would require passing CI and another member's approval; see below | everyone, while it is not applied; once applied, nobody unless a bypass actor is added (an admin can edit or disable the ruleset, as the runbook's disable step does; GitHub's page does not address this) |

So local hooks give fast feedback; CI is what checks the rule. **Nothing on GitHub enforces it yet:**
until a ruleset is applied, a PR can merge with red CI, so the person merging checks that CI is green
on the latest commit. `.github/rulesets/protect-main.json` was written when a teammate's approval
gated every merge. Since 2026-12-02 the owner merges on a clean agent review round
(`docs/adrs/owner-merges-on-agent-review.md`), so before applying it an admin drops the
approval requirement (keeping required CI) or adds a bypass actor (a role or app here, not an
individual; teams are unavailable on a personal account), then updates this row and the conflict note in
`docs/runbooks/repository-protection.md`. A bypass skips the ruleset's rules, so assume it also
skips required CI; its two modes and who a Write or Admin role covers on this repository (partly
unverified) are in the ADR, Consequences.

## Principles

These come from a much larger production CI (about 110 workflows) and are kept here because they
hold at any size. Each says why, and how it applies here.

1. **Require one stable check name.** *Planned (ci-hardening S2).* Branch protection should require a
   single summary job (`ci-pass`) that waits for every other job and fails unless each one succeeded.
   Renaming a required check, or adding an OS to a matrix (which renames the job to
   `test (ubuntu-latest)`), otherwise leaves PRs waiting forever for a check that no longer exists.
2. **A skipped job must never count as passing when it should have run.** *Planned (S2).* On GitHub a
   skipped job looks green. The summary job treats "skipped because the step that decides what to run
   failed" as a failure.
3. **Cheapest checks first.** *Enforced.* `ruff` (seconds), then `mypy`, then `pytest`, so a formatting
   mistake fails fast instead of after the slowest step.
4. **Tests are hermetic: no network, no shared data, no clock or randomness they do not control.**
   - No GCS: *Enforced* (`tests/conftest.py` fails any test that opens a `gs://` filesystem).
   - No network: *Convention; planned marker (S4).*
   - Deterministic: *Convention.* The flaky CLEAR test failed 1 run in 40 because test spreadsheets
     embedded the time they were written; see `test_xlsx_bytes_is_deterministic`.
5. **Cancel superseded runs.** *Planned (S1).* Each push replaces the previous run for that branch.
6. **Least-privilege CI token; pinned actions; no untrusted code with secrets.** *Planned (S1, S3).*
   Workflows read the repo and nothing more unless a job needs more. Third-party actions are pinned to
   a commit, so a hijacked tag cannot run new code in CI. `pull_request_target` is never used with the
   PR's own code.
7. **Every job has a timeout.** *Enforced* (`timeout-minutes` on every job). A hang fails clearly.
8. **Reproducible installs.** *Partly.* pip downloads are cached; ruff is planned to be pinned (S1) and
   all dependencies locked (S8). Without that, a new release of any tool can turn CI red on unchanged
   code.
9. **Ratchet debt; do not demand zero.** *Available when needed.* If a rule cannot be met everywhere at
   once, record today's count and fail only increases. Today `mypy` and `ruff` are at zero, so they
   are plain gates.
10. **A fix comes with a test that fails without it.** *Convention; planned check (S6).*
11. **Roll out a new gate in warn-only mode first, then make it required.** *Convention.* Use
    `continue-on-error: true` (or a report-only script) for at least a week, fix what it finds, then
    remove it and make the check required. Until `ci-pass` is required in `protect-main`
    (ci-hardening S2), a job that always runs goes into the ruleset; after that, every job,
    path-gated or not, is made required through `ci-pass`, with no ruleset change: by adding it to
    `ci-pass`'s needs or, for a job in a workflow that `ci.yml` calls, by removing its
    `continue-on-error` (ci-hardening S2). A path-gated job (as in `checks-by-type.yml`) can only go
    that way, because a job its filter skips never reports (principles 1 and 2).
12. **Flaky tests are fixed or quarantined, never retried away.** *Convention.* A test that sometimes
    fails teaches everyone to ignore red builds.

## Deploys that move traffic

Agents never move traffic: the `deploy-cloud-run` skill and `.claude/hooks/guard_cloud.py` leave
promotion and rollback to a person. **`story-deploy.yml` promotes, but only after a person approves
it**. Diya decided this for KAN-39 on 2026-12-06, after PR #104's review: an earlier draft promoted on
a passing smoke test alone. Every traffic move still has a person behind it:

- **Who starts it.** It deploys only from `main` (a run started on another branch cannot sign in,
  because only `refs/heads/main` may act as the deploy account): after a reviewed and merged PR, a
  person's manual run, or `story-monitor.yml` proposing a re-selected configuration (nothing is trained) that beat production
  on the same requests.
  Agents must not start it or approve it, and the hooks refuse the direct forms. They are a guard
  against mistakes, not a sandbox: a call wrapped in `curl` with `gh auth token`, `xargs` or a
  `python -c` subprocess gets past them (PR #121 review F6; KAN-213 tracks closing those). The control
  that holds is the `yip-story` environment's required reviewers with self-review prevented, below.
  `guard_bash.py` refuses `gh workflow run`. It also refuses
  writes to the `.../dispatches`, `.../pending_deployments` and run or job re-run APIs, and the
  GraphQL deployment-review mutations (and any GraphQL call with `--input`). For the approval itself,
  it refuses the direct forms of every write under `.../environments/` and the GraphQL environment
  mutations; the same wrapped calls get past these too. Paths are matched ignoring case.
  `.claude/settings.json` also denies `gh workflow run`.
- **What runs unattended.** It authenticates as `yip-story-deployer` through Workload Identity
  Federation, with no key. That account is usable from `main` only, and its Cloud Run role is on the
  `yip-story` service alone. It deploys a **0%-traffic canary** with the shared `deploy_canary.sh`
  and smoke-tests that exact revision (`smoke_test.sh` plus a real `POST /story`). None of that moves
  traffic. `story-monitor.yml`'s unattended drift, retrain and record jobs sign in as
  `yip-story-monitor` instead, which reads logs, data and the production record and writes only the
  record: no role that deploys or moves traffic (PR #121 review F7; `setup_ci.sh` step 6/6).
- **The approval.** The `promote` job runs in the `yip-story` GitHub environment, which has **required
  reviewers** (DiyaKaswa11, keithfernandes12), prevents self-review and admits only `main`. It does
  not start until one of them approves it in the run, and not the person who triggered it: whoever
  merged or pushed cannot approve, and the author can if someone else merged, so two people still
  take part. Only then does it run the shared promotion script on the smoke-tested revision, which
  refuses if the canary tag has moved. A failed smoke test promotes nothing. The
  canary never held traffic, so nothing is rolled back.
- **The record follows what serves.** For a re-selected choice, `story-monitor.yml`'s `record` job
  writes the production record (which later push deploys read) only if the promoted revision still
  serves 100%, and only if the record is unchanged since it was read (a GCS generation
  precondition). So a delayed run cannot put an older choice back. A refused write is emailed, and
  the run shows red.

The environment is created by a person with repo admin (`src/primer/story/DEPLOY.md`, step 5)
**before** the PR that adds the workflow merges. GitHub would otherwise create it on the first run
with no reviewers, so `promote`'s first step reads the environment and stops unless it has required
reviewers **and** prevents self-review (PR #121 review T2): with the flag off, whoever triggered the run
could approve it, and the approval above would quietly stop being two people. The check is tested
from the workflow file itself, against a fake `gh` (`tests/test_story_workflows.py`). A new workflow that moves traffic needs the same: an environment with required
reviewers, that check, and an entry here.

## Rules for developers and agents

### Before marking a PR ready

- Run what CI runs: `ruff check .`, `mypy src`, `pytest`. All must pass locally.
- A red CI run on the PR's latest commit means not ready, whatever the cause.

### Writing tests

- No network calls and no real bucket in tests. Use the fake fetcher and the `store` fixture.
- No wall-clock time or randomness the test does not control. Fix the time, seed the random
  generator, or generate fixtures once and reuse them.
- No real children's data, names, drawings or audio in fixtures.
- A bug fix (`fix:` PR) includes a test that fails before the fix and passes after. Say so in the PR
  body ("the test fails on `main` with …"). If a test is genuinely impossible, say why.
- A test earns its place only if it would fail when the behaviour it covers is reverted.

### Never make CI green by weakening it

Each of these needs a reason in a comment and a reviewer's explicit agreement, and never goes in the
same PR as the code it unblocks:
- `pytest.mark.skip`, `xfail`, or deleting a failing test.
- `# type: ignore`, `# noqa`, or a new ruff/mypy exclusion.
- Lowering a threshold, removing a CI step, or adding `continue-on-error` to an existing gate.

### When CI is red

Use the `fix-ci` skill. In short:
1. Check the failing run is for the PR's **latest** commit (`gh pr checks <n>`). A cancelled run
   (superseded by a newer push) is not a failure.
2. Read the failing step's log (`gh run view <run-id> --log-failed`) before doing anything else.
3. Reproduce it locally with the same command. Fix the cause.
4. Never re-run a failed job hoping it passes (agents must ask before `gh run rerun`, set in
   `.claude/settings.json`). If a test fails only sometimes, it is flaky — follow the next section.

### Flaky tests

1. Prove it: run the test in a loop (`for i in $(seq 1 40); do pytest -q <test> || break; done`) and
   compare against `main`. If `main` also fails, the flake predates your change.
2. Find the cause (time, randomness, ordering, shared state, network) and fix it with a regression
   test that forces the bad condition, as `test_xlsx_bytes_is_deterministic` does.
3. If it cannot be fixed now: mark it `@pytest.mark.skip(reason="flaky: KAN-<n>")` in a PR of its own,
   with the Jira issue to fix it. Never leave a known-flaky test running.
4. Record the cause in `docs/solutions/` if it could recur elsewhere.

### Changing CI (`.github/`)

Workflow changes affect everyone and are owned in `.github/CODEOWNERS`.
- Put CI changes in their own PR, never in the same PR as the code they check (`AGENTS.md`). For
  example, a Dockerfile fix leaves `checks-by-type.yml`'s known-red list alone; a CI-only PR removes
  the entry after the fix merges.
- Keep job names stable; a required check that is renamed blocks every PR. Changing a required name
  needs the ruleset updated in the same change (admin).
- Every workflow sets `permissions:` (read-only unless a job needs more) and every job sets
  `timeout-minutes`.
- Pin third-party actions to a full commit SHA with the version as a comment
  (`uses: actions/checkout@<sha> # v4`).
- Pass event data to scripts through `env:`, never by writing `${{ github.event... }}` inside `run:`
  (a PR title can contain shell code).
- Never use `pull_request_target` to run the PR's code.
- New gates start warn-only (principle 11).
- Keep the CI commands identical to the local ones in `AGENTS.md`, so "passes locally" means
  "passes in CI".

### Deploys that reach Google Cloud

The speech workflows (above) are the first that act on the shared project rather than check code. The
rules they keep, each tested in `tests/test_speech_workflows.py`:

- **Only from `main`.** Every entry job checks `github.ref`, because a manual run can pick any branch,
  and the deployer identity itself is bound to `refs/heads/main`, so no other branch can use it. Every
  job is skipped until `setup_ci.sh` has set `GCP_ASR_DEPLOYER_SA`.
- **No keys.** They authenticate through the repository's Workload Identity pool as
  `yip-asr-deployer`, which `infra/speech/setup_ci.sh` (a person, once) scopes to the one service
  and the speech bucket prefixes, not the project-wide rights of `yip-ci`.
- **Traffic moves only after a person approves.** A deploy stops at a 0% canary;
  `speech-promote.yml` needs a reviewer on the `yip-asr-production` environment, who cannot be the
  person who started it, and fails closed if that environment is missing or has none (GitHub would
  otherwise create it unprotected). Agent sessions still cannot move traffic: `guard_cloud.py` refuses
  the promote script and dispatching these workflows or approving their deployments.

## Deliberately not adopted

These are useful in large organisations and cost more than they return here: a merge queue;
"affected-only" test selection for the Python suite (`checks-by-type.yml` path-gates only its
heavy installs); automatic bot approval; several ratchets with self-tests; separate
quality platforms (Sonar, Codecov, CodeQL together); AI classifiers that skip CI; tiered end-to-end
suites. Revisit if the suite takes more than about 10 minutes or the team grows.
