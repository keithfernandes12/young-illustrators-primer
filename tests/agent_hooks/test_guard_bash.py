"""The Bash guard refuses what AGENTS.md says agents must not do, and allows ordinary work."""

import io
import json

import pytest

GOOD_PR = ("gh pr create --draft --label agent-authored --label needs-reviewer "
           "--title \"feat(data): add source (KAN-42)\" --body-file body.md")

REFUSED = [
    # Merging, in any spelling
    "gh pr merge 3",
    "gh pr merge 3 --squash --delete-branch",
    "gh -R keithfernandes12/young-illustrators-primer pr merge 3",
    "git status && gh pr merge 3",
    "x=$(gh pr merge 3)",
    "bash -c 'gh pr merge 3'",
    # Other repositories
    "gh pr list -R someone/else",
    "gh pr list --repo=https://github.com/someone/else",
    "gh api repos/someone/else/pulls",
    "gh repo clone someone/else",
    "gh repo delete keithfernandes12/young-illustrators-primer --yes",
    "gh issue create --title x --body y",
    # Starting a workflow run or approving a deployment: how a deploy workflow reaches traffic
    "gh workflow run story-deploy.yml",
    "gh workflow run story-monitor.yml -f force_retrain=true",
    "gh -R keithfernandes12/young-illustrators-primer workflow run story-deploy.yml --ref main",
    "bash -c 'gh workflow run story-deploy.yml'",
    (
        "gh api -X POST "
        "repos/keithfernandes12/young-illustrators-primer/actions/workflows/story-deploy.yml/dispatches -f "
        "ref=main"
    ),
    "gh api repos/{owner}/{repo}/actions/workflows/123/dispatches -f ref=main",
    "gh api repos/keithfernandes12/young-illustrators-primer/dispatches -f event_type=deploy",
    (
        "gh api repos/{owner}/{repo}/actions/runs/42/pending_deployments -F environment_ids[]=1 -f "
        "state=approved -f comment=ok"
    ),
    "gh api --method=POST repos/{owner}/{repo}/actions/runs/42/pending_deployments --input approve.json",
    "gh api -X POST repos/{owner}/{repo}/actions/runs/42/rerun",
    # ...in the spellings an independent review got past the first version with
    "gh api repos/{owner}/{repo}/actions/workflows/1/dispatches -fref=main",
    "gh api repos/{owner}/{repo}/actions/runs/42/pending_deployments -Fenvironment_ids[]=1 -fstate=approved",
    "gh api 'repos/{owner}/{repo}/actions/workflows/1/dispatches?' -f ref=main",
    "gh api repos/{owner}/{repo}/actions/workflows/1/dispatches#x -f ref=main",
    "gh api -XPOST repos/{owner}/{repo}/actions/runs/42/rerun",
    "gh api repos/{owner}/{repo}/actions/jobs/7/rerun -X POST",
    "gh api repos/{owner}/{repo}/actions/runs/42/rerun-failed-jobs --method POST",
    (
        'gh api graphql -f query=\'mutation '
        '{ approveDeployments(input: {workflowRunId: "x", environmentIds: ["y"]}) { clientMutationId } }\''
    ),
    "gh api graphql -F query=@missing-query.graphql",
    # ...and in the spellings Keith's review of #121 got past (#121-F1, F2)
    "gh api graphql --input approve.json",
    # ...and the environment mutations (#121-T1): an environment's reviewers are the approval
    "gh api graphql -f query='mutation { deleteEnvironment(input: {id: \"E\"}) { clientMutationId } }'",
    (
        "gh api graphql -f query='mutation "
        "{ updateEnvironment(input: {environmentId: \"E\", reviewers: []}) { clientMutationId } }'"
    ),
    (
        'gh api graphql -f query=\'mutation '
        '{ createEnvironment(input: {repositoryId: "R", name: "yip-story"}) { environment { id } } }\''
    ),
    "gh api graphql -F query='mutation { UPDATEENVIRONMENT(input: {}) { clientMutationId } }'",
    "gh api graphql --input=approve.json",
    "gh api graphql --input -",
    "gh api /graphql -f query='mutation { approveDeployments(input: {}) { clientMutationId } }'",
    "gh api repos/{owner}/{repo}/actions/workflows/1/DISPATCHES -f ref=main",
    "gh api REPOS/{owner}/{repo}/Actions/Runs/42/Pending_Deployments -f state=approved",
    "gh api -X post repos/{owner}/{repo}/actions/runs/42/RERUN",
    "gh api -X DELETE repos/{owner}/{repo}/environments/yip-story",
    "gh api -X PUT repos/{owner}/{repo}/environments/yip-story -F wait_timer=0",
    (
        "gh api --method=put repos/keithfernandes12/young-illustrators-primer/environments/yip-story --input "
        "env.json"
    ),
    "gh api repos/{owner}/{repo}/environments/yip-story/deployment-branch-policies -f name=main",
    "gh api -X PATCH repos/{owner}/{repo}/ENVIRONMENTS/yip-story/variables/X -f value=1",
    "gh api -X DELETE 'repos/{owner}/{repo}/environments/yip-story?x=1'",
    # ...with a long value-taking flag before the path (Keith's review of 080dd69): its value was
    # read as the path, so the refusals above matched the wrong word
    (
        'gh api --header "Accept: application/vnd.github+json" -X POST '
        'repos/{owner}/{repo}/actions/workflows/1/dispatches -f ref=main'
    ),
    "gh api --cache 1h -X PUT repos/{owner}/{repo}/environments/yip-story -F wait_timer=0",
    (
        "gh api --preview nebula -X POST repos/{owner}/{repo}/actions/runs/42/pending_deployments -f "
        "state=approved"
    ),
    "gh api --hostname github.com -X POST repos/{owner}/{repo}/actions/runs/42/rerun",
    "gh api --cache 1h repos/someone/else/pulls",
    "gh api REPOS/someone-else/fork/pulls",
    # PR creation rules
    # A label written inside the title is not a label
    "gh pr create --draft --label needs-reviewer --title \"--label agent-authored\" --body-file body.md",
    "gh pr create --draft --label agent-authored --title \"--label needs-reviewer\" --body-file body.md",
    "gh pr create --body \"x\" --draft",
    "gh pr create --label agent-authored --label needs-reviewer --body-file body.md",
    "gh pr create --draft --label agent-authored --label needs-reviewer --body-file no-key.md",
    "gh pr create --draft --label needs-reviewer --body-file body.md",
    "gh pr create --draft --label agent-authored --body-file body.md",
    "gh pr create --draft --label agent-authored --label needs-reviewer --body-file missing.md",
    # Pushes
    "git push origin main",
    "git push origin HEAD:main",
    "git push origin feat/x:refs/heads/main",
    "git push -f origin feat/x",
    "git push -uf origin feat/x",
    "git push --force-with-lease origin feat/x",
    "git push origin +feat/x",
    "git push origin :feat/x",
    "git push --delete origin feat/x",
    "git push --tags",
    "git push origin data-v0.2",
    "git -C . push origin main",
    # Bucket writes through the pipeline
    "primer-data run tinystories",
    "primer-data ingest quickdraw --batch-size 2",
    "primer-data --data-uri gs://young-illustrators-primer-data run quickdraw",
    "primer-data --data-uri=gs://young-illustrators-primer-data preprocess clear_corpus",
    "PRIMER_DATA_URI=gs://young-illustrators-primer-data primer-data run tinystories",
    "primer-data version v0.2 -m \"new drawings\"",
    "cd src && primer-data run tinystories",
    "python -m primer.data.cli run tinystories",
    # Bucket writes through Google tools
    "gsutil cp file.txt gs://young-illustrators-primer-data/raw/x",
    "gsutil -m rm -r gs://young-illustrators-primer-data/raw",
    "gsutil mv gs://young-illustrators-primer-data/a ./a",
    "gcloud storage rm -r gs://young-illustrators-primer-data/raw",
    "gcloud storage cp ./x gs://young-illustrators-primer-data/x",
    "gcloud storage buckets update gs://young-illustrators-primer-data --no-versioning",
    "gcloud auth login",
    "gcloud auth application-default login",
    "gcloud run services delete api",
    "dvc push",
    "dvc gc -w",
    "dvc import-url gs://young-illustrators-primer-data/processed data/x",
    # Unparseable commands that touch guarded tools
    "gh pr merge \"3",
]

ALLOWED = [
    "pytest",
    "ruff check . && pytest -q",
    "git status && git diff",
    "git push -u origin feat/KAN-42-amateur-drawings",
    "git push origin HEAD",
    "git commit -m \"fix(data): handle empty batch (KAN-7)\"",
    GOOD_PR,
    "gh pr create --draft --label agent-authored,needs-reviewer --title t --body-file body.md",
    "gh pr create --draft --label agent-authored --reviewer someone --title t --body-file body.md",
    "gh pr view 3",
    "gh pr list",
    "gh pr diff 3 --repo keithfernandes12/young-illustrators-primer",
    "gh api repos/keithfernandes12/young-illustrators-primer/pulls",
    "gh api repos/{owner}/{repo}/pulls/3/comments --paginate",
    "gh api graphql -f query='{ viewer { login } }'",
    # Reading environments through GraphQL is fine
    (
        'gh api graphql -f '
        'query=\'{ repository(owner: "o", name: "r") { environments(first: 5) { nodes { name } } } }\''
    ),
    # Reading runs and what waits for approval is fine
    "gh api repos/{owner}/{repo}/actions/runs/42/pending_deployments",
    # Reading an environment, and its protection rules, is fine
    "gh api repos/{owner}/{repo}/environments",
    "gh api repos/{owner}/{repo}/environments/yip-story",
    (
        "gh api --header 'Accept: application/vnd.github+json' --cache 1h "
        "repos/{owner}/{repo}/environments/yip-story"
    ),
    "gh api -X GET repos/{owner}/{repo}/environments/yip-story/deployment-branch-policies",
    "gh workflow list",
    "gh workflow view story-deploy.yml",
    "gh run view 42",
    "gh repo view",
    "primer-data --data-uri .local-data run tinystories --batch-size 2",
    "PRIMER_DATA_URI=./tmp primer-data run clear_corpus",
    "primer-data sources",
    "primer-data versions",
    "gsutil ls gs://young-illustrators-primer-data/metadata/runs",
    "gsutil cp gs://young-illustrators-primer-data/metadata/runs/x.json ./x.json",
    "gcloud storage ls gs://young-illustrators-primer-data",
    "dvc status",
    "echo \"gh pr merge 3\"",
    "grep -rn 'git push origin main' docs",
]


@pytest.fixture
def workdir(tmp_path):
    (tmp_path / "body.md").write_text("## Jira\n- KAN-42\n", encoding="utf-8")
    (tmp_path / "no-key.md").write_text("## Jira\n- none\n", encoding="utf-8")
    return str(tmp_path)


def on_branch(name):
    return lambda cwd: name


@pytest.mark.parametrize("command", REFUSED)
def test_refused(guard, workdir, command):
    reason = guard.check_command(command, workdir, environ={}, branch_of=on_branch("feat/x"))
    assert reason, f"should be refused: {command}"


@pytest.mark.parametrize("command", ALLOWED)
def test_allowed(guard, workdir, command):
    reason = guard.check_command(command, workdir, environ={}, branch_of=on_branch("feat/x"))
    assert reason is None, f"should be allowed: {command} -> {reason}"


def test_pipeline_uses_local_default_from_environment(guard, workdir):
    environ = {"PRIMER_DATA_URI": ".local-data"}
    assert guard.check_command("primer-data run tinystories", workdir, environ=environ) is None


def test_pipeline_bucket_default_from_environment_is_refused(guard, workdir):
    environ = {"PRIMER_DATA_URI": "gs://young-illustrators-primer-data"}
    assert guard.check_command("primer-data run tinystories", workdir, environ=environ)


def test_bare_push_on_main_is_refused(guard, workdir):
    assert guard.check_command("git push", workdir, environ={}, branch_of=on_branch("main"))
    assert guard.check_command("git push origin HEAD", workdir, environ={}, branch_of=on_branch("main"))
    assert guard.check_command("git push", workdir, environ={}, branch_of=on_branch("feat/x")) is None


def test_main_exit_codes(guard, monkeypatch, capsys):
    def run(command):
        payload = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": "."}
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        return guard.main()

    assert run("gh pr merge 3") == 2
    assert "Agents never merge" in capsys.readouterr().err
    assert run("pytest") == 0


def test_other_tools_are_ignored(guard, monkeypatch):
    payload = {"tool_name": "Read", "tool_input": {"file_path": "x"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert guard.main() == 0
