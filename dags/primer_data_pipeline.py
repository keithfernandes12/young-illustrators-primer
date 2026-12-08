"""
### Young Illustrator's Primer: data pipeline

One task group per data source, all running in parallel. Inside each group:

`ingest` → `validate` → `preprocess`

- **ingest** fetches the next batch into `raw/`. If the source has nothing new
  (an unchanged snapshot, or an incremental source that is fully ingested), the
  task is *skipped* and so are the rest of that source's tasks.
- **validate** runs the source's checks; a failed check fails the task, which
  stops that source before anything reaches `processed/`.
- **preprocess** cleans the batch into `processed/` in the dataset's schema.

`check_data` also runs once every source has finished: it profiles each processed
dataset (statistics saved to `metadata/profiles/`), validates it against its committed
schema with Great Expectations, and compares it with the previous profile for drift.
Schema errors fail the run; drift is reported as warnings. See `profiling.py`.

**Alerts:** a failed task, schema errors, and drift warnings are emailed to
`PRIMER_ALERT_EMAILS` and posted to Slack through `PRIMER_SLACK_WEBHOOK_URL` (see `alerts.py`;
each is off until it is set in `.env`).

`summarize` runs once every source has finished, whatever happened. It records
each source's outcome and row counts per dataset in `metadata/reports/`, then
**fails the run** if any source failed, naming which ones; a partial run still
leaves a report of what landed.

`bias_report` runs after `check_data` passes: it slices the processed data for bias
(`primer.data.bias`) and writes the report to `metadata/reports/bias/runs/<run id>/`.

**Freezing a version.** Give the run a `freeze_tag` (e.g. `v1.2`) and, once every
source succeeded and the data checks passed, `freeze_version` triggers the
`primer_freeze_version` DAG with that tag. That DAG records the version and writes its
reproducible bias report. Leave `freeze_tag` empty (the default) to freeze nothing.

Data goes to `PRIMER_DATA_URI` (a local folder by default; the bucket when the
GCS compose override is used). See `dags/README.md`.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, get_current_context, task, task_group

try:  # Airflow 3 task SDK
    from airflow.sdk.exceptions import AirflowFailException, AirflowSkipException
except ImportError:  # pragma: no cover - older Airflow
    from airflow.exceptions import AirflowFailException, AirflowSkipException

from primer.data import alerts, orchestration

log = logging.getLogger(__name__)

DEFAULT_SOURCES = list(orchestration.PIPELINE_SOURCES)
FREEZE_DAG_ID = "primer_freeze_version"
FREEZE_TAG_PATTERN = r"^(v[0-9]+(\.[0-9]+)*)?$"


class SourcesFailed(AirflowFailException):
    """``summarize`` failing the run because a source did; that source has already been emailed."""


def summarize_failure(context) -> None:
    """``summarize``'s failure callback: only log when it failed because a source did (no second
    email), but email when summarize itself broke (a store write, an unreadable parquet file)."""
    if isinstance(context.get("exception"), SourcesFailed):
        ti = context["ti"]
        log.error("Task failed: dag=%s task=%s run=%s try=%s error=%s", ti.dag_id, ti.task_id,
                  context.get("run_id"), ti.try_number, context.get("exception"))
    else:
        alerts.notify_task_failure(context)


@dag(
    dag_id="primer_data_pipeline",
    description="Ingest, validate, and preprocess every data source into the data root",
    schedule=None,  # triggered by hand for now; set e.g. "@weekly" once runs go to the bucket
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,  # incremental sources keep a position; two runs at once would race on it
    tags=["primer", "data"],
    doc_md=__doc__,
    default_args={
        "owner": "data-engineering",
        "retries": 0,
        "on_failure_callback": alerts.notify_task_failure,  # logs, emails, posts to Slack
    },
    params={
        "sources": Param(DEFAULT_SOURCES, type="array", items={"type": "string", "enum": DEFAULT_SOURCES},
                         description="Sources to run; the others are skipped."),
        "tinystories_batch_size": Param(2000, type="integer", minimum=1,
                                        description="Stories fetched per run."),
        "quickdraw_categories": Param(5, type="integer", minimum=1, maximum=345,
                                      description="Quick, Draw! categories fetched per run (of 345)."),
        # The freeze DAG's own pattern, plus empty for "don't freeze", so a bad tag fails at trigger time.
        "freeze_tag": Param("", type="string", pattern=FREEZE_TAG_PATTERN,
                            description="Freeze the result as this version (e.g. v1.2); empty: don't."),
        "freeze_message": Param("", type="string", description="What the frozen version contains"),
    },
)
def primer_data_pipeline():
    groups = []
    for key in orchestration.PIPELINE_SOURCES:

        @task_group(group_id=key, tooltip=f"ingest → validate → preprocess for {key}")
        def source_group(key: str = key):

            # Downloads are the only step that talks to the outside world, so only they retry.
            @task(retries=3, retry_delay=timedelta(minutes=1), retry_exponential_backoff=True,
                  execution_timeout=timedelta(hours=2))
            def ingest() -> str:
                params = get_current_context()["params"]
                if key not in params["sources"]:
                    raise AirflowSkipException(f"{key} not selected for this run")
                batch_size = {"tinystories": params["tinystories_batch_size"],
                              "quickdraw": params["quickdraw_categories"]}.get(key)
                batch_id = orchestration.ingest(key, batch_size)
                if batch_id is None:
                    raise AirflowSkipException(f"{key}: nothing new to ingest")
                return batch_id

            @task(execution_timeout=timedelta(minutes=30))
            def validate(batch_id: str) -> str:
                orchestration.validate(key, batch_id)
                return batch_id

            @task(retries=1, retry_delay=timedelta(minutes=1), execution_timeout=timedelta(hours=1))
            def preprocess(batch_id: str) -> None:
                orchestration.preprocess(key, batch_id)

            preprocess(validate(ingest()))

        groups.append(source_group())

    # Always runs, so every run leaves a report; then fails the run if any source failed.
    # The failed source task has already sent its alert, so that failure only logs (summarize_failure).
    @task(trigger_rule="all_done", on_failure_callback=summarize_failure)
    def summarize() -> dict:
        context = get_current_context()
        ti, run_id = context["ti"], context["run_id"]
        states = ti.get_task_states(dag_id=ti.dag_id, run_ids=[run_id]).get(run_id, {})
        report = orchestration.summarize(run_id, orchestration.source_outcomes(states))
        if report["failed"]:
            failed = ", ".join(
                f"{k} ({report['sources'][k]['stage'] or 'upstream'})" for k in report["failed"]
            )
            raise SourcesFailed(f"Sources failed: {failed}. Report: {report['report_uri']}")
        return report

    # Profiles and validates whatever data exists, even after a source failed; schema errors fail the run.
    @task(trigger_rule="all_done", execution_timeout=timedelta(minutes=30))
    def check_data() -> dict:
        report = orchestration.check_data(get_current_context()["run_id"])
        if report["errors"]:
            raise AirflowFailException(f"{report['errors']} data-check errors. "
                                       f"Report: {report.get('report_uri')}\n\n{report['summary']}")
        return {k: report[k] for k in ("errors", "warnings", "datasets")}

    # Only once the data checks pass: a report on data that failed its schema would mislead.
    @task(execution_timeout=timedelta(minutes=30))
    def bias_report() -> dict:
        return orchestration.bias_report(get_current_context()["run_id"])

    # A version is frozen only from a clean run: every source succeeded (summarize) and the data checks
    # and bias report passed. Without a freeze_tag this skips freeze_version and the run still succeeds.
    @task.short_circuit
    def freeze_requested() -> bool:
        tag = get_current_context()["params"]["freeze_tag"]
        log.info("Freezing the result as %s", tag or "nothing (no freeze_tag)")
        return bool(tag)

    freeze_version = TriggerDagRunOperator(
        task_id="freeze_version",
        trigger_dag_id=FREEZE_DAG_ID,
        conf={"tag": "{{ params.freeze_tag }}", "message": "{{ params.freeze_message }}"},
        wait_for_completion=False,  # the freeze DAG alerts on its own failures
    )

    summary = summarize()
    groups >> summary
    report = bias_report()
    groups >> check_data() >> report
    [summary, report] >> freeze_requested() >> freeze_version


primer_data_pipeline()
