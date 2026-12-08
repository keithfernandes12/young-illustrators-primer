"""A DAG run's Gantt chart and stage timings, from Airflow's own task-instance times.

Airflow's UI draws a run's Gantt, but a screenshot can't be diffed or re-checked. This module turns
the same data, the task instances of one DAG run from Airflow's REST API, into a file that can be
committed: an SVG Gantt chart (no plotting library, so it runs anywhere the pipeline does) and a
Markdown table. It also names the **slowest source group**, the one the run waited on longest,
which is where an optimisation pays. The source groups run in parallel and the final tasks wait for
all of them, so the run's critical path is that group followed by the final tasks; the summary says
how long the run went on after the group (``after_seconds``).

Export a run's task instances from the running stack, then render them::

    primer-data gantt task_instances.json --svg reports/pipeline/gantt.svg --md reports/pipeline/gantt.md

The input is the JSON that ``GET /api/v2/dags/<dag>/dagRuns/<run>/taskInstances`` returns (its
``task_instances`` list), or that list on its own. Each task needs ``task_id``, ``start_date``,
``end_date`` and ``state``; a task that never ran (no start) is listed but not drawn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

STATE_COLOURS = {"success": "#2e7d32", "failed": "#c62828", "skipped": "#9e9e9e",
                 "upstream_failed": "#ef6c00", "running": "#1565c0"}
OTHER_COLOUR = "#6d4c41"


@dataclass(frozen=True)
class Task:
    task_id: str
    state: str
    start: datetime | None
    end: datetime | None

    @property
    def group(self) -> str:
        """The task group (a source), or the task itself for top-level tasks like ``summarize``."""
        return self.task_id.split(".", 1)[0]

    @property
    def seconds(self) -> float | None:
        if self.start is None or self.end is None:
            return None
        return (self.end - self.start).total_seconds()


def _when(value: str | None) -> datetime | None:
    """A timestamp, as UTC when it carries no offset, so naive and aware times can be compared."""
    if not value:
        return None
    when = datetime.fromisoformat(value)
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def load_tasks(data: Any) -> list[Task]:
    """Tasks from the API's JSON (the response, or its ``task_instances`` list), in start order."""
    rows = data.get("task_instances", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise TypeError("expected a list of task instances, or an object with 'task_instances'")
    tasks = [
        Task(r["task_id"], r.get("state") or "none", _when(r.get("start_date")), _when(r.get("end_date")))
        for r in rows
        if r.get("map_index", -1) in (-1, None)
    ]
    never = datetime.max.replace(tzinfo=UTC)
    return sorted(tasks, key=lambda t: (t.start or never, t.task_id))


def summary(tasks: list[Task]) -> dict[str, Any]:
    """Wall time, the time spent in each group, and the slowest source group.

    A group's span runs from its first task's start to its last task's end. The source groups run
    in parallel, so the run is as long as its slowest source group plus what follows it:
    ``slowest_group`` is that group, ``after_seconds`` the time from its end to the run's end, and
    together they are the run's critical path. No dependency edges are read; this holds for a DAG
    whose source groups are independent chains that the final tasks wait for. ``serial_seconds``
    (every task's time added up) is what the run would take if nothing overlapped.
    """
    ran = [t for t in tasks if t.start and t.end]
    if not ran:
        raise ValueError("no task in this run has both a start and an end time")
    start = min(t.start for t in ran if t.start)
    end = max(t.end for t in ran if t.end)
    groups: dict[str, dict[str, Any]] = {}
    for t in ran:
        g = groups.setdefault(t.group, {"start": t.start, "end": t.end, "tasks": {}})
        g["start"], g["end"] = min(g["start"], t.start), max(g["end"], t.end)
        g["tasks"][t.task_id] = t.seconds
    spans = {name: (g["end"] - g["start"]).total_seconds() for name, g in groups.items()}
    sources = {name: s for name, s in spans.items() if any("." in tid for tid in groups[name]["tasks"])}
    group = max(sources or spans, key=lambda name: spans[name])
    slowest = max(ran, key=lambda t: t.seconds or 0.0)
    return {
        "wall_seconds": (end - start).total_seconds(),
        "serial_seconds": sum(t.seconds or 0.0 for t in ran),
        "group_seconds": dict(sorted(spans.items(), key=lambda kv: -kv[1])),
        "slowest_group": group,
        "after_seconds": (end - groups[group]["end"]).total_seconds(),
        "slowest_task": slowest.task_id,
        "slowest_task_seconds": slowest.seconds,
        "not_run": sorted(t.task_id for t in tasks if not (t.start and t.end)),
    }


def _fmt(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if round(seconds, 1) < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)      # round first: 119.8 s is 2 min 00 s, not 1 min 60 s
    return f"{minutes} min {rest:02d} s"


def to_markdown(tasks: list[Task], title: str = "") -> str:
    """The run's numbers: wall time, overlap, the slowest source group, then each task."""
    s = summary(tasks)
    lines = [f"### {title}", ""] if title else []
    lines += [(f"- **Wall time:** {_fmt(s['wall_seconds'])}; every task's time added up: "
               f"{_fmt(s['serial_seconds'])}, so the parallel groups saved "
               f"{_fmt(s['serial_seconds'] - s['wall_seconds'])}."),
              (f"- **Slowest source group:** `{s['slowest_group']}` "
               f"({_fmt(s['group_seconds'][s['slowest_group']])}), "
               f"and the run ended {_fmt(s['after_seconds'])} after it; "
               f"slowest single task `{s['slowest_task']}` ({_fmt(s['slowest_task_seconds'])})."), ""]
    if s["not_run"]:
        lines += [f"- **Not run:** {', '.join(f'`{t}`' for t in s['not_run'])}.", ""]
    lines += ["| Task | State | Duration |", "|---|---|---|"]
    for t in sorted(tasks, key=lambda t: -(t.seconds or -1)):
        lines.append(f"| `{t.task_id}` | {t.state} | {_fmt(t.seconds)} |")
    return "\n".join(lines) + "\n"


def to_svg(tasks: list[Task], title: str = "") -> str:
    """A Gantt chart: one bar per task, grouped by task group, coloured by state, on a seconds axis."""
    s = summary(tasks)
    ran = [t for t in tasks if t.start and t.end]
    origin = min(t.start for t in ran if t.start)
    total = max(s["wall_seconds"], 1.0)
    order = sorted(
        {t.group for t in ran}, key=lambda g: min(t.start for t in ran if t.group == g and t.start)
    )
    rows = [t for g in order for t in ran if t.group == g]
    label_w, chart_w, row_h, top = 230, 760, 18, 44
    height = top + row_h * len(rows) + 40
    width = label_w + chart_w + 20
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'font-family="sans-serif" font-size="11">'
        ),
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="10" y="18" font-size="14" font-weight="bold">{escape(title or "DAG run")}</text>',
        (
            f'<text x="10" y="34" fill="#555">wall {_fmt(s["wall_seconds"])} · serial '
            f'{_fmt(s["serial_seconds"])} · '
            f"slowest group {escape(s['slowest_group'])}</text>"
        ),
    ]
    x = width - 10
    for state in sorted({t.state for t in ran}, reverse=True):         # a legend of the states drawn
        x -= 7 * len(state) + 26
        out.append(
            f'<rect x="{x}" y="9" width="10" height="10" fill="{STATE_COLOURS.get(state, OTHER_COLOUR)}"/>'
        )
        out.append(f'<text x="{x + 14}" y="18" fill="#555">{escape(state)}</text>')
    step = _tick(total)
    tick = 0.0
    while tick <= total + 1e-9:
        x = label_w + chart_w * tick / total
        out.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{height - 30}" stroke="#e0e0e0"/>')
        out.append(
            f'<text x="{x:.1f}" y="{height - 16}" text-anchor="middle" fill="#555">{_fmt(tick)}</text>'
        )
        tick += step
    for i, t in enumerate(rows):
        y = top + i * row_h
        assert t.start is not None and t.end is not None
        x0 = label_w + chart_w * (t.start - origin).total_seconds() / total
        w = max(chart_w * (t.seconds or 0.0) / total, 1.0)
        weight = ' font-weight="bold"' if t.group == s["slowest_group"] else ""
        out.append(
            f'<text x="{label_w - 6}" y="{y + 12}" text-anchor="end"{weight}>{escape(t.task_id)}</text>'
        )
        colour = STATE_COLOURS.get(t.state, OTHER_COLOUR)
        out.append(f'<rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="{row_h - 5}" fill="{colour}">'
                   f'<title>{escape(t.task_id)}: {t.state}, {_fmt(t.seconds)}</title></rect>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _tick(total: float) -> float:
    """A round axis step giving about 6 to 12 ticks."""
    for step in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600):
        if total / step <= 12:
            return float(step)
    return 7200.0


def render(path: str | Path, svg: str | Path | None = None, md: str | Path | None = None,
           title: str = "") -> dict[str, Any]:
    """Read an exported run, write its chart and table, and return the summary."""
    tasks = load_tasks(json.loads(Path(path).read_text(encoding="utf-8")))
    if svg:
        Path(svg).parent.mkdir(parents=True, exist_ok=True)
        Path(svg).write_text(to_svg(tasks, title), encoding="utf-8", newline="\n")
    if md:
        Path(md).parent.mkdir(parents=True, exist_ok=True)
        Path(md).write_text(to_markdown(tasks, title), encoding="utf-8", newline="\n")
    return summary(tasks)
