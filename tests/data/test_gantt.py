"""The Gantt chart and timings drawn from a DAG run's exported task instances."""

import json
import xml.etree.ElementTree as ET

import pytest

from primer.data import cli, gantt

T0 = "2026-12-07T10:00:00"


def at(seconds: float) -> str:
    whole, frac = divmod(seconds, 1)
    m, s = divmod(int(whole), 60)
    return f"2026-12-07T10:{m:02d}:{s:02d}.{int(frac * 1e6):06d}Z"


def ti(task_id, start, end, state="success"):
    return {"task_id": task_id, "start_date": at(start) if start is not None else None,
            "end_date": at(end) if end is not None else None, "state": state, "map_index": -1}


# Two parallel source groups, then the two final tasks. Picture books are the long pole.
RUN = {"task_instances": [
    ti("tinystories.ingest", 0, 18), ti("tinystories.validate", 18, 24), ti("tinystories.preprocess", 24, 40),
    ti("storyweaver.ingest", 0, 300), ti("storyweaver.validate", 300, 310), ti("storyweaver.preprocess", 310, 330),
    ti("summarize", 330, 339), ti("check_data", 330, 360),
    ti("amateur_drawings.ingest", None, None, state="skipped"),
], "total_entries": 9}


def test_summary_names_the_critical_path_and_the_overlap():
    s = gantt.summary(gantt.load_tasks(RUN))
    assert s["wall_seconds"] == pytest.approx(360)
    # 40 + 330 for the two groups, then 9 + 30: what one chain would take
    assert s["serial_seconds"] == pytest.approx(409)
    assert s["critical_group"] == "storyweaver"
    assert s["group_seconds"]["storyweaver"] == pytest.approx(330)
    assert (s["slowest_task"], s["slowest_task_seconds"]) == ("storyweaver.ingest", pytest.approx(300))
    assert s["not_run"] == ["amateur_drawings.ingest"]


def test_the_critical_path_is_a_source_group_even_when_a_final_task_is_longer():
    run = [ti("tinystories.ingest", 0, 5), ti("check_data", 5, 100)]
    assert gantt.summary(gantt.load_tasks(run))["critical_group"] == "tinystories"


def test_a_bare_list_and_mapped_tasks():
    rows = RUN["task_instances"] + [{**ti("tinystories.ingest", 0, 1), "map_index": 0}]   # a mapped copy
    tasks = gantt.load_tasks(rows)
    assert len(tasks) == len(RUN["task_instances"])
    assert tasks[0].start is not None and tasks[-1].task_id == "amateur_drawings.ingest"   # never ran: last


def test_a_run_where_nothing_ran_is_refused():
    with pytest.raises(ValueError, match="no task"):
        gantt.summary(gantt.load_tasks([ti("tinystories.ingest", None, None, state="skipped")]))
    with pytest.raises(TypeError, match="task instances"):
        gantt.load_tasks({"task_instances": "nope"})


def test_the_svg_is_well_formed_and_draws_every_task_that_ran():
    svg = gantt.to_svg(gantt.load_tasks(RUN), title="before & after <test>")
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    bars = [r for r in root.iter(f"{ns}rect") if r.find(f"{ns}title") is not None]
    assert len(bars) == 8                                          # the skipped task has no bar
    widths = {b.find(f"{ns}title").text.split(":")[0]: float(b.get("width")) for b in bars}
    assert widths["storyweaver.ingest"] > 10 * widths["tinystories.validate"]
    assert "before &amp; after &lt;test&gt;" in svg                   # titles are escaped
    legend = {t.text for t in root.iter(f"{ns}text")} & set(gantt.STATE_COLOURS)
    assert legend == {"success"}                                     # only the states drawn


def test_the_markdown_lists_the_slowest_task_first():
    md = gantt.to_markdown(gantt.load_tasks(RUN), title="Before")
    assert md.startswith("### Before")
    assert "**Wall time:** 6 min 00 s" in md and "saved 49.0 s" in md
    table = [line for line in md.splitlines() if line.startswith("| `")]
    assert table[0].startswith("| `storyweaver.ingest` | success | 5 min 00 s |")
    assert table[-1] == "| `amateur_drawings.ingest` | skipped | — |"


def test_the_cli_writes_both_files_and_prints_the_summary(tmp_path, capsys):
    exported = tmp_path / "ti.json"
    exported.write_text(json.dumps(RUN), encoding="utf-8")
    svg, md = tmp_path / "out" / "gantt.svg", tmp_path / "out" / "gantt.md"

    assert cli.main(["gantt", str(exported), "--svg", str(svg), "--md", str(md), "--title", "Before"]) == 0

    assert svg.read_text(encoding="utf-8").startswith("<svg") and md.read_text(encoding="utf-8").startswith("### Before")
    assert json.loads(capsys.readouterr().out)["critical_group"] == "storyweaver"
