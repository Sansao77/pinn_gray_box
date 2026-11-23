"""Tests for the reporting module itself (``pinn_gray_box.testreport``).

The report is the artifact a human reads when something breaks, so its failure
path deserves the same coverage as the model's.
"""

from __future__ import annotations

from pathlib import Path

from pinn_gray_box.testreport import parse_junit, write_summary

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="tests" tests="3" failures="1" errors="0" skipped="1" time="1.25">
    <testcase classname="tests.test_physics" name="test_ok" time="0.10">
      <system-out>ok</system-out>
    </testcase>
    <testcase classname="tests.test_model" name="test_breaks" time="0.05">
      <failure message="assert 3.56 &lt; 3.6">traceback here</failure>
    </testcase>
    <testcase classname="tests.test_envelope" name="test_skipped" time="0.0">
      <skipped message="dados ausentes" />
    </testcase>
  </testsuite>
</testsuites>
"""


def _write(tmp_path: Path, text: str = JUNIT) -> Path:
    path = tmp_path / "junit.xml"
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_counts_each_status(tmp_path):
    report = parse_junit(_write(tmp_path))

    assert len(report.cases) == 3
    assert report.passed == 1
    assert report.failed == 1
    assert report.skipped == 1
    assert report.ok is False
    assert report.seconds == 1.25

    broken = next(c for c in report.cases if c.name == "test_breaks")
    assert broken.status == "failed"
    assert "3.56" in broken.message


def test_write_summary_marks_a_failure(tmp_path):
    report = parse_junit(_write(tmp_path))
    summary, html = write_summary(report, tmp_path)

    assert summary.exists() and html.exists()
    text = summary.read_text(encoding="utf-8")
    assert "FALHOU" in text
    assert "test_breaks" in text
    assert "3.56" in html.read_text(encoding="utf-8")


def test_all_green_report(tmp_path):
    green = JUNIT.replace(
        '<failure message="assert 3.56 &lt; 3.6">traceback here</failure>', ""
    ).replace("<skipped message=\"dados ausentes\" />", "")
    report = parse_junit(_write(tmp_path, green))
    summary, _ = write_summary(report, tmp_path)

    assert report.ok is True
    assert report.passed == 3
    assert "PASSOU" in summary.read_text(encoding="utf-8")
