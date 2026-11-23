"""Turn a pytest JUnit report into a human report and an MLflow run.

Usage::

    python -m pinn_gray_box.testreport artifacts/test_reports/junit.xml

Writes ``summary.md`` and ``report.html`` next to the XML and logs the counts,
the duration and the three files to MLflow (tags ``stage=tests``).  A missing
MLflow server is a warning, never a failure: the tests must be runnable offline.
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT = "pinn_gray_box"


@dataclass
class Case:
    suite: str
    name: str
    seconds: float
    status: str  # passed | failed | error | skipped
    message: str = ""


@dataclass
class Report:
    cases: list[Case] = field(default_factory=list)
    seconds: float = 0.0
    generated_at: str = ""

    @property
    def passed(self) -> int:
        return sum(c.status == "passed" for c in self.cases)

    @property
    def failed(self) -> int:
        return sum(c.status in {"failed", "error"} for c in self.cases)

    @property
    def skipped(self) -> int:
        return sum(c.status == "skipped" for c in self.cases)

    @property
    def ok(self) -> bool:
        return self.failed == 0


def parse_junit(path: Path) -> Report:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    report = Report(generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    for suite in suites:
        report.seconds += float(suite.get("time", 0.0) or 0.0)
        for case in suite.findall("testcase"):
            status, message = "passed", ""
            for tag in ("failure", "error", "skipped"):
                node = case.find(tag)
                if node is not None:
                    status = "failed" if tag == "failure" else tag
                    message = (node.get("message") or "").strip().splitlines()[:1]
                    message = message[0] if message else ""
                    break
            report.cases.append(
                Case(
                    suite=case.get("classname", suite.get("name", "")),
                    name=case.get("name", ""),
                    seconds=float(case.get("time", 0.0) or 0.0),
                    status=status,
                    message=message,
                )
            )
    return report


def write_summary(report: Report, out_dir: Path) -> tuple[Path, Path]:
    total = len(report.cases)
    verdict = "PASSOU" if report.ok else "FALHOU"
    lines = [
        "# Relatório de testes — pinn_gray_box",
        "",
        f"- Resultado: **{verdict}**",
        f"- Casos: {total} ({report.passed} passaram, {report.failed} falharam, "
        f"{report.skipped} ignorados)",
        f"- Duração reportada pelo pytest: {report.seconds:.2f} s",
        f"- Gerado em: {report.generated_at}",
        "",
        "| Status | Suíte | Teste | Tempo (s) |",
        "|---|---|---|---|",
    ]
    icon = {"passed": "✅", "failed": "❌", "error": "💥", "skipped": "⏭️"}
    for case in report.cases:
        name = f"{case.name}" + (f" — {case.message}" if case.message else "")
        lines.append(f"| {icon.get(case.status, case.status)} | `{case.suite}` | {name} | {case.seconds:.3f} |")
    lines.append("")
    summary = out_dir / "summary.md"
    summary.write_text("\n".join(lines), encoding="utf-8")

    rows = "\n".join(
        f"<tr class='{c.status}'><td>{icon.get(c.status, c.status)}</td>"
        f"<td><code>{c.suite}</code></td><td>{c.name}</td><td>{c.seconds:.3f}</td>"
        f"<td>{c.message}</td></tr>"
        for c in report.cases
    )
    html = out_dir / "report.html"
    html.write_text(
        f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><title>Testes — pinn_gray_box</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1a1a1a; }}
 h1 {{ font-size: 1.4rem; }}
 .banner {{ padding: .75rem 1rem; border-radius: 6px; margin: 1rem 0; font-weight: 600; }}
 .pass {{ background: #e6f4ea; color: #146c2e; }} .fail {{ background: #fce8e6; color: #a50e0e; }}
 table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
 th, td {{ text-align: left; padding: .45rem .6rem; border-bottom: 1px solid #e0e0e0; }}
 tr.failed {{ background: #fdf1f0; }} tr.skipped {{ color: #777; }}
 code {{ background: #f4f4f4; padding: .1rem .3rem; border-radius: 4px; }}
</style></head><body>
<h1>Relatório de testes — pinn_gray_box</h1>
<div class="banner {'pass' if report.ok else 'fail'}">{verdict}: {report.passed}/{total} passaram,
 {report.failed} falharam, {report.skipped} ignorados — {report.seconds:.2f} s</div>
<p>Gerado em {report.generated_at}</p>
<table><thead><tr><th>Status</th><th>Suíte</th><th>Teste</th><th>Tempo (s)</th><th>Mensagem</th></tr></thead>
<tbody>{rows}</tbody></table>
</body></html>
""",
        encoding="utf-8",
    )
    return summary, html


def log_to_mlflow(report: Report, files: list[Path]) -> str | None:
    try:
        import mlflow
    except Exception as exc:  # pragma: no cover - mlflow is a hard dependency
        print(f"[testreport] MLflow indisponível: {exc}")
        return None

    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(EXPERIMENT)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        with mlflow.start_run(run_name=f"tests-{stamp}", tags={"stage": "tests"}) as run:
            mlflow.log_params(
                {
                    "tests.total": len(report.cases),
                    "tests.failed": report.failed,
                    "tests.skipped": report.skipped,
                }
            )
            mlflow.log_metrics(
                {
                    "tests_passed": report.passed,
                    "tests_failed": report.failed,
                    "tests_skipped": report.skipped,
                    "tests_duration_s": report.seconds,
                }
            )
            mlflow.set_tag("tests.result", "passed" if report.ok else "failed")
            for path in files:
                mlflow.log_artifact(str(path), artifact_path="tests")
            return run.info.run_id
    except Exception as exc:
        print(f"[testreport] não foi possível registrar no MLflow ({uri}): {exc}")
        return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("uso: python -m pinn_gray_box.testreport <junit.xml>")
        return 2

    junit = Path(args[0])
    if not junit.exists():
        print(f"[testreport] arquivo não encontrado: {junit}")
        return 2

    report = parse_junit(junit)
    summary, html = write_summary(report, junit.parent)
    (junit.parent / "test_summary.json").write_text(
        json.dumps(
            {
                "ok": report.ok,
                "total": len(report.cases),
                "passed": report.passed,
                "failed": report.failed,
                "skipped": report.skipped,
                "seconds": report.seconds,
                "generated_at": report.generated_at,
                "cases": [c.__dict__ for c in report.cases],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    run_id = log_to_mlflow(report, [junit, summary, html, junit.parent / "test_summary.json"])
    status = "OK" if report.ok else "FALHOU"
    print(f"[testreport] {status}: {report.passed}/{len(report.cases)} testes passaram")
    print(f"[testreport] relatório local: {html}")
    print(f"[testreport] MLflow run: {run_id}" if run_id else "[testreport] MLflow: não registrado")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
