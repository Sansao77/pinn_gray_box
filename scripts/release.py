#!/usr/bin/env python3
"""Calcula a próxima versão do projeto a partir dos commits (Conventional Commits).

Regras (semver, com o cuidado de estar em 0.x antes da primeira 1.0):

- `BREAKING CHANGE:` no corpo ou `feat!:` / `fix!:` no título → versão menor
  sobe (x.Y.0) enquanto estivermos em 0.x, e a maior sobe a partir de 1.0;
- `feat:` → versão menor sobe (em 1.x+); em 0.x vira patch (0.y.Z);
- `fix:` / `perf:` → patch;
- qualquer outro tipo (`docs`, `chore`, `test`, `ci`, `build`, `style`,
  `refactor`) não abre release sozinho.

Se ainda não existe nenhuma tag `vX.Y.Z`, a versão base vem do `pyproject.toml`
e o primeiro release é criado com ela (ex.: `v0.1.0`).

Uso:
    python scripts/release.py                      # só mostra o que faria
    python scripts/release.py --apply              # escreve a versão no pyproject
    python scripts/release.py --apply --notes-out "$RUNNER_TEMP/notes.md" \
        --github-output "$GITHUB_OUTPUT"
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
CONV_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^)]+)\))?(?P<bang>!)?:\s*(?P<subject>.+)$"
)
BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:\s*(?P<text>.+)$", re.MULTILINE)
PATCH_TYPES = {"fix", "perf"}

SECTIONS = [
    ("breaking", "Breaking changes"),
    ("feat", "Added"),
    ("fix", "Fixed"),
    ("perf", "Performance"),
    ("other", "Other changes"),
]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def project_version(pyproject: Path) -> tuple[int, int, int]:
    text = pyproject.read_text()
    match = re.search(r'(?m)^version\s*=\s*"(\d+)\.(\d+)\.(\d+)"', text)
    if not match:
        sys.exit(f"não encontrei `version = \"x.y.z\"` em {pyproject}")
    return tuple(int(g) for g in match.groups())  # type: ignore[return-value]


def last_tag() -> tuple[str, tuple[int, int, int]] | None:
    tags = [t for t in git("tag", "--list", "v*", "--sort=-v:refname").split() if TAG_RE.match(t)]
    if not tags:
        return None
    tag = tags[0]
    match = TAG_RE.match(tag)
    assert match is not None
    return tag, tuple(int(g) for g in match.groups())  # type: ignore[return-value]


def has_commits() -> bool:
    return subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
        capture_output=True,
    ).returncode == 0


def collect_commits(base: str | None) -> list[dict[str, str]]:
    """Commit desde `base` (ou todo o histórico, quando não há tag)."""
    if not has_commits():
        return []
    rev = f"{base}..HEAD" if base else "HEAD"
    raw = git("log", rev, "--format=%H%x1f%s%x1f%b%x1e", "--no-merges")
    commits = []
    for record in raw.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, subject, body = (record.split("\x1f") + ["", "", ""])[:3]
        commits.append({"sha": sha, "subject": subject.strip(), "body": body.strip()})
    return commits


def classify(commits: list[dict[str, str]]) -> dict[str, list[tuple[str, str]]]:
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for commit in commits:
        subject = commit["subject"]
        match = CONV_RE.match(subject)
        short = commit["sha"][:7]
        breaking_body = BREAKING_RE.findall(commit["body"])
        is_breaking = bool((match and match.group("bang")) or breaking_body)
        if is_breaking:
            text = subject
            if breaking_body:
                text = f"{subject} — {breaking_body[0].strip()}"
            groups["breaking"].append((text, short))
            if match:
                groups[match.group("type").lower()].append((match.group("subject"), short))
        elif match:
            groups[match.group("type").lower()].append((match.group("subject"), short))
        else:
            groups["other"].append((subject, short))
    return groups


def next_version(
    current: tuple[int, int, int], groups: dict[str, list[tuple[str, str]]]
) -> tuple[tuple[int, int, int] | None, str | None]:
    """Devolve (nova versão, motivo) ou (None, None) quando não há release."""
    major, minor, patch = current
    if groups["breaking"]:
        return ((major + 1, 0, 0) if major else (0, minor + 1, 0)), "breaking"
    if groups["feat"]:
        return ((major, minor + 1, 0) if major else (0, minor, patch + 1)), "feat"
    if groups["fix"] or groups["perf"]:
        return (major, minor, patch + 1), "fix"
    return None, None


def build_notes(
    version: tuple[int, int, int],
    groups: dict[str, list[tuple[str, str]]],
    first_release: bool,
) -> str:
    tag = "v" + ".".join(map(str, version))
    lines = [f"## {tag}", "", f"Versão gerada automaticamente a partir dos commits (`{tag}`)."]
    if first_release:
        lines += ["", "Primeira versão versionada do projeto."]
    for key, title in SECTIONS:
        entries = groups.get(key, [])
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        seen: set[str] = set()
        for text, short in entries:
            item = f"- {text} (`{short}`)"
            if item in seen:
                continue
            seen.add(item)
            lines.append(item)
    return "\n".join(lines) + "\n"


def update_pyproject(pyproject: Path, version: tuple[int, int, int]) -> bool:
    text = pyproject.read_text()
    new_text, count = re.subn(
        r'(?m)^version\s*=\s*"[^"]*"',
        'version = "' + ".".join(map(str, version)) + '"',
        text,
        count=1,
    )
    if count == 0:
        sys.exit("não consegui atualizar a versão no pyproject.toml")
    if new_text == text:
        return False
    pyproject.write_text(new_text)
    return True


def write_github_output(path: str, values: dict[str, str]) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyproject", default="pyproject.toml", type=Path)
    parser.add_argument("--apply", action="store_true", help="grava a versão no pyproject")
    parser.add_argument("--notes-out", type=Path, help="arquivo com as notas da release")
    parser.add_argument("--github-output", help="arquivo $GITHUB_OUTPUT")
    args = parser.parse_args()

    previous = last_tag()
    base_version = project_version(args.pyproject)
    first_release = previous is None
    current = base_version if first_release else previous[1]

    commits = collect_commits(previous[0] if previous else None)
    if not commits:
        print("nenhum commit encontrado; nada a versionar")
        outputs = {"skip": "true", "version": "", "previous": previous[0] if previous else ""}
        if args.github_output:
            write_github_output(args.github_output, outputs)
        return 0
    groups = classify(commits)

    if first_release:
        version, reason = base_version, "initial"
    else:
        version, reason = next_version(current, groups)

    outputs = {
        "skip": "true",
        "version": "",
        "previous": previous[0] if previous else "",
        "reason": reason or "none",
    }

    if version is None:
        print(f"sem commits que justifiquem release (última tag: {previous[0]})")
        if args.github_output:
            write_github_output(args.github_output, outputs)
        return 0

    tag = "v" + ".".join(map(str, version))
    notes = build_notes(version, groups, first_release)
    if args.notes_out:
        args.notes_out.parent.mkdir(parents=True, exist_ok=True)
        args.notes_out.write_text(notes)
    if args.apply:
        changed = update_pyproject(args.pyproject, version)
        print(f"pyproject.toml: {'atualizado para ' if changed else 'já estava em '}{tag}")

    outputs.update({"skip": "false", "version": ".".join(map(str, version))})
    if args.github_output:
        write_github_output(args.github_output, outputs)

    print(notes)
    print(f"release: {tag} (motivo: {reason}, commits: {len(commits)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
