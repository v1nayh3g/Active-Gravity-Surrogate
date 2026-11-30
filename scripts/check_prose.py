"""Automated prose linter to catch common AI-writing tells in project docs.

Distilled from blader/humanizer, kimhons/humanize, and petergyang/no-ai-slop.
Run directly (`python scripts/check_prose.py`) or via `pytest`.
"""

from __future__ import annotations
import re
import sys
from pathlib import Path

BANNED_WORDS = [
    r"\bdelve[sd]?\b",
    r"\btapestry\b",
    r"\btestament\b",
    r"\bpivotal\b",
    r"\bvibrant\b",
    r"\bgroundbreaking\b",
    r"\bunleash(?:es|ed|ing)?\b",
    r"\belevat(?:e|es|ed|ing)\b",
    r"\bcutting[- ]edge\b",
    r"\bseamlessly\b",
    r"\bbeacon\b",
    r"\bunderscor(?:e|es|ed|ing)\b",
    r"\bgame[- ]changer\b",
    r"\brevolutioniz(?:e|es|ed|ing)\b",
    r"\bfoster(?:s|ed|ing)?\b",
    r"\bintricate\b",
    r"\brealm\b",
    r"\bembark(?:s|ed|ing)?\b",
    r"\bparadigm shift\b",
    r"\bholistic\b",
    r"\bsynergy\b",
    r"\bempower(?:s|ed|ing)?\b",
]

BANNED_PHRASES = [
    r"it'?s not just\b",
    r"not just .{1,45}[—–-]\s*it'?s\b",
    r"in today'?s (?:fast-paced|rapidly|modern)\b",
    r"serves as a (?:powerful|compelling|vivid|testament)\b",
    r"isn'?t a bug\s*[—–-]\s*it'?s\b",
    r"unlock(?:s|ing)? the (?:secrets|mysteries|power)\b",
]

MAX_EMDASH_PER_100_WORDS = 1.5


def _strip_code_and_html(text: str) -> str:
    # Remove fenced code blocks, <style>/<script> tags, and HTML tags so we check prose only
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def lint_file(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    prose = _strip_code_and_html(raw)
    issues: list[str] = []

    for pat in BANNED_WORDS:
        for m in re.finditer(pat, prose, flags=re.I):
            issues.append(f"{path.name}: banned AI cliché '{m.group(0)}'")

    for pat in BANNED_PHRASES:
        for m in re.finditer(pat, prose, flags=re.I):
            issues.append(f"{path.name}: banned AI phrasing '{m.group(0)}'")

    words = re.findall(r"\b\w+\b", prose)
    em_dashes = prose.count("—") + prose.count("&mdash;")
    if len(words) >= 100:
        rate = (em_dashes / len(words)) * 100.0
        if rate > MAX_EMDASH_PER_100_WORDS:
            issues.append(
                f"{path.name}: high em-dash density ({em_dashes} in {len(words)} words = {rate:.2f}/100w)"
            )

    return issues


def check_repo_prose(root: Path) -> list[str]:
    targets = [
        root / "README.md",
        root / "program.md",
        root / "AGENTS.md",
        root / "docs" / "index.html",
    ]
    all_issues: list[str] = []
    for t in targets:
        if t.exists():
            all_issues.extend(lint_file(t))
    return all_issues


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    issues = check_repo_prose(root)
    if issues:
        print("[FAIL] Prose check found AI-writing tells:")
        for line in issues:
            print("  -", line)
        return 1
    print("[PASS] Prose check clean across all project docs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
