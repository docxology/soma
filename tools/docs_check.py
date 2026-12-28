#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify public Soma docs stay accurate, cross-platform, and free of dead links/flags.

Zero third-party dependencies (Python 3.11+ stdlib only).
Checks:
  1. XML validity of SVG diagrams in docs/assets/.
  2. Relative markdown links resolve to real files/directories across all public READMEs/docs.
  3. No Apple-Silicon-only positioning or banned jargon regresses in public docs.
  4. Documented CLI flags for Rust binaries exist inside each binary's `print_usage()` block.
"""
from __future__ import annotations

import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent

SVGS = [
    "docs/assets/soma-4tier-map.svg",
    "docs/assets/soma-benchmarks.svg",
]

BANNED_PATTERNS = [
    r"\bbuilt for apple silicon\b",
    r"\bfor apple silicon\b",
    r"\bencephalon\b",
    r"\bliving ai body\b",
    r"\bmental wind tunnel\b",
    r"\bspinal reflex(?:es)?\b",
    r"97\.03\s*/\s*100",
    r"\bphylogenetic\b",
]

# Map CLI binary name -> source file containing its `fn print_usage()`.
RUST_CLI_SOURCES = {
    "soma-daemon": "crates/soma-runtime/src/bin/soma-daemon.rs",
    "soma-distill": "crates/soma-runtime/src/bin/soma-distill.rs",
    "soma-solve": "crates/soma-runtime/src/bin/soma-solve.rs",
    "soma-review": "crates/soma-runtime/src/bin/soma-review.rs",
}


def discover_public_docs() -> list[str]:
    docs = [
        "README.md",
        "ROADMAP.md",
        "docs/QUICKSTART.md",
    ]
    for pattern in ("crates/*/README.md", "packages/*/README.md", "egm/README.md", "egm/*/README.md"):
        for p in sorted(ROOT.glob(pattern)):
            rel = str(p.relative_to(ROOT))
            if rel not in docs:
                docs.append(rel)
    return [d for d in docs if (ROOT / d).exists()]


def extract_usage_flags(src_path: pathlib.Path) -> set[str]:
    """Extract `--flag` tokens strictly from `fn print_usage()` rather than comments/tests."""
    text = src_path.read_text(encoding="utf-8")
    m = re.search(r"fn print_usage\s*\([^)]*\)\s*\{(.*?)\n\}", text, re.DOTALL)
    block = m.group(1) if m else text
    return set(re.findall(r"--[a-z][a-z0-9-]*", block))


def check_svgs() -> list[str]:
    errors: list[str] = []
    for rel in SVGS:
        path = ROOT / rel
        if not path.exists():
            errors.append(f"MISSING SVG: {rel}")
            continue
        try:
            ET.parse(path)
        except ET.ParseError as exc:
            errors.append(f"INVALID SVG XML ({rel}): {exc}")
    return errors


def check_links(docs: list[str]) -> list[str]:
    errors: list[str] = []
    for rel in docs:
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = href.split("#", 1)[0]
            if not target:
                continue
            if not (path.parent / target).resolve().exists():
                errors.append(f"BROKEN LINK in {rel}: {href}")
    return errors


def check_banned_language(docs: list[str]) -> list[str]:
    errors: list[str] = []
    regex = re.compile("|".join(BANNED_PATTERNS), re.IGNORECASE)
    for rel in [*docs, *SVGS]:
        path = ROOT / rel
        if not path.exists():
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            hit = regex.search(line)
            if hit:
                errors.append(f"BANNED PHRASE in {rel}:{lineno}: {hit.group(0)!r}")
    return errors


def check_rust_cli_flags(docs: list[str]) -> list[str]:
    """Validate `--flags` in command snippets and table rows naming a `soma-*` binary."""
    errors: list[str] = []
    declared: dict[str, set[str]] = {
        binary: extract_usage_flags(ROOT / src_rel)
        for binary, src_rel in RUST_CLI_SOURCES.items()
    }

    for rel in docs:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.lstrip()
            for binary, known_flags in declared.items():
                # Only validate lines that explicitly invoke or show a usage row for this single binary.
                in_cmd = f"`{binary} " in line or stripped.startswith(
                    (f"{binary} ", f"./target/release/{binary} ")
                )
                in_table = stripped.startswith(f"| `{binary}` |")
                if not (in_cmd or in_table):
                    continue
                for flag in re.findall(r"--[a-z][a-z0-9-]*", line):
                    if flag not in known_flags:
                        errors.append(
                            f"UNKNOWN CLI FLAG in {rel}:{lineno}: `{binary} {flag}` "
                            f"(known: {sorted(known_flags)})"
                        )
    return errors


def main() -> int:
    docs = discover_public_docs()
    all_errors = [
        *check_svgs(),
        *check_links(docs),
        *check_banned_language(docs),
        *check_rust_cli_flags(docs),
    ]
    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        print(f"FAIL: {len(all_errors)} documentation check error(s)", file=sys.stderr)
        return 1
    print(f"OK: {len(docs)} docs, {len(SVGS)} SVGs, {len(RUST_CLI_SOURCES)} CLI specs verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
