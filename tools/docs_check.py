#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify public Soma docs stay accurate, cross-platform, and free of dead links/flags.

Zero third-party dependencies (Python 3.11+ stdlib only).
Checks:
  1. XML validity of SVG diagrams in docs/assets/.
  2. Relative markdown links resolve to real files/directories across public docs.
  3. No local absolute paths leak into public Markdown.
  4. No Apple-Silicon-only positioning or banned jargon regresses in public docs.
  5. Documented CLI flags for Rust binaries exist inside each binary's `print_usage()` block.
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

LOCAL_ABS = re.compile(r"(?:file:///|/(?:Users|home)/)[^\s)\]>`\"']+")
FENCED_CODE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`]*`")
MD_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)")

# Map CLI binary name -> source file containing its `fn print_usage()`.
RUST_CLI_SOURCES = {
    "soma-daemon": "crates/soma-runtime/src/bin/soma-daemon.rs",
    "soma-distill": "crates/soma-runtime/src/bin/soma-distill.rs",
    "soma-solve": "crates/soma-runtime/src/bin/soma-solve.rs",
    "soma-review": "crates/soma-runtime/src/bin/soma-review.rs",
}


def discover_public_docs() -> list[str]:
    docs = ["README.md", "ROADMAP.md", "docs/QUICKSTART.md"]
    for pattern in ("crates/*/README.md", "packages/*/README.md", "egm/README.md", "egm/*/README.md"):
        for p in sorted(ROOT.glob(pattern)):
            rel = str(p.relative_to(ROOT))
            if rel not in docs:
                docs.append(rel)
    return [d for d in docs if (ROOT / d).exists()]


def discover_archival_docs() -> list[str]:
    docs: list[str] = []
    for pattern in ("docs/press/**/*.md", "notebook/**/*.md"):
        for p in sorted(ROOT.glob(pattern)):
            docs.append(str(p.relative_to(ROOT)))
    return docs


def _visible_markdown(text: str) -> str:
    return INLINE_CODE.sub("", FENCED_CODE.sub("", text))


def extract_usage_body(text: str) -> str | None:
    """Return the brace-matched body of the first `fn print_usage(...)`."""
    m = re.search(r"\bfn\s+print_usage\s*\(", text)
    if not m:
        return None
    brace = text.find("{", m.end())
    if brace < 0:
        return None
    depth = 0
    in_string = False
    in_char = False
    escape = False
    line_comment = False
    block_comment = False
    i = brace
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if line_comment:
            if ch == "\n":
                line_comment = False
        elif block_comment:
            if ch == "*" and nxt == "/":
                block_comment = False
                i += 1
        elif in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif in_char:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "'":
                in_char = False
        elif ch == "/" and nxt == "/":
            line_comment = True
            i += 1
        elif ch == "/" and nxt == "*":
            block_comment = True
            i += 1
        elif ch == '"':
            in_string = True
        elif ch == "'":
            in_char = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : i]
        i += 1
    return None


def extract_usage_flags(src_path: pathlib.Path) -> set[str]:
    """Extract `--flag` tokens strictly from `fn print_usage()` rather than comments/tests."""
    text = src_path.read_text(encoding="utf-8")
    block = extract_usage_body(text)
    if block is None:
        block = text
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
        text = _visible_markdown(path.read_text(encoding="utf-8"))
        for m in MD_LINK.finditer(text):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = href.split("#", 1)[0]
            if not target:
                continue
            if target.startswith("/"):
                errors.append(f"ABSOLUTE LINK in {rel}: {href}")
                continue
            if not (path.parent / target).exists():
                errors.append(f"BROKEN LINK in {rel}: {href}")
    return errors


def check_local_absolute_paths(docs: list[str]) -> list[str]:
    errors: list[str] = []
    for rel in docs:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for m in LOCAL_ABS.finditer(text):
            errors.append(f"LOCAL ABSOLUTE PATH in {rel}: {m.group(0)!r}")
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
        if (ROOT / src_rel).exists()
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
    scan_docs = [*docs, *discover_archival_docs()]
    all_errors = [
        *check_svgs(),
        *check_links(scan_docs),
        *check_local_absolute_paths(scan_docs),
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
