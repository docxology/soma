#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check relative Markdown links and local absolute links in docs/press and notebook.

Fails (exit 1) on a relative Markdown link whose target is missing, on an absolute
link target, or on a local absolute path (`file:///...` or `/Users/...`).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = [ROOT / "docs" / "press", ROOT / "notebook"]

FENCED_CODE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`]*`")
MD_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)")
LOCAL_ABS = re.compile(r"(?:file:///|/Users/)[^\s)\]>`\"']+")


def _visible_markdown(text: str) -> str:
    return INLINE_CODE.sub("", FENCED_CODE.sub("", text))


def check_paths(dirs: list[Path]) -> list[str]:
    errors: list[str] = []
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.md")):
            rel = path.relative_to(ROOT)
            raw = path.read_text(encoding="utf-8")
            for match in LOCAL_ABS.finditer(raw):
                errors.append(f"{rel}: local absolute path {match.group(0)!r}")
            for match in MD_LINK.finditer(_visible_markdown(raw)):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                if target_path.startswith("/"):
                    errors.append(f"{rel}: absolute link {target!r}")
                    continue
                if not (path.parent / target_path).exists():
                    errors.append(f"{rel}: dead relative link {target!r}")
    return errors


def main() -> int:
    errors = check_paths(SCAN_DIRS)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"docs check: {len(errors)} error(s)", file=sys.stderr)
        return 1
    print("docs check: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
