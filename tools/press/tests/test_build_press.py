# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

BUILDER = Path(__file__).resolve().parents[1] / "build_press.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_press", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PressBuilderTest(unittest.TestCase):
    def test_embed_js_escapes_every_feed_field(self):
        mod = _load_builder()
        js = mod.EMBED_JS
        for field in ("esc(p.url)", "esc(p.title)", "esc(p.date)", "esc(p.summary)"):
            self.assertIn(field, js)
        self.assertIn('{"&": "&amp;", "<": "&lt;", ">": "&gt;"', js)

    def test_unsafe_title_and_summary_are_escaped(self):
        mod = _load_builder()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            press = root / "press"
            press.mkdir()
            (press / "2026-12-20-xss.md").write_text(
                "---\n"
                'title: "Bad <img src=x onerror=alert(1)>"\n'
                "date: 2026-12-20\n"
                "slug: xss\n"
                'summary: "Summary with <script>alert(1)</script> & quote \\"q\\""\n'
                "audiences: xirtus.com\n"
                "status: published\n"
                "---\n\n## Body\n\nHello\n",
                encoding="utf-8",
            )
            old_press, old_argv = mod.PRESS_DIR, sys.argv
            mod.PRESS_DIR = press
            sys.argv = ["build_press.py", "--out", str(root / "out")]
            try:
                self.assertEqual(mod.main(), 0)
            finally:
                mod.PRESS_DIR, sys.argv = old_press, old_argv
            index_html = (root / "out" / "index.html").read_text(encoding="utf-8")
            page_html = (root / "out" / "xss" / "index.html").read_text(encoding="utf-8")
            feed = (root / "out" / "feed.json").read_text(encoding="utf-8")
            self.assertNotIn("<img src=x", index_html)
            self.assertNotIn("<img src=x", page_html)
            self.assertIn("&lt;img src=x onerror=alert(1)&gt;", index_html)
            self.assertIn("<script>alert(1)</script>", feed)  # JSON preserves the string; embed.js escapes it
            embed = (root / "out" / "embed.js").read_text(encoding="utf-8")
            self.assertIn("esc(p.summary)", embed)


if __name__ == "__main__":
    unittest.main()
