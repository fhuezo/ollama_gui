"""Unit tests for MarkdownTranscriptHelper."""

from __future__ import annotations

import tkinter as tk
import unittest

from ollama_gui.views.components.markdown_transcript import MarkdownTranscriptHelper


class TestMarkdownTranscriptHelper(unittest.TestCase):
    """Tests for Markdown rendering and search highlighting on a real Tk Text widget."""

    def setUp(self) -> None:
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.tb = tk.Text(self.root)
        MarkdownTranscriptHelper.apply_theme_tags(self.tb, dark=True)

    def tearDown(self) -> None:
        if hasattr(self, "root") and self.root is not None:
            try:
                self.root.destroy()
            except tk.TclError:
                pass

    def _tag_text(self, tag: str) -> list[str]:
        ranges = self.tb.tag_ranges(tag)
        return [self.tb.get(ranges[i], ranges[i + 1]) for i in range(0, len(ranges), 2)]

    def test_apply_theme_tags_dark_and_light(self) -> None:
        expected_tags = {
            "md_h1",
            "md_h2",
            "md_h3",
            "md_bold",
            "md_italic",
            "md_code_inline",
            "md_code_block",
            "md_bullet",
            "md_quote",
            "search_match",
            "search_current",
        }
        for dark in (True, False):
            MarkdownTranscriptHelper.apply_theme_tags(self.tb, dark=dark)
            configured = set(self.tb.tag_names())
            self.assertTrue(expected_tags.issubset(configured))
            self.assertTrue(self.tb.tag_cget("md_h1", "foreground"))
            self.assertTrue(self.tb.tag_cget("search_current", "background"))

    def test_insert_markdown_elements_and_tags(self) -> None:
        sample = (
            "# Title One\n"
            "## Section Two\n"
            "### Subsection Three\n"
            "Text with **bold**, *italic*, and `inline_code`.\n"
            "- First bullet\n"
            "* Second **bold** bullet\n"
            "1. Numbered item\n"
            "> Quoted wisdom\n"
            "```python\n"
            "def hello():\n"
            "    return 'world'\n"
            "```\n"
        )
        MarkdownTranscriptHelper.insert_markdown(self.tb, sample)
        content = self.tb.get("1.0", "end-1c")

        self.assertIn("Title One", content)
        self.assertIn("Section Two", content)
        self.assertIn("Subsection Three", content)
        self.assertIn("inline_code", content)
        self.assertIn("def hello():", content)
        self.assertIn("Quoted wisdom", content)

        self.assertEqual(self._tag_text("md_h1"), ["Title One\n"])
        self.assertEqual(self._tag_text("md_h2"), ["Section Two\n"])
        self.assertEqual(self._tag_text("md_h3"), ["Subsection Three\n"])
        self.assertEqual(self._tag_text("md_bold"), ["bold", "bold"])
        self.assertEqual(self._tag_text("md_italic"), ["italic"])
        self.assertEqual(self._tag_text("md_code_inline"), ["inline_code"])
        self.assertTrue(any("def hello():" in chunk for chunk in self._tag_text("md_code_block")))
        self.assertGreaterEqual(len(self._tag_text("md_bullet")), 3)
        self.assertTrue(any("Quoted wisdom" in chunk for chunk in self._tag_text("md_quote")))

    def test_insert_markdown_unclosed_fence_and_odd_markdown_safe(self) -> None:
        odd = "Unmatched *star and `backtick\n```js\nconst x = 1;"
        MarkdownTranscriptHelper.insert_markdown(self.tb, odd)
        content = self.tb.get("1.0", "end-1c")
        self.assertIn("Unmatched *star and `backtick", content)
        self.assertIn("const x = 1;", content)
        self.assertTrue(any("const x = 1;" in chunk for chunk in self._tag_text("md_code_block")))

    def test_search_highlight_and_clear(self) -> None:
        self.tb.insert("1.0", "Alpha beta alpha\nGamma ALPHA delta\n")

        self.assertEqual(MarkdownTranscriptHelper.search_all(self.tb, ""), [])

        matches = MarkdownTranscriptHelper.search_all(self.tb, "alpha")
        self.assertEqual(len(matches), 3)
        self.assertEqual(len(self._tag_text("search_match")), 3)

        MarkdownTranscriptHelper.highlight_current(self.tb, matches, 1)
        current = self._tag_text("search_current")
        self.assertEqual(current, ["alpha"])
        cur_ranges = self.tb.tag_ranges("search_current")
        self.assertEqual(str(cur_ranges[0]), matches[1][0])

        # Wrap-around indexing
        MarkdownTranscriptHelper.highlight_current(self.tb, matches, 5)
        cur_ranges = self.tb.tag_ranges("search_current")
        self.assertEqual(str(cur_ranges[0]), matches[2][0])

        MarkdownTranscriptHelper.clear_search(self.tb)
        self.assertEqual(self._tag_text("search_match"), [])
        self.assertEqual(self._tag_text("search_current"), [])


if __name__ == "__main__":
    unittest.main()
