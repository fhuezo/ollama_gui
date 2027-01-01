"""Rich Markdown rendering and search highlighting helpers for Tk Text widgets."""

from __future__ import annotations

import re
import tkinter as tk

from ollama_gui.utils import theme

_INLINE_TOKEN_RE = re.compile(
    r"`([^`\n]+)`"
    r"|\*\*([^*\n]+)\*\*"
    r"|\*([^*\n]+)\*"
)
_BULLET_RE = re.compile(r"^(\s*)[-*]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^(\s*)(\d+\.)\s+(.*)$")
_QUOTE_RE = re.compile(r"^>\s?(.*)$")


class MarkdownTranscriptHelper:
    """Stateless helper for rendering Markdown and search highlights into a ``tk.Text`` widget."""

    @staticmethod
    def apply_theme_tags(tb: tk.Text, dark: bool) -> None:
        """Configure Markdown and search tags on *tb* for dark or light appearance."""
        tb.tag_configure(
            "md_h1",
            foreground="#60a5fa" if dark else "#1d4ed8",
            font=theme.tk_font(18, "bold", widget=tb),
            spacing1=6,
            spacing3=3,
        )
        tb.tag_configure(
            "md_h2",
            foreground="#38bdf8" if dark else "#0369a1",
            font=theme.tk_font(16, "bold", widget=tb),
            spacing1=5,
            spacing3=2,
        )
        tb.tag_configure(
            "md_h3",
            foreground="#93c5fd" if dark else "#2563eb",
            font=theme.tk_font(14, "bold", widget=tb),
            spacing1=4,
            spacing3=2,
        )
        tb.tag_configure(
            "md_bold",
            foreground="#f8fafc" if dark else "#0f172a",
            font=theme.tk_font(14, "bold", widget=tb),
        )
        tb.tag_configure(
            "md_italic",
            font=theme.tk_font(14, slant="italic", widget=tb),
        )
        tb.tag_configure(
            "md_code_inline",
            foreground="#38bdf8" if dark else "#0369a1",
            background="#1e293b" if dark else "#e2e8f0",
            font=theme.tk_font(13, mono=True, widget=tb),
        )
        tb.tag_configure(
            "md_code_block",
            foreground="#e2e8f0" if dark else "#0f172a",
            background="#0f172a" if dark else "#f1f5f9",
            font=theme.tk_font(13, mono=True, widget=tb),
            lmargin1=14,
            lmargin2=14,
            rmargin=14,
        )
        tb.tag_configure(
            "md_bullet",
            foreground="#34d399" if dark else "#047857",
            lmargin1=14,
            lmargin2=24,
        )
        tb.tag_configure(
            "md_quote",
            foreground="#94a3b8" if dark else "#475569",
            background="#0f172a" if dark else "#f1f5f9",
            font=theme.tk_font(13, slant="italic", widget=tb),
            lmargin1=14,
            lmargin2=14,
        )
        tb.tag_configure(
            "search_match",
            background="#854d0e" if dark else "#fef08a",
            foreground="#fef08a" if dark else "#0f172a",
        )
        tb.tag_configure(
            "search_current",
            background="#d97706" if dark else "#f59e0b",
            foreground="#ffffff" if dark else "#0f172a",
        )
        tb.tag_raise("search_match")
        tb.tag_raise("search_current")

    @staticmethod
    def _insert_inline(tb: tk.Text, text: str, base_tags: tuple[str, ...] = ()) -> None:
        """Insert *text* into *tb*, applying inline code, bold, and italic tags."""
        pos = 0
        for match in _INLINE_TOKEN_RE.finditer(text):
            if match.start() > pos:
                chunk = text[pos:match.start()]
                if base_tags:
                    tb.insert("end", chunk, base_tags)
                else:
                    tb.insert("end", chunk)

            if match.group(1) is not None:
                tb.insert("end", match.group(1), base_tags + ("md_code_inline",))
            elif match.group(2) is not None:
                tb.insert("end", match.group(2), base_tags + ("md_bold",))
            elif match.group(3) is not None:
                tb.insert("end", match.group(3), base_tags + ("md_italic",))
            pos = match.end()

        if pos < len(text):
            tail = text[pos:]
            if base_tags:
                tb.insert("end", tail, base_tags)
            else:
                tb.insert("end", tail)

    @staticmethod
    def insert_markdown(tb: tk.Text, text: str) -> None:
        """Parse *text* as Markdown and insert formatted segments into *tb*."""
        if not text:
            return

        in_code_block = False
        for raw_line in text.splitlines(keepends=True):
            if raw_line.endswith("\r\n"):
                line, newline = raw_line[:-2], "\r\n"
            elif raw_line.endswith("\n"):
                line, newline = raw_line[:-1], "\n"
            else:
                line, newline = raw_line, ""

            stripped = line.strip()
            if stripped.startswith("```"):
                if not in_code_block:
                    in_code_block = True
                    continue
                if stripped == "```" or stripped.lstrip("`") == "":
                    in_code_block = False
                    continue

            if in_code_block:
                tb.insert("end", line + newline, "md_code_block")
                continue

            if line.startswith("### "):
                tb.insert("end", line[4:] + newline, "md_h3")
                continue
            if line.startswith("## "):
                tb.insert("end", line[3:] + newline, "md_h2")
                continue
            if line.startswith("# "):
                tb.insert("end", line[2:] + newline, "md_h1")
                continue

            quote_match = _QUOTE_RE.match(line)
            if quote_match:
                tb.insert("end", f"│ {quote_match.group(1)}{newline}", "md_quote")
                continue

            bullet_match = _BULLET_RE.match(line)
            if bullet_match:
                indent, content = bullet_match.group(1), bullet_match.group(2)
                tb.insert("end", f"{indent}• ", "md_bullet")
                MarkdownTranscriptHelper._insert_inline(tb, content + newline)
                continue

            num_match = _NUMBERED_RE.match(line)
            if num_match:
                indent, marker, content = num_match.group(1), num_match.group(2), num_match.group(3)
                tb.insert("end", f"{indent}{marker} ", "md_bullet")
                MarkdownTranscriptHelper._insert_inline(tb, content + newline)
                continue

            MarkdownTranscriptHelper._insert_inline(tb, line + newline)

    @staticmethod
    def search_all(tb: tk.Text, query: str) -> list[tuple[str, str]]:
        """Highlight all case-insensitive occurrences of *query* and return their ``(start, end)`` indices."""
        MarkdownTranscriptHelper.clear_search(tb)
        if not query:
            return []

        matches: list[tuple[str, str]] = []
        count_var = tk.IntVar(tb)
        idx = "1.0"
        while True:
            pos = tb.search(query, idx, stopindex="end", nocase=True, count=count_var)
            if not pos:
                break
            length = count_var.get()
            if length <= 0:
                break
            end_pos = f"{pos}+{length}c"
            tb.tag_add("search_match", pos, end_pos)
            matches.append((pos, end_pos))
            idx = end_pos
        return matches

    @staticmethod
    def highlight_current(tb: tk.Text, matches: list[tuple[str, str]], index: int) -> None:
        """Highlight ``matches[index % len(matches)]`` with ``search_current`` and scroll it into view."""
        tb.tag_remove("search_current", "1.0", "end")
        if not matches:
            return
        start, end = matches[index % len(matches)]
        tb.tag_add("search_current", start, end)
        tb.see(start)

    @staticmethod
    def clear_search(tb: tk.Text) -> None:
        """Remove all ``search_match`` and ``search_current`` tags from *tb*."""
        tb.tag_remove("search_match", "1.0", "end")
        tb.tag_remove("search_current", "1.0", "end")
