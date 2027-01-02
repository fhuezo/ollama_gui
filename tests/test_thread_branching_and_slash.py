"""Unit tests for BrainstormStore thread branching/truncation and SlashPalette."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import customtkinter as ctk

from ollama_gui.services.brainstorm_store import BrainstormStore
from ollama_gui.utils import theme
from ollama_gui.views.components.slash_palette import SlashPalette, filter_items


class TestBrainstormStoreBranching(unittest.TestCase):
    """Tests for BrainstormStore.fork_thread and truncate_thread_messages."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store_file = Path(self._tmp.name) / "threads.json"
        self.store = BrainstormStore(store_file=self.store_file)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_thread(self):
        thread = self.store.create_thread(
            project_path=r"G:\DevProjects\sample",
            title="Architecture Plan",
            model="qwen3:14b",
            pinned_files=["README.md", "AGENTS.md"],
        )
        msgs = [
            {"role": "user", "content": "Step 0", "meta": {"tags": ["init"]}},
            {"role": "assistant", "content": "Reply 1", "meta": {"tokens": 42}},
            {"role": "user", "content": "Step 2", "meta": {"tags": ["follow"]}},
            {"role": "assistant", "content": "Reply 3"},
        ]
        updated = self.store.update_thread(thread.id, messages=msgs)
        assert updated is not None
        return updated

    def test_fork_thread_mid_thread_and_deep_copy_isolation(self) -> None:
        orig = self._seed_thread()
        forked = self.store.fork_thread(orig.id, up_to_msg_index=1)
        self.assertIsNotNone(forked)
        assert forked is not None

        self.assertNotEqual(forked.id, orig.id)
        self.assertEqual(forked.title, "Architecture Plan (branch)")
        self.assertEqual(forked.project_path, orig.project_path)
        self.assertEqual(forked.model, orig.model)
        self.assertEqual(forked.pinned_files, orig.pinned_files)
        self.assertEqual(len(forked.messages), 2)
        self.assertEqual([m["content"] for m in forked.messages], ["Step 0", "Reply 1"])

        # Deep copy isolation on nested dicts/lists and pinned_files
        forked.messages[0]["meta"]["tags"].append("mutated")
        forked.pinned_files.append("EXTRA.md")
        self.assertEqual(orig.messages[0]["meta"]["tags"], ["init"])
        self.assertEqual(orig.pinned_files, ["README.md", "AGENTS.md"])

        # Persistence reload check
        reloaded = BrainstormStore(store_file=self.store_file)
        reloaded_fork = reloaded.get_thread(forked.id)
        reloaded_orig = reloaded.get_thread(orig.id)
        self.assertIsNotNone(reloaded_fork)
        self.assertIsNotNone(reloaded_orig)
        assert reloaded_fork is not None and reloaded_orig is not None
        self.assertEqual(len(reloaded_fork.messages), 2)
        self.assertEqual(len(reloaded_orig.messages), 4)

    def test_fork_thread_full_and_index_clamping(self) -> None:
        orig = self._seed_thread()

        full_fork = self.store.fork_thread(orig.id, up_to_msg_index=None)
        assert full_fork is not None
        self.assertEqual(len(full_fork.messages), 4)

        past_end_fork = self.store.fork_thread(orig.id, up_to_msg_index=999)
        assert past_end_fork is not None
        self.assertEqual(len(past_end_fork.messages), 4)

        neg_one_fork = self.store.fork_thread(orig.id, up_to_msg_index=-1)
        assert neg_one_fork is not None
        self.assertEqual(neg_one_fork.messages, [])

        neg_five_fork = self.store.fork_thread(orig.id, up_to_msg_index=-5)
        assert neg_five_fork is not None
        self.assertEqual(neg_five_fork.messages, [])

    def test_fork_thread_does_not_stack_branch_suffix(self) -> None:
        orig = self._seed_thread()
        first_branch = self.store.fork_thread(orig.id)
        assert first_branch is not None
        self.assertEqual(first_branch.title, "Architecture Plan (branch)")

        second_branch = self.store.fork_thread(first_branch.id)
        assert second_branch is not None
        self.assertEqual(second_branch.title, "Architecture Plan (branch)")

    def test_fork_thread_missing_returns_none(self) -> None:
        self.assertIsNone(self.store.fork_thread("nonexistent-id"))
        self.assertIsNone(self.store.fork_thread(""))

    def test_truncate_thread_messages_rewind_and_persist(self) -> None:
        orig = self._seed_thread()
        prev_updated = orig.updated_at

        rewound = self.store.truncate_thread_messages(orig.id, 2)
        self.assertIsNotNone(rewound)
        assert rewound is not None
        self.assertEqual([m["content"] for m in rewound.messages], ["Step 0", "Reply 1"])
        self.assertGreaterEqual(rewound.updated_at, prev_updated)

        # Reload from disk
        reloaded = BrainstormStore(store_file=self.store_file).get_thread(orig.id)
        assert reloaded is not None
        self.assertEqual(len(reloaded.messages), 2)

        # Rewind to 0 (and negative clamps to 0)
        cleared = self.store.truncate_thread_messages(orig.id, 0)
        assert cleared is not None
        self.assertEqual(cleared.messages, [])

        reloaded_zero = BrainstormStore(store_file=self.store_file).get_thread(orig.id)
        assert reloaded_zero is not None
        self.assertEqual(reloaded_zero.messages, [])

    def test_truncate_thread_messages_missing_returns_none(self) -> None:
        self.assertIsNone(self.store.truncate_thread_messages("does-not-exist", 1))


class TestSlashFilterItems(unittest.TestCase):
    """Tests for pure helper filter_items."""

    ITEMS = [
        {"command": "/compact", "label": "Summarize old turns", "category": "Context"},
        {"command": "/clear", "label": "Clear current thread", "category": "Thread"},
        {"command": "/branch", "label": "Fork thread here", "category": "Thread"},
        {"command": "/rebranch", "label": "Create sub-branch", "category": "Workflow"},
        {"command": "/help", "label": "Show command guide", "category": "Guide"},
    ]

    def test_empty_or_slash_returns_all(self) -> None:
        self.assertEqual(filter_items(self.ITEMS, ""), self.ITEMS)
        self.assertEqual(filter_items(self.ITEMS, "   "), self.ITEMS)
        self.assertEqual(filter_items(self.ITEMS, "/"), self.ITEMS)

    def test_prefix_matches_precede_substring_matches(self) -> None:
        # "branch" prefixes "/branch" and is a substring of "/rebranch"
        res = filter_items(self.ITEMS, "/branch")
        self.assertEqual([x["command"] for x in res], ["/branch", "/rebranch"])

        res_no_slash = filter_items(self.ITEMS, "BRANCH")
        self.assertEqual([x["command"] for x in res_no_slash], ["/branch", "/rebranch"])

    def test_label_and_category_matches(self) -> None:
        res_label = filter_items(self.ITEMS, "summarize")
        self.assertEqual([x["command"] for x in res_label], ["/compact"])

        res_cat = filter_items(self.ITEMS, "thread")
        self.assertEqual([x["command"] for x in res_cat], ["/clear", "/branch"])

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(filter_items(self.ITEMS, "zzz_nothing"), [])


class TestSlashPaletteWidget(unittest.TestCase):
    """Headless Tk/CTk tests for SlashPalette overlay."""

    ITEMS = [
        {"command": "/compact", "label": "Summarize old turns", "category": "Context"},
        {"command": "/branch", "label": "Fork thread", "category": "Thread"},
        {"command": "/clear", "label": "Clear thread", "category": "Thread"},
        {"command": "/help", "label": "Show guide", "category": "Guide"},
    ]

    def test_show_move_confirm_and_autohide(self) -> None:
        root = ctk.CTk()
        root.withdraw()
        try:
            container = ctk.CTkFrame(root, width=600, height=400)
            container.pack(fill="both", expand=True)
            input_box = ctk.CTkTextbox(container, height=56)
            input_box.pack(side="bottom", fill="x")
            root.update()
            input_box.focus_set()
            root.update()

            selected: list[str] = []
            palette = SlashPalette(
                container,
                on_select=lambda cmd: selected.append(cmd),
                max_visible=3,
            )
            self.assertFalse(palette.is_visible())
            self.assertNotIsInstance(palette, ctk.CTkToplevel)

            # Show capped at max_visible=3
            shown = palette.show(self.ITEMS, "/")
            root.update()
            self.assertTrue(shown)
            self.assertTrue(palette.is_visible())
            self.assertEqual(len(palette._rows), 3)
            self.assertEqual(palette._selected_index, 0)
            self.assertEqual(palette._rows[0]["frame"].cget("fg_color"), theme.SURFACE_HOVER)
            self.assertEqual(palette._rows[0]["accent"].cget("fg_color"), theme.BLUE_BTN)

            # Wrap backward from 0 -> 2
            palette.move_selection(-1)
            root.update()
            self.assertEqual(palette._selected_index, 2)
            self.assertEqual(palette._rows[2]["frame"].cget("fg_color"), theme.SURFACE_HOVER)
            self.assertEqual(palette._rows[0]["frame"].cget("fg_color"), "transparent")

            # Wrap forward from 2 -> 0 -> 1
            palette.move_selection(2)
            root.update()
            self.assertEqual(palette._selected_index, 1)

            # Confirm invokes callback, hides, and returns command
            chosen = palette.confirm_selection()
            root.update()
            self.assertEqual(chosen, "/branch")
            self.assertEqual(selected, ["/branch"])
            self.assertFalse(palette.is_visible())

            # Confirm when hidden returns None
            self.assertIsNone(palette.confirm_selection())

            # Empty filter auto-hides and returns False
            self.assertTrue(palette.show(self.ITEMS, "/help"))
            self.assertTrue(palette.is_visible())
            self.assertFalse(palette.show(self.ITEMS, "/nomatch_xyz"))
            root.update()
            self.assertFalse(palette.is_visible())
        finally:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
