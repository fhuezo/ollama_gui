"""Unit tests for safe project file operations in brainstorm_store."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ollama_gui.services import brainstorm_store
from ollama_gui.services.brainstorm_store import (
    _resolve_in_project,
    delete_project_files,
    rename_project_file,
)


class TestWin32StructLayout(unittest.TestCase):
    """Verify Win32 SHFILEOPSTRUCTW alignment and size."""

    @unittest.skipUnless(sys.platform == "win32", "Windows-only SHFILEOPSTRUCTW test")
    def test_shfileopstructw_size(self) -> None:
        ptr_bytes = struct.calcsize("P")
        expected = 56 if ptr_bytes == 8 else 30
        self.assertEqual(ctypes.sizeof(brainstorm_store.SHFILEOPSTRUCTW), expected)


class TestResolveInProject(unittest.TestCase):
    """Tests for _resolve_in_project path containment and validation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.project = self.base / "project"
        self.project.mkdir()
        (self.project / "notes.md").write_text("hello", encoding="utf-8")
        (self.project / "sub").mkdir()
        (self.project / "sub" / "draft.txt").write_text("draft", encoding="utf-8")
        (self.project / ".git").mkdir()
        (self.project / ".git" / "config").write_text("git", encoding="utf-8")
        (self.project / ".ollama_brain").mkdir()
        (self.project / ".ollama_brain" / "meta.json").write_text("{}", encoding="utf-8")

        self.outside = self.base / "outside_secret.txt"
        self.outside.write_text("secret", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_paths(self) -> None:
        p1 = _resolve_in_project(str(self.project), "notes.md")
        self.assertEqual(p1, self.project / "notes.md")
        p2 = _resolve_in_project(str(self.project), "sub/draft.txt")
        self.assertEqual(p2, self.project / "sub" / "draft.txt")

    def test_rejects_invalid_project_root(self) -> None:
        with self.assertRaises(ValueError):
            _resolve_in_project("", "notes.md")
        with self.assertRaises(ValueError):
            _resolve_in_project(str(self.base / "does_not_exist"), "notes.md")
        with self.assertRaises(ValueError):
            _resolve_in_project(str(self.outside), "notes.md")

    def test_rejects_empty_root_traversal_absolute_and_reserved(self) -> None:
        bad_paths = [
            "",
            "   ",
            ".",
            "./",
            "..",
            "../outside_secret.txt",
            "sub/../../outside_secret.txt",
            "sub/../notes.md",
            "/etc/passwd",
            "\\Windows\\win.ini",
            "C:\\Windows\\win.ini",
            "C:notes.md",
            str(self.outside),
            ".git",
            ".git/config",
            ".GIT/config",
            ".ollama_brain",
            ".ollama_brain/meta.json",
            "sub/.git/hooks",
        ]
        for bad in bad_paths:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    _resolve_in_project(str(self.project), bad)

    def test_rejects_symlink_escaping_project(self) -> None:
        link_path = self.project / "escape_link.txt"
        try:
            os.symlink(self.outside, link_path)
        except (OSError, NotImplementedError):
            # Fallback when running without Windows Developer Mode / symlink privilege.
            with mock.patch.object(Path, "is_symlink", return_value=True), mock.patch.object(
                Path, "resolve", side_effect=[self.project, self.outside]
            ):
                with self.assertRaises(ValueError):
                    _resolve_in_project(str(self.project), "escape_link.txt")
            return

        with self.assertRaises(ValueError):
            _resolve_in_project(str(self.project), "escape_link.txt")


class TestRenameProjectFile(unittest.TestCase):
    """Tests for rename_project_file."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.project = self.base / "project"
        self.project.mkdir()
        (self.project / "root_a.txt").write_text("alpha", encoding="utf-8")
        (self.project / "existing.txt").write_text("keep", encoding="utf-8")
        (self.project / "sub").mkdir()
        (self.project / "sub" / "nested.md").write_text("nested", encoding="utf-8")
        (self.project / "other").mkdir()
        (self.project / ".git").mkdir()
        (self.project / ".git" / "config").write_text("git", encoding="utf-8")
        (self.project / ".ollama_brain").mkdir()
        (self.project / ".ollama_brain" / "state.json").write_text("{}", encoding="utf-8")
        self.outside = self.base / "outside.txt"
        self.outside.write_text("outside", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_rename_in_root_and_subdir(self) -> None:
        ok, new_rel, msg = rename_project_file(str(self.project), "root_a.txt", "root_b.txt")
        self.assertTrue(ok, msg)
        self.assertEqual(new_rel, "root_b.txt")
        self.assertFalse((self.project / "root_a.txt").exists())
        self.assertTrue((self.project / "root_b.txt").is_file())

        ok2, new_rel2, msg2 = rename_project_file(str(self.project), "sub/nested.md", "renamed.md")
        self.assertTrue(ok2, msg2)
        self.assertEqual(new_rel2, "sub/renamed.md")
        self.assertFalse((self.project / "sub" / "nested.md").exists())
        self.assertTrue((self.project / "sub" / "renamed.md").is_file())

    def test_valid_relative_move_within_project(self) -> None:
        ok, new_rel, msg = rename_project_file(str(self.project), "sub/nested.md", "other/moved.md")
        self.assertTrue(ok, msg)
        self.assertEqual(new_rel, "other/moved.md")
        self.assertFalse((self.project / "sub" / "nested.md").exists())
        self.assertEqual((self.project / "other" / "moved.md").read_text(encoding="utf-8"), "nested")

    @unittest.skipUnless(sys.platform == "win32", "Case-insensitive filesystem test")
    def test_case_only_rename_on_windows(self) -> None:
        (self.project / "CaseFile.txt").write_text("case", encoding="utf-8")
        ok, new_rel, msg = rename_project_file(str(self.project), "CaseFile.txt", "casefile.txt")
        self.assertTrue(ok, msg)
        self.assertEqual(new_rel, "casefile.txt")
        actual_names = [p.name for p in self.project.iterdir()]
        self.assertIn("casefile.txt", actual_names)

    def test_rejects_collision(self) -> None:
        ok, new_rel, _ = rename_project_file(str(self.project), "root_a.txt", "existing.txt")
        self.assertFalse(ok)
        self.assertEqual(new_rel, "")
        self.assertEqual((self.project / "existing.txt").read_text(encoding="utf-8"), "keep")
        self.assertTrue((self.project / "root_a.txt").exists())

        ok_dir, _, _ = rename_project_file(str(self.project), "root_a.txt", "sub")
        self.assertFalse(ok_dir)
        self.assertTrue((self.project / "root_a.txt").exists())

    def test_rejects_traversal_absolute_and_reserved(self) -> None:
        bad_targets = [
            "../outside_renamed.txt",
            "sub/../../escape.txt",
            "/tmp/escape.txt",
            "\\escape.txt",
            "C:\\escape.txt",
            ".git",
            ".git/config",
            ".ollama_brain",
            ".ollama_brain/x.txt",
            ".",
            "..",
            "",
            "   ",
        ]
        for target in bad_targets:
            with self.subTest(target=target):
                ok, new_rel, _ = rename_project_file(str(self.project), "root_a.txt", target)
                self.assertFalse(ok)
                self.assertEqual(new_rel, "")
                self.assertTrue((self.project / "root_a.txt").exists())

        for bad_src in ["../outside.txt", ".git/config", ".ollama_brain/state.json", str(self.outside)]:
            with self.subTest(bad_src=bad_src):
                ok, _, _ = rename_project_file(str(self.project), bad_src, "safe.txt")
                self.assertFalse(ok)
                self.assertTrue(self.outside.exists())

    def test_rejects_invalid_characters(self) -> None:
        for ch in '<>:"|?*\x00\n':
            with self.subTest(ch=repr(ch)):
                ok, new_rel, _ = rename_project_file(str(self.project), "root_a.txt", f"bad{ch}name.txt")
                self.assertFalse(ok)
                self.assertEqual(new_rel, "")
                self.assertTrue((self.project / "root_a.txt").exists())


class TestDeleteProjectFiles(unittest.TestCase):
    """Tests for delete_project_files."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.project = self.base / "project"
        self.project.mkdir()
        (self.project / "a.txt").write_text("a", encoding="utf-8")
        (self.project / "sub").mkdir()
        (self.project / "sub" / "b.txt").write_text("b", encoding="utf-8")
        (self.project / ".git").mkdir()
        (self.project / ".git" / "config").write_text("git", encoding="utf-8")
        (self.project / ".ollama_brain").mkdir()
        (self.project / ".ollama_brain" / "threads.json").write_text("[]", encoding="utf-8")
        self.outside = self.base / "outside_important.txt"
        self.outside.write_text("do not delete", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_delete_without_recycle_bin(self) -> None:
        deleted, failed = delete_project_files(
            str(self.project),
            ["a.txt", "sub/b.txt"],
            use_recycle_bin=False,
        )
        self.assertEqual(deleted, ["a.txt", "sub/b.txt"])
        self.assertEqual(failed, [])
        self.assertFalse((self.project / "a.txt").exists())
        self.assertFalse((self.project / "sub" / "b.txt").exists())

    @unittest.skipUnless(sys.platform == "win32", "Recycle Bin dispatch only runs on Windows")
    def test_delete_with_mocked_recycle_bin_success(self) -> None:
        with mock.patch.object(brainstorm_store, "_send_to_recycle_bin_win32", return_value=True) as mock_bin:
            deleted, failed = delete_project_files(
                str(self.project),
                ["a.txt"],
                use_recycle_bin=True,
            )
        self.assertEqual(deleted, ["a.txt"])
        self.assertEqual(failed, [])
        mock_bin.assert_called_once_with(self.project / "a.txt")

    @unittest.skipUnless(sys.platform == "win32", "Recycle Bin dispatch only runs on Windows")
    def test_delete_with_mocked_recycle_bin_failure_leaves_file_untouched(self) -> None:
        with mock.patch.object(brainstorm_store, "_send_to_recycle_bin_win32", return_value=False) as mock_bin:
            deleted, failed = delete_project_files(
                str(self.project),
                ["a.txt"],
                use_recycle_bin=True,
            )
        self.assertEqual(deleted, [])
        self.assertEqual(failed, [("a.txt", "Failed to move file to Recycle Bin")])
        self.assertTrue((self.project / "a.txt").is_file())
        mock_bin.assert_called_once_with(self.project / "a.txt")

    def test_rejects_traversal_absolute_outside_and_reserved_without_touching_files(self) -> None:
        bad_rels = [
            "../outside_important.txt",
            "sub/../../outside_important.txt",
            str(self.outside),
            "/outside_important.txt",
            "C:\\outside_important.txt",
            ".git/config",
            ".ollama_brain/threads.json",
            "sub",
            "missing.txt",
        ]
        deleted, failed = delete_project_files(
            str(self.project),
            bad_rels,
            use_recycle_bin=False,
        )
        self.assertEqual(deleted, [])
        self.assertEqual(len(failed), len(bad_rels))
        self.assertTrue(self.outside.is_file())
        self.assertTrue((self.project / ".git" / "config").is_file())
        self.assertTrue((self.project / ".ollama_brain" / "threads.json").is_file())
        self.assertTrue((self.project / "sub").is_dir())
        self.assertTrue((self.project / "a.txt").is_file())


if __name__ == "__main__":
    unittest.main()
