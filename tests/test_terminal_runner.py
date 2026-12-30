"""Unit tests for terminal_runner: classification, policies, execution, diff, and git status."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from ollama_gui.services.terminal_runner import (
    TerminalRunner,
    classify_command,
    compute_unified_diff,
    get_git_status_map,
)


class TestClassifyCommand(unittest.TestCase):
    """Verify command safety classification."""

    def test_blocked_patterns(self) -> None:
        blocked = [
            "rm -rf /",
            "RM -RF ~",
            "Format-Volume -DriveLetter C",
            "format c:",
            "format d:",
            "rd /s /q c:\\",
            "rd c:/ /q /s",
            "rmdir /q /s d:/",
            "del /s /q c:\\",
            "del /q /s e:\\",
            "shutdown /s /t 0",
            "Restart-Computer -Force",
            "Remove-Item C:\\ -Recurse -Force",
            "Remove-Item -Recurse -Force D:\\",
            "ri -r c:/",
            "rm -r d:\\",
            "   ",
        ]
        for cmd in blocked:
            with self.subTest(cmd=cmd):
                self.assertEqual(classify_command(cmd), "blocked")

    def test_read_only_commands(self) -> None:
        readonly = [
            "git status",
            "git diff --stat",
            "git log -n 5",
            "pytest tests/ -v",
            "python -m unittest discover -s tests",
            "ruff check ollama_gui/",
            "dir",
            "ls -la",
            "Get-ChildItem",
            "Select-String -Pattern foo",
            "rg TerminalRunner",
            "findstr /s foo *.py",
            "where python",
            "python -V",
            "python --version",
            "node -v",
            "node --version",
            "cargo check",
            "npm test",
            "cat README.md",
            "type README.md",
            "Get-Content README.md",
            "echo hello",
        ]
        for cmd in readonly:
            with self.subTest(cmd=cmd):
                self.assertEqual(classify_command(cmd), "read_only")

    def test_mutating_commands(self) -> None:
        mutating = [
            "pip install requests",
            "git commit -m 'test'",
            "ruff check --fix ollama_gui/",
            "echo hello > out.txt",
            "git status && rm temp.txt",
            "git status; whoami",
            "mkdir new_folder",
            "python -c \"print('hi')\"",
            "python -v",
            "python -v -c \"print('hi')\"",
            "python -V -c \"print('hi')\"",
            "node -v -e \"console.log(1)\"",
            "echo hello & whoami",
            "echo hello\nwhoami",
            "echo hello\rwhoami",
            "echo (whoami)",
            "echo @(whoami)",
        ]
        for cmd in mutating:
            with self.subTest(cmd=cmd):
                self.assertEqual(classify_command(cmd), "mutating")


class TestTerminalRunner(unittest.TestCase):
    """Verify TerminalRunner policies, execution, timeout, and abort behavior."""

    def test_invalid_policy_raises(self) -> None:
        with self.assertRaises(ValueError):
            TerminalRunner(policy="invalid_policy")

    def test_empty_and_blocked_rejected(self) -> None:
        cb = MagicMock(return_value=True)
        runner = TerminalRunner(policy="auto_all", approval_cb=cb)

        empty_res = runner.run("   ", cwd=".")
        self.assertFalse(empty_res.ok)
        self.assertEqual(empty_res.exit_code, -1)

        blocked_res = runner.run("shutdown /s", cwd=".")
        self.assertFalse(blocked_res.ok)
        self.assertEqual(blocked_res.exit_code, -1)
        self.assertEqual(blocked_res.category, "blocked")
        self.assertIn("blocked", blocked_res.stderr.lower())
        cb.assert_not_called()

    def test_ask_policy(self) -> None:
        no_cb_runner = TerminalRunner(policy="ask", approval_cb=None)
        denied_no_cb = no_cb_runner.run("echo hello", cwd=".")
        self.assertFalse(denied_no_cb.ok)
        self.assertIn("no approval callback", denied_no_cb.stderr.lower())

        deny_cb = MagicMock(return_value=False)
        deny_runner = TerminalRunner(policy="ask", approval_cb=deny_cb)
        denied = deny_runner.run("echo hello", cwd=".")
        self.assertFalse(denied.ok)
        self.assertIn("denied", denied.stderr.lower())
        deny_cb.assert_called_once_with("echo hello", "read_only")

        allow_cb = MagicMock(return_value=True)
        allow_runner = TerminalRunner(policy="ask", approval_cb=allow_cb)
        res = allow_runner.run("echo hello", cwd=".")
        self.assertTrue(res.ok)
        self.assertIn("hello", res.stdout.lower())
        allow_cb.assert_called_once_with("echo hello", "read_only")

    def test_auto_readonly_policy(self) -> None:
        cb = MagicMock(return_value=False)
        runner = TerminalRunner(policy="auto_readonly", approval_cb=cb)

        ro_res = runner.run("echo hello", cwd=".")
        self.assertTrue(ro_res.ok)
        self.assertIn("hello", ro_res.stdout.lower())
        cb.assert_not_called()

        mut_res = runner.run("python -c \"print('mut')\"", cwd=".")
        self.assertFalse(mut_res.ok)
        self.assertIn("denied", mut_res.stderr.lower())
        cb.assert_called_once()

        no_cb_runner = TerminalRunner(policy="auto_readonly", approval_cb=None)
        no_cb_res = no_cb_runner.run("python -c \"print('mut')\"", cwd=".")
        self.assertFalse(no_cb_res.ok)
        self.assertIn("no approval callback", no_cb_res.stderr.lower())

    def test_auto_all_policy_and_truncation(self) -> None:
        cb = MagicMock(return_value=False)
        runner = TerminalRunner(policy="auto_all", approval_cb=cb)
        py = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
        res = runner.run(f'{py} -c "print(\'A\' * 200)"', cwd=".", max_chars=50)
        self.assertTrue(res.ok, msg=res.stderr)
        self.assertEqual(res.category, "mutating")
        self.assertLessEqual(len(res.stdout), 50)
        cb.assert_not_called()

    def test_stop_event_abort(self) -> None:
        runner = TerminalRunner(policy="auto_all")
        stop_event = threading.Event()
        timer = threading.Timer(0.25, stop_event.set)
        timer.start()
        try:
            py = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
            res = runner.run(
                f'{py} -c "import time; time.sleep(10)"',
                cwd=".",
                timeout_sec=10,
                stop_event=stop_event,
            )
        finally:
            timer.cancel()

        self.assertFalse(res.ok)
        self.assertTrue(res.aborted)
        self.assertFalse(res.timed_out)
        self.assertLess(res.duration_sec, 5.0)

    def test_short_timeout(self) -> None:
        runner = TerminalRunner(policy="auto_all")
        py = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
        res = runner.run(
            f'{py} -c "import time; time.sleep(10)"',
            cwd=".",
            timeout_sec=1,
        )
        self.assertFalse(res.ok)
        self.assertTrue(res.timed_out)
        self.assertFalse(res.aborted)
        self.assertLess(res.duration_sec, 5.0)

    def test_partial_output_survives_timeout(self) -> None:
        runner = TerminalRunner(policy="auto_all")
        py = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
        res = runner.run(
            f'{py} -c "import sys, time; sys.stdout.write(\'partial_ok\\n\'); sys.stdout.flush(); time.sleep(10)"',
            cwd=".",
            timeout_sec=1,
        )
        self.assertFalse(res.ok)
        self.assertTrue(res.timed_out)
        self.assertIn("partial_ok", res.stdout)


class TestDiffAndGitStatus(unittest.TestCase):
    """Verify compute_unified_diff and get_git_status_map."""

    def test_compute_unified_diff_identical(self) -> None:
        self.assertEqual(compute_unified_diff("hello\n", "hello\n", "a.py"), "")

    def test_compute_unified_diff_changed(self) -> None:
        diff = compute_unified_diff("line1\nline2\n", "line1\nline2_edited\n", "pkg/mod.py")
        self.assertIn("--- a/pkg/mod.py", diff)
        self.assertIn("+++ b/pkg/mod.py", diff)
        self.assertIn("-line2", diff)
        self.assertIn("+line2_edited", diff)

    def test_get_git_status_map_non_git_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(get_git_status_map(tmp), {})

    def test_get_git_status_map_mocked_porcelain(self) -> None:
        porcelain = (
            " M ollama_gui/app.py\n"
            "A  ollama_gui/services/terminal_runner.py\n"
            "?? tests/test_terminal_runner.py\n"
            "R  old_name.py -> new_name.py\n"
            " D removed.py\n"
            ' M "dir with space/file.py"\n'
        )
        mock_proc = MagicMock(returncode=0, stdout=porcelain)
        with patch("ollama_gui.services.terminal_runner.subprocess.run", return_value=mock_proc):
            status = get_git_status_map("G:/fake/repo")

        self.assertEqual(
            status,
            {
                "ollama_gui/app.py": "M",
                "ollama_gui/services/terminal_runner.py": "A",
                "tests/test_terminal_runner.py": "?",
                "new_name.py": "R",
                "removed.py": "D",
                "dir with space/file.py": "M",
            },
        )

    def test_get_git_status_map_timeout_returns_empty(self) -> None:
        with patch(
            "ollama_gui.services.terminal_runner.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="git", timeout=3),
        ):
            self.assertEqual(get_git_status_map("G:/fake/repo"), {})


if __name__ == "__main__":
    unittest.main()
