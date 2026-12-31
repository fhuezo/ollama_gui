"""Unit tests for v1.9.7 agent loop primitives, task checklist, loop guard, and Brainstorm integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel
from ollama_gui.services.agent_loop import (
    ACT_DONT_ANNOUNCE_INSTRUCTION,
    DEFAULT_MAX_AGENT_STEPS,
    MAX_AUTO_NUDGES,
    MAX_CONSECUTIVE_TOOL_ERRORS,
    LoopGuard,
    TaskChecklist,
    TaskItem,
    is_deferred_action_promise,
)
from ollama_gui.services.brainstorm_store import BrainstormStore
from ollama_gui.services.brainstorm_tools import BrainstormToolRegistry
from ollama_gui.services.terminal_runner import CommandResult, TerminalRunner
from ollama_gui.utils import config


class TestDeferredActionDetection(unittest.TestCase):
    """Tests for is_deferred_action_promise()."""

    def test_triggers_on_deferred_phrases_and_narration(self) -> None:
        positives = [
            "I'll check the project files now.",
            "Let me run pytest on the test suite.",
            "I am going to read ollama_gui/app.py next.",
            "Next, I'll search for `TerminalRunner`.",
            "One moment while I check the repository status.",
            "Hold on, give me a second to look up the API.",
            "[Searching web for ollama tool calling]",
            "[Running pytest...]\n\nPreparing results.",
        ]
        for text in positives:
            with self.subTest(text=text):
                self.assertTrue(is_deferred_action_promise(text))

    def test_long_report_with_short_deferred_ending_triggers(self) -> None:
        long_intro = "Here is a detailed summary of the architecture. " * 20  # > 650 chars
        text = f"{long_intro}\n\nLet me run the unit tests now."
        self.assertGreater(len(text), 650)
        self.assertTrue(is_deferred_action_promise(text))

    def test_non_triggers(self) -> None:
        long_completed = "All checks passed and the implementation is complete. " * 18
        negatives = [
            "",
            "   \n\t ",
            "Let me check that for you?",
            "I found the bug. Would you like me to fix it",
            "I reviewed the diff. Should I run the tests now",
            "Do you want me to install the package",
            "I checked the files and verified all tests pass.",
            long_completed,
        ]
        for text in negatives:
            with self.subTest(text=text[:40]):
                self.assertFalse(is_deferred_action_promise(text))


class TestTaskChecklist(unittest.TestCase):
    """Tests for TaskItem and TaskChecklist."""

    def test_update_normalization_and_cap(self) -> None:
        checklist = TaskChecklist()
        raw = [{"title": "", "status": "done"}, {"title": "   ", "status": "pending"}]
        for i in range(15):
            raw.append({"title": f"Step {i + 1}", "status": "INVALID" if i == 0 else "IN_PROGRESS"})

        items = checklist.update(raw)
        self.assertEqual(len(items), 12)
        self.assertEqual(items[0], TaskItem(title="Step 1", status="pending"))
        self.assertEqual(items[1], TaskItem(title="Step 2", status="in_progress"))
        self.assertTrue(checklist.has_incomplete())
        self.assertTrue(checklist.has_in_progress())

    def test_summary_markdown_and_clear(self) -> None:
        checklist = TaskChecklist()
        self.assertEqual(checklist.summary_line(), "0 tasks")
        self.assertEqual(checklist.format_markdown(), "No tasks.")
        self.assertFalse(checklist.has_incomplete())
        self.assertFalse(checklist.has_in_progress())

        checklist.update(
            [
                {"title": "Inspect code", "status": "done"},
                {"title": "Run unit tests", "status": "in_progress"},
                {"title": "Skip extra", "status": "skipped"},
                {"title": "Final check", "status": "pending"},
            ]
        )
        self.assertEqual(checklist.summary_line(), "1/4 done · ▶ Run unit tests")
        self.assertTrue(checklist.has_incomplete())
        self.assertTrue(checklist.has_in_progress())
        md = checklist.format_markdown()
        self.assertIn("- [x] Inspect code", md)
        self.assertIn("- [~] Run unit tests", md)
        self.assertIn("- [-] Skip extra", md)
        self.assertIn("- [ ] Final check", md)

        checklist.update(
            [
                {"title": "Inspect code", "status": "done"},
                {"title": "Run unit tests", "status": "done"},
            ]
        )
        self.assertEqual(checklist.summary_line(), "2/2 done ✓")
        self.assertFalse(checklist.has_incomplete())
        self.assertFalse(checklist.has_in_progress())

        checklist.update(
            [
                {"title": "Inspect code", "status": "done"},
                {"title": "Run unit tests", "status": "pending"},
            ]
        )
        self.assertEqual(checklist.summary_line(), "1/2 done")

        checklist.clear()
        self.assertEqual(checklist.items, [])
        self.assertEqual(checklist.summary_line(), "0 tasks")


class TestLoopGuard(unittest.TestCase):
    """Tests for LoopGuard duplicate and consecutive-error detection."""

    def test_identical_repeat_hint_then_abort(self) -> None:
        guard = LoopGuard()
        call = [{"name": "read_file", "args": {"path": "a.py", "start_line": 1}}]
        self.assertIsNone(guard.record_step(call, [(True, "ok")]))
        hint = guard.record_step(call, [(True, "ok")])
        self.assertIsNotNone(hint)
        self.assertNotEqual(hint, "abort_stuck")
        self.assertIn("repeated", hint.lower())
        self.assertEqual(guard.record_step(call, [(True, "ok")]), "abort_stuck")

    def test_consecutive_errors_abort_and_success_resets(self) -> None:
        guard = LoopGuard()
        self.assertIsNone(guard.record_step([{"name": "t1", "args": {"x": 1}}], [(False, "err")]))
        self.assertIsNone(guard.record_step([{"name": "t2", "args": {"x": 2}}], [(False, "err")]))
        # Success resets error streak
        self.assertIsNone(guard.record_step([{"name": "t3", "args": {"x": 3}}], [(True, "ok")]))
        # Now 3 consecutive errors abort
        self.assertIsNone(guard.record_step([{"name": "t4", "args": {"x": 4}}], [(False, "err")]))
        self.assertIsNone(guard.record_step([{"name": "t5", "args": {"x": 5}}], [(False, "err")]))
        self.assertEqual(
            guard.record_step([{"name": "t6", "args": {"x": 6}}], [(False, "err")]),
            "abort_stuck",
        )


class TestToolsUpdateTasksAndTimeout(unittest.TestCase):
    """Tests for BrainstormToolRegistry.update_tasks and 300s command timeout clamping."""

    def test_update_tasks_callback_plan_mode_and_schema(self) -> None:
        updates: list[list[TaskItem]] = []
        reg = BrainstormToolRegistry(
            lambda: "",
            permission_mode_getter=lambda: "request_review",
            tool_approval_cb=None,
            on_tasks_updated=updates.append,
        )
        plan_tools = reg.get_ollama_tools(include_files=False, include_web=False, include_self=False, include_mcp=False, plan_mode=True)
        names = [t["function"]["name"] for t in plan_tools]
        self.assertIn("update_tasks", names)

        res = reg.execute(
            "update_tasks",
            {
                "steps": [
                    {"title": "Read code", "status": "done"},
                    {"title": "Write tests", "status": "in_progress"},
                ]
            },
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.summary, "1/2 done · ▶ Write tests")
        self.assertIn("- [x] Read code", res.output)
        self.assertEqual(len(updates), 1)
        self.assertEqual(len(updates[0]), 2)

    def test_run_command_clamps_timeout_up_to_300(self) -> None:
        runner = MagicMock()
        runner.run.return_value = CommandResult(
            ok=True,
            exit_code=0,
            stdout="ok",
            stderr="",
            duration_sec=0.1,
            timed_out=False,
            aborted=False,
            category="read_only",
        )
        reg = BrainstormToolRegistry(lambda: ".", terminal_runner=runner)

        tools = reg.get_ollama_tools(include_files=False, include_web=False, include_self=False, include_mcp=False)
        run_cmd_schema = next(t for t in tools if t["function"]["name"] == "run_command")
        self.assertIn("300", run_cmd_schema["function"]["parameters"]["properties"]["timeout_sec"]["description"])

        reg.run_command("git status", timeout_sec=999)
        self.assertEqual(runner.run.call_args.kwargs["timeout_sec"], 300)

        reg.run_command("git status", timeout_sec=-5)
        self.assertEqual(runner.run.call_args.kwargs["timeout_sec"], 1)

        reg.run_command("git status", timeout_sec=240)
        self.assertEqual(runner.run.call_args.kwargs["timeout_sec"], 240)

    def test_terminal_runner_clamps_timeout_to_300(self) -> None:
        runner = TerminalRunner(policy="auto_all")
        with patch("ollama_gui.services.terminal_runner.subprocess.Popen", side_effect=OSError("stop")):
            res = runner.run("echo hi", cwd=".", timeout_sec=999)
        self.assertFalse(res.ok)
        # Verify timeout clamp logic directly via monkeypatched clock/poll
        mock_proc = MagicMock()
        mock_proc.stdout = None
        mock_proc.stderr = None
        mock_proc.returncode = None
        mock_proc.poll.return_value = None
        with (
            patch("ollama_gui.services.terminal_runner.subprocess.Popen", return_value=mock_proc),
            patch("ollama_gui.services.terminal_runner._terminate_process_tree"),
            patch("ollama_gui.services.terminal_runner.time.monotonic", side_effect=[0.0, 299.0, 300.1, 300.2]),
            patch("ollama_gui.services.terminal_runner.time.sleep"),
        ):
            timed = runner.run("echo hi", cwd=".", timeout_sec=600)
        self.assertTrue(timed.timed_out)
        self.assertIn("300s", timed.stderr)


class TestBrainstormAgentLoopIntegration(unittest.TestCase):
    """Mocked BrainstormView._start_turn tests for auto-nudge, live task strip, stuck guard & wrap-up."""

    def _run_with_view(self, test_fn):
        from ollama_gui.views.brainstorm_view import BrainstormView

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / "sample.txt").write_text("hello world\n", encoding="utf-8")
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            config._CONFIG_DIR = tmp_path
            config._CONFIG_FILE = tmp_path / "config.json"
            config._config = None
            config.save({"brainstorm_tools_enabled": True})

            root = ctk.CTk()
            root.withdraw()
            view = None
            try:
                fake_app = MagicMock()
                fake_app.mcp_manager = MagicMock()
                fake_app.mcp_manager.list_servers.return_value = []
                fake_app.model_manager.refresh_models.return_value = [
                    LocalModel(
                        name="gemma4:latest",
                        size=1000,
                        size_display="1.0 KB",
                        digest="sha256:gemma4",
                        modified_at="2026-01-01T00:00:00Z",
                    )
                ]
                store = BrainstormStore(store_file=tmp_path / "threads.json")
                with (
                    patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
                    patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
                    patch.object(BrainstormView, "_refresh_audio_devices"),
                    patch(
                        "ollama_gui.views.brainstorm_view.run_in_thread",
                        side_effect=lambda fn, on_success=None, on_error=None: (
                            on_success(fn()) if on_success else fn()
                        ),
                    ),
                ):
                    mock_hk.return_value.start.return_value = (False, "disabled")
                    view = BrainstormView(root, app=fake_app)
                    view._display_to_model = {"Gemma 4": "gemma4:latest"}
                    view._model_to_display = {"gemma4:latest": "Gemma 4"}
                    view._model_var.set("Gemma 4")
                    view._active_model_name = "gemma4:latest"
                    view._active_project_path = str(tmp_path)
                    view._active_thread = store.create_thread(project_path=str(tmp_path), model="gemma4:latest")
                    root.update()
                    test_fn(root, view, fake_app)
            finally:
                if view is not None:
                    try:
                        view.shutdown()
                    except Exception:
                        pass
                try:
                    root.destroy()
                except Exception:
                    pass
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_deferred_action_auto_nudge_and_task_strip(self) -> None:
        def _body(root, view, fake_app) -> None:
            api_msgs = view._build_api_messages("Check files", tools_enabled=True)
            self.assertIn(ACT_DONT_ANNOUNCE_INSTRUCTION, api_msgs[0]["content"])

            responses = [
                {"content": "Let me update the task list and check the files now.", "thinking": "", "tool_calls": []},
                {
                    "content": "",
                    "thinking": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "update_tasks",
                                "arguments": {"steps": [{"title": "List project files", "status": "in_progress"}]},
                            }
                        },
                        {"function": {"name": "list_project_files", "arguments": {}}},
                    ],
                },
                {"content": "Still reviewing the directory.", "thinking": "", "tool_calls": []},
                {
                    "content": "",
                    "thinking": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "update_tasks",
                                "arguments": {"steps": [{"title": "List project files", "status": "done"}]},
                            }
                        },
                    ],
                },
                {"content": "Found `sample.txt`.", "thinking": "", "tool_calls": [], "meta": {}},
            ]
            fake_app.client.chat.side_effect = responses

            with patch(
                "ollama_gui.views.brainstorm_view.run_in_thread",
                side_effect=lambda fn, on_success=None, on_error=None: (
                    on_success(fn()) if on_success else fn()
                ),
            ):
                view._start_turn("Check files")
                root.update()

            self.assertEqual(fake_app.client.chat.call_count, 5)
            transcript = view._transcript._textbox.get("1.0", "end")
            self.assertIn("Continuing announced action", transcript)
            self.assertIn("Found", transcript)
            self.assertEqual(view._task_strip_frame.winfo_manager(), "grid")
            self.assertIn("1/1 done ✓", view._task_strip_lbl.cget("text"))

            view._clear_session()
            root.update()
            self.assertEqual(view._task_strip_frame.winfo_manager(), "")

        self._run_with_view(_body)

    def test_stuck_loop_triggers_wrapup_without_tools(self) -> None:
        def _body(root, view, fake_app) -> None:
            repeated_call = [
                {"function": {"name": "read_file", "arguments": {"path": "missing.txt"}}}
            ]
            fake_app.client.chat.side_effect = [
                {"content": "", "thinking": "", "tool_calls": repeated_call},
                {"content": "", "thinking": "", "tool_calls": repeated_call},
                {"content": "", "thinking": "", "tool_calls": repeated_call},
                {"content": "Stopped retrying missing.txt.", "thinking": "", "tool_calls": [], "meta": {}},
            ]

            with patch(
                "ollama_gui.views.brainstorm_view.run_in_thread",
                side_effect=lambda fn, on_success=None, on_error=None: (
                    on_success(fn()) if on_success else fn()
                ),
            ):
                view._start_turn("Read missing.txt")
                root.update()

            self.assertEqual(fake_app.client.chat.call_count, MAX_CONSECUTIVE_TOOL_ERRORS + 1)
            last_call_kwargs = fake_app.client.chat.call_args_list[-1].kwargs
            self.assertIsNone(last_call_kwargs["tools"])
            self.assertIn("Stopped retrying missing.txt.", view._transcript._textbox.get("1.0", "end"))

        self._run_with_view(_body)

    def test_step_ceiling_triggers_wrapup_without_tools(self) -> None:
        def _body(root, view, fake_app) -> None:
            self.assertEqual(DEFAULT_MAX_AGENT_STEPS, 25)
            self.assertEqual(MAX_AUTO_NUDGES, 2)
            step_responses = [
                {
                    "content": "",
                    "thinking": "",
                    "tool_calls": [{"function": {"name": "list_project_files", "arguments": {"subdir": "", "pattern": f"*.{i}"}}}],
                }
                for i in range(DEFAULT_MAX_AGENT_STEPS)
            ]
            step_responses.append(
                {"content": "Reached 25-step limit summary.", "thinking": "", "tool_calls": [], "meta": {}}
            )
            fake_app.client.chat.side_effect = step_responses

            with patch(
                "ollama_gui.views.brainstorm_view.run_in_thread",
                side_effect=lambda fn, on_success=None, on_error=None: (
                    on_success(fn()) if on_success else fn()
                ),
            ):
                view._start_turn("Run 25 steps")
                root.update()

            self.assertEqual(fake_app.client.chat.call_count, DEFAULT_MAX_AGENT_STEPS + 1)
            last_call_kwargs = fake_app.client.chat.call_args_list[-1].kwargs
            self.assertIsNone(last_call_kwargs["tools"])
            self.assertIn("Reached 25-step limit summary.", view._transcript._textbox.get("1.0", "end"))

        self._run_with_view(_body)


if __name__ == "__main__":
    unittest.main()
