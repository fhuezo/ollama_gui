"""Unit and headless UI tests for scheduled local automations."""

from __future__ import annotations

import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import customtkinter as ctk

from ollama_gui.services.automation_runner import (
    AUTOMATION_TEMPLATES,
    AutomationJob,
    AutomationRunRecord,
    AutomationRunner,
    compute_next_run,
)
from ollama_gui.views.automations_view import AutomationsView


class _OfflineClient:
    def check_health(self) -> bool:
        return False


class _MockToolClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def check_health(self) -> bool:
        return True

    def chat(self, model: str, messages: list[dict], tools=None, **_kwargs) -> dict:
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "tools": tools,
            }
        )
        if len(self.calls) == 1:
            return {
                "content": "",
                "thinking": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "list_project_files",
                            "arguments": {},
                        }
                    }
                ],
                "meta": None,
                "aborted": False,
            }
        return {
            "content": "Audit complete: found sample.py.",
            "thinking": "",
            "tool_calls": [],
            "meta": None,
            "aborted": False,
        }


class TestComputeNextRun(unittest.TestCase):
    def test_interval_schedule(self) -> None:
        now = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
        job = AutomationJob(
            id="j1",
            name="Interval Job",
            prompt="Check",
            model="qwen3:8b",
            schedule_type="interval",
            interval_minutes=45,
        )
        nxt = compute_next_run(job, now_utc=now)
        self.assertEqual(nxt, "2026-05-01T10:45:00+00:00")

    def test_daily_schedule_same_day_future(self) -> None:
        now_local = datetime(2026, 5, 1, 1, 30, 0).astimezone()
        expected = datetime(2026, 5, 1, 2, 0, 0).astimezone().astimezone(timezone.utc).isoformat()
        job = AutomationJob(
            id="j2",
            name="Daily Job",
            prompt="Audit",
            model="qwen3:8b",
            schedule_type="daily",
            daily_time="02:00",
        )
        nxt = compute_next_run(job, now_utc=now_local.astimezone(timezone.utc))
        self.assertEqual(nxt, expected)

    def test_daily_schedule_rolls_to_next_day(self) -> None:
        now_local = datetime(2026, 5, 1, 3, 0, 0).astimezone()
        expected = datetime(2026, 5, 2, 2, 0, 0).astimezone().astimezone(timezone.utc).isoformat()
        job = AutomationJob(
            id="j3",
            name="Daily Job",
            prompt="Audit",
            model="qwen3:8b",
            schedule_type="daily",
            daily_time="02:00",
        )
        nxt = compute_next_run(job, now_utc=now_local.astimezone(timezone.utc))
        self.assertEqual(nxt, expected)

    def test_daily_schedule_uses_local_timezone_not_utc(self) -> None:
        tz_minus5 = timezone(timedelta(hours=-5))
        job = AutomationJob(
            id="j4",
            name="Local TZ Job",
            prompt="Audit",
            model="qwen3:8b",
            schedule_type="daily",
            daily_time="02:00",
        )

        class _FakeUTC(datetime):
            def astimezone(self, tz=None):
                if tz is None:
                    return datetime(2026, 5, 1, 1, 30, 0, tzinfo=tz_minus5)
                return super().astimezone(tz)

        nxt = compute_next_run(job, now_utc=_FakeUTC(2026, 5, 1, 6, 30, 0, tzinfo=timezone.utc))
        self.assertEqual(nxt, "2026-05-01T07:00:00+00:00")


class TestAutomationRunner(unittest.TestCase):
    def test_crud_persistence_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "automations.json"
            runner = AutomationRunner(lambda: _OfflineClient(), store_path=store)
            job = runner.add_job(
                name="Nightly Audit",
                prompt="Run audit",
                model="qwen3:8b",
                project_path=tmp,
                schedule_type="daily",
                daily_time="03:15",
            )
            self.assertEqual(len(runner.list_jobs()), 1)

            updated = runner.update_job(job.id, name="Updated Audit", enabled=False)
            self.assertIsNotNone(updated)
            self.assertEqual(updated.name, "Updated Audit")
            self.assertFalse(updated.enabled)

            reloaded = AutomationRunner(lambda: _OfflineClient(), store_path=store)
            jobs = reloaded.list_jobs()
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].id, job.id)
            self.assertEqual(jobs[0].name, "Updated Audit")
            self.assertFalse(jobs[0].enabled)

            self.assertTrue(reloaded.delete_job(job.id))
            self.assertEqual(reloaded.list_jobs(), [])

            reloaded2 = AutomationRunner(lambda: _OfflineClient(), store_path=store)
            self.assertEqual(reloaded2.list_jobs(), [])

    def test_offline_run_records_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "automations.json"
            runner = AutomationRunner(lambda: _OfflineClient(), store_path=store)
            job = runner.add_job(
                name="Offline Check",
                prompt="Say hi",
                model="qwen3:8b",
            )

            done = threading.Event()
            records: list[AutomationRunRecord] = []

            def _on_done(rec: AutomationRunRecord) -> None:
                records.append(rec)
                done.set()

            thread = runner.run_job_now(job.id, on_complete=_on_done)
            self.assertIsNotNone(thread)
            self.assertTrue(done.wait(timeout=5.0))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].status, "skipped")

            refreshed = runner.get_job(job.id)
            self.assertIsNotNone(refreshed)
            self.assertEqual(refreshed.last_status, "skipped")
            self.assertEqual(len(runner.list_history(job_id=job.id)), 1)

    def test_run_job_now_with_tool_call_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            proj.mkdir()
            (proj / "sample.py").write_text("print('ok')\n", encoding="utf-8")

            store = Path(tmp) / "automations.json"
            client = _MockToolClient()
            mock_mcp = MagicMock()
            mock_mcp.get_ollama_tools.return_value = [
                {
                    "type": "function",
                    "function": {"name": "mcp__demo__ping", "description": "Ping", "parameters": {}},
                }
            ]
            fake_app = SimpleNamespace(mcp_manager=mock_mcp)
            runner = AutomationRunner(lambda: client, app=fake_app, store_path=store)
            job = runner.add_job(
                name="Tool Audit",
                prompt="List files in project",
                model="qwen3:8b",
                project_path=str(proj),
                use_tools=True,
            )

            done = threading.Event()
            records: list[AutomationRunRecord] = []

            def _on_done(rec: AutomationRunRecord) -> None:
                records.append(rec)
                done.set()

            runner.run_job_now(job.id, on_complete=_on_done)
            self.assertTrue(done.wait(timeout=5.0))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].status, "ok")
            self.assertIn("sample.py", records[0].output)
            self.assertEqual(len(client.calls), 2)
            second_msgs = client.calls[1]["messages"]
            tool_msgs = [m for m in second_msgs if m.get("role") == "tool"]
            self.assertEqual(len(tool_msgs), 1)
            self.assertEqual(tool_msgs[0].get("tool_name"), "list_project_files")
            self.assertIn("sample.py", tool_msgs[0]["content"])
            sent_tools = {t["function"]["name"] for t in client.calls[0]["tools"]}
            self.assertIn("list_project_files", sent_tools)
            self.assertFalse(any(name.startswith("mcp__") for name in sent_tools))
            mock_mcp.get_ollama_tools.assert_not_called()
            self.assertNotIn("create_file", sent_tools)
            self.assertNotIn("edit_file", sent_tools)
            self.assertNotIn("run_command", sent_tools)

    def test_listeners_and_plan_mode_denies_mutating_tools(self) -> None:
        class _MutatingClient:
            def __init__(self) -> None:
                self.step = 0

            def check_health(self) -> bool:
                return True

            def chat(self, model: str, messages: list[dict], tools=None, stop_event=None, **_kwargs) -> dict:
                self.step += 1
                if self.step == 1:
                    return {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "create_file", "arguments": {"path": "x.txt", "content": "bad"}}}
                        ],
                    }
                return {"content": f"Tool replied: {messages[-1]['content']}", "tool_calls": []}

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            proj.mkdir()
            runner = AutomationRunner(lambda: _MutatingClient(), store_path=Path(tmp) / "a.json")
            job = runner.add_job(
                name="Restricted",
                prompt="Try create",
                model="qwen3:8b",
                project_path=str(proj),
                use_tools=True,
            )
            heard: list[AutomationRunRecord] = []
            done = threading.Event()

            def _listener(rec: AutomationRunRecord) -> None:
                heard.append(rec)
                done.set()

            runner.add_listener(_listener)
            runner.run_job_now(job.id)
            self.assertTrue(done.wait(timeout=5.0))
            self.assertFalse((proj / "x.txt").exists())
            self.assertEqual(len(heard), 1)
            self.assertIn("denied", heard[0].output.lower())
            runner.remove_listener(_listener)


class TestAutomationsView(unittest.TestCase):
    def test_headless_view_mount_template_save_refresh_delete(self) -> None:
        self.assertIn("Nightly Project Audit", AUTOMATION_TEMPLATES)
        self.assertIn("Git Changes Digest", AUTOMATION_TEMPLATES)
        self.assertIn("TODO & Tech Debt Scanner", AUTOMATION_TEMPLATES)

        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "automations.json"
            runner = AutomationRunner(lambda: _OfflineClient(), store_path=store)
            fake_app = SimpleNamespace(
                automation_runner=runner,
                client=_OfflineClient(),
                model_manager=None,
            )

            root = ctk.CTk()
            root.withdraw()
            try:
                view = AutomationsView(root, app=fake_app)
                view.pack(fill="both", expand=True)
                root.update()

                view._on_template_selected("Nightly Project Audit")
                view._model_combo.set("qwen3:8b")
                view._save_new_job()
                root.update()

                jobs = runner.list_jobs()
                self.assertEqual(len(jobs), 1)
                self.assertEqual(jobs[0].name, "Nightly Project Audit")

                view._toggle_output(jobs[0].id)
                root.update()
                self.assertIn(jobs[0].id, view._expanded_outputs)

                view._on_delete_job(jobs[0].id)
                root.update()
                self.assertEqual(runner.list_jobs(), [])
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
