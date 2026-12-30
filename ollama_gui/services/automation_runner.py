"""Scheduled local automation runner and persistent job store."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from ollama_gui.services.brainstorm_tools import BrainstormToolRegistry
from ollama_gui.services.terminal_runner import TerminalRunner

_MAX_HISTORY = 50
_MAX_TOOL_STEPS = 6
_POLL_INTERVAL_SEC = 15.0

AUTOMATION_TEMPLATES: dict[str, dict[str, Any]] = {
    "Nightly Project Audit": {
        "name": "Nightly Project Audit",
        "prompt": (
            "Inspect the project structure, recent files, and test/lint status using read-only tools. "
            "Summarize any failing checks, risky patterns, or top 3 recommended improvements."
        ),
        "schedule_type": "daily",
        "daily_time": "02:00",
        "interval_minutes": 1440,
        "use_tools": True,
    },
    "Git Changes Digest": {
        "name": "Git Changes Digest",
        "prompt": (
            "Run `git status` and `git log -n 10 --oneline` (or `git diff`) in the project directory. "
            "Produce a concise digest of recent commits, uncommitted work, and any potential issues."
        ),
        "schedule_type": "daily",
        "daily_time": "09:00",
        "interval_minutes": 1440,
        "use_tools": True,
    },
    "TODO & Tech Debt Scanner": {
        "name": "TODO & Tech Debt Scanner",
        "prompt": (
            "Search the project files for `TODO`, `FIXME`, `HACK`, and `XXX` comments. "
            "Group findings by file and highlight the highest-priority items to address."
        ),
        "schedule_type": "interval",
        "daily_time": "02:00",
        "interval_minutes": 360,
        "use_tools": True,
    },
}


@dataclass
class AutomationJob:
    """Persistent definition and latest status of a scheduled automation."""

    id: str
    name: str
    prompt: str
    model: str
    project_path: str = ""
    schedule_type: str = "daily"  # "daily" | "interval"
    interval_minutes: int = 60
    daily_time: str = "02:00"
    enabled: bool = True
    use_tools: bool = True
    last_run_at: str = ""
    last_status: str = ""
    last_output: str = ""
    next_run_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutomationJob:
        sched = str(data.get("schedule_type") or "daily").strip().lower()
        if sched not in ("daily", "interval"):
            sched = "daily"
        try:
            interval = max(1, int(data.get("interval_minutes") or 60))
        except (TypeError, ValueError):
            interval = 60
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:10]),
            name=str(data.get("name") or "Untitled Automation"),
            prompt=str(data.get("prompt") or ""),
            model=str(data.get("model") or ""),
            project_path=str(data.get("project_path") or ""),
            schedule_type=sched,
            interval_minutes=interval,
            daily_time=str(data.get("daily_time") or "02:00"),
            enabled=bool(data.get("enabled", True)),
            use_tools=bool(data.get("use_tools", True)),
            last_run_at=str(data.get("last_run_at") or ""),
            last_status=str(data.get("last_status") or ""),
            last_output=str(data.get("last_output") or ""),
            next_run_at=str(data.get("next_run_at") or ""),
        )


@dataclass
class AutomationRunRecord:
    """Single execution record for an automation job."""

    job_id: str
    job_name: str
    started_at: str
    finished_at: str
    status: str  # "ok" | "error" | "skipped"
    summary: str
    output: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutomationRunRecord:
        status = str(data.get("status") or "error").strip().lower()
        if status not in ("ok", "error", "skipped"):
            status = "error"
        return cls(
            job_id=str(data.get("job_id") or ""),
            job_name=str(data.get("job_name") or ""),
            started_at=str(data.get("started_at") or ""),
            finished_at=str(data.get("finished_at") or ""),
            status=status,
            summary=str(data.get("summary") or ""),
            output=str(data.get("output") or ""),
        )


def _parse_iso_utc(raw: str) -> datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_daily_hhmm(raw: str) -> tuple[int, int]:
    text = (raw or "").strip()
    parts = text.split(":", 1)
    if len(parts) == 2:
        try:
            hour = max(0, min(23, int(parts[0])))
            minute = max(0, min(59, int(parts[1])))
            return hour, minute
        except ValueError:
            pass
    return 2, 0


def compute_next_run(job: AutomationJob, now_utc: datetime | None = None) -> str:
    """Compute the next scheduled UTC run timestamp as an ISO 8601 string."""
    if now_utc is None:
        now = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now = now_utc.replace(tzinfo=timezone.utc)
    else:
        now = now_utc.astimezone(timezone.utc)

    if job.schedule_type == "interval":
        minutes = max(1, int(job.interval_minutes or 60))
        target = now + timedelta(minutes=minutes)
        return target.isoformat()

    hour, minute = _parse_daily_hhmm(job.daily_time)
    now_local = datetime.now().astimezone() if now_utc is None else now.astimezone()
    candidate_local = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate_local <= now_local:
        candidate_local = candidate_local + timedelta(days=1)
    return candidate_local.astimezone(timezone.utc).isoformat()


def _make_summary(text: str, max_len: int = 120) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "Completed with empty response."
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


class AutomationRunner:
    """Manages persistent automation jobs, background scheduling, and tool-enabled execution."""

    def __init__(
        self,
        client_getter: Callable[[], Any],
        app: Any = None,
        store_path: Path | None = None,
    ) -> None:
        self._client_getter = client_getter
        self._app = app
        self.store_path: Path = (
            Path(store_path)
            if store_path is not None
            else Path.home() / ".ollama_gui" / "automations.json"
        )
        self._lock = threading.RLock()
        self._jobs: dict[str, AutomationJob] = {}
        self._history: list[AutomationRunRecord] = []
        self._running_jobs: set[str] = set()
        self._listeners: list[Callable[[AutomationRunRecord], None]] = []
        self._stop_event = threading.Event()
        self._scheduler_thread: threading.Thread | None = None
        self._load()

    def add_listener(self, cb: Callable[[AutomationRunRecord], None]) -> None:
        """Register a listener invoked whenever an automation job completes."""
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def remove_listener(self, cb: Callable[[AutomationRunRecord], None]) -> None:
        """Unregister a previously registered job completion listener."""
        with self._lock:
            if cb in self._listeners:
                self._listeners.remove(cb)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        with self._lock:
            self._jobs.clear()
            self._history.clear()
            if not self.store_path.exists():
                return
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            if not isinstance(raw, dict):
                return
            for item in raw.get("jobs") or []:
                if isinstance(item, dict):
                    job = AutomationJob.from_dict(item)
                    if job.enabled and not job.next_run_at:
                        job.next_run_at = compute_next_run(job)
                    self._jobs[job.id] = job
            for rec in raw.get("history") or []:
                if isinstance(rec, dict):
                    self._history.append(AutomationRunRecord.from_dict(rec))
            self._history = self._history[:_MAX_HISTORY]

    def _save(self) -> None:
        with self._lock:
            payload = {
                "jobs": [job.to_dict() for job in self._jobs.values()],
                "history": [rec.to_dict() for rec in self._history[:_MAX_HISTORY]],
            }
            try:
                self.store_path.parent.mkdir(parents=True, exist_ok=True)
                self.store_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except OSError:
                pass

    # ------------------------------------------------------------------
    # CRUD & History
    # ------------------------------------------------------------------

    def list_jobs(self) -> list[AutomationJob]:
        with self._lock:
            return [AutomationJob.from_dict(j.to_dict()) for j in self._jobs.values()]

    def get_job(self, job_id: str) -> AutomationJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return AutomationJob.from_dict(job.to_dict()) if job is not None else None

    def add_job(
        self,
        name: str,
        prompt: str,
        model: str,
        project_path: str = "",
        schedule_type: str = "daily",
        interval_minutes: int = 60,
        daily_time: str = "02:00",
        enabled: bool = True,
        use_tools: bool = True,
    ) -> AutomationJob:
        sched = (schedule_type or "daily").strip().lower()
        if sched not in ("daily", "interval"):
            sched = "daily"
        job = AutomationJob(
            id=uuid.uuid4().hex[:10],
            name=(name or "Untitled Automation").strip(),
            prompt=(prompt or "").strip(),
            model=(model or "").strip(),
            project_path=(project_path or "").strip(),
            schedule_type=sched,
            interval_minutes=max(1, int(interval_minutes or 60)),
            daily_time=(daily_time or "02:00").strip(),
            enabled=bool(enabled),
            use_tools=bool(use_tools),
        )
        job.next_run_at = compute_next_run(job) if job.enabled else ""
        with self._lock:
            self._jobs[job.id] = job
            self._save()
            return AutomationJob.from_dict(job.to_dict())

    def update_job(self, job_id: str, **kwargs: Any) -> AutomationJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None

            recompute_next = False
            allowed = {
                "name",
                "prompt",
                "model",
                "project_path",
                "schedule_type",
                "interval_minutes",
                "daily_time",
                "enabled",
                "use_tools",
            }
            for key, val in kwargs.items():
                if key not in allowed:
                    continue
                if key == "schedule_type":
                    sched = str(val or "daily").strip().lower()
                    val = sched if sched in ("daily", "interval") else "daily"
                    recompute_next = True
                elif key == "interval_minutes":
                    val = max(1, int(val or 60))
                    recompute_next = True
                elif key in ("daily_time", "enabled"):
                    if key == "enabled":
                        val = bool(val)
                    else:
                        val = str(val or "02:00").strip()
                    recompute_next = True
                elif key == "use_tools":
                    val = bool(val)
                else:
                    val = str(val or "").strip()
                setattr(job, key, val)

            if recompute_next:
                job.next_run_at = compute_next_run(job) if job.enabled else ""

            self._save()
            return AutomationJob.from_dict(job.to_dict())

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            removed = self._jobs.pop(job_id, None)
            if removed is None:
                return False
            self._save()
            return True

    def list_history(
        self, job_id: str | None = None, limit: int = 30
    ) -> list[AutomationRunRecord]:
        with self._lock:
            records = self._history
            if job_id is not None:
                records = [r for r in records if r.job_id == job_id]
            return [
                AutomationRunRecord.from_dict(r.to_dict())
                for r in records[: max(0, limit)]
            ]

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._running_jobs

    # ------------------------------------------------------------------
    # Background Scheduler
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background scheduler polling thread if not already running."""
        with self._lock:
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                return
            self._stop_event.clear()
            self._scheduler_thread = threading.Thread(
                target=self._scheduler_loop,
                name="AutomationScheduler",
                daemon=True,
            )
            self._scheduler_thread.start()

    def stop(self) -> None:
        """Signal the background scheduler thread to stop."""
        self._stop_event.set()
        with self._lock:
            thread = self._scheduler_thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        with self._lock:
            if self._scheduler_thread is thread and (thread is None or not thread.is_alive()):
                self._scheduler_thread = None

    def _scheduler_loop(self) -> None:
        while not self._stop_event.is_set():
            now = datetime.now(timezone.utc)
            due_ids: list[str] = []
            repaired = False
            with self._lock:
                for job in self._jobs.values():
                    if not job.enabled or job.id in self._running_jobs:
                        continue
                    next_dt = _parse_iso_utc(job.next_run_at)
                    if next_dt is None:
                        job.next_run_at = compute_next_run(job, now_utc=now)
                        repaired = True
                        continue
                    if next_dt <= now:
                        due_ids.append(job.id)
                if repaired:
                    self._save()
            for job_id in due_ids:
                self.run_job_now(job_id)
            if self._stop_event.wait(_POLL_INTERVAL_SEC):
                break

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_job_now(
        self,
        job_id: str,
        on_complete: Callable[[AutomationRunRecord], None] | None = None,
    ) -> threading.Thread | None:
        """Execute *job_id* asynchronously on a daemon thread."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job_id in self._running_jobs:
                return None
            job_snapshot = AutomationJob.from_dict(job.to_dict())
            self._running_jobs.add(job_id)

        thread = threading.Thread(
            target=self._execute_job_worker,
            args=(job_snapshot, on_complete),
            name=f"AutomationJob-{job_id}",
            daemon=True,
        )
        thread.start()
        return thread

    def _execute_job_worker(
        self,
        job: AutomationJob,
        on_complete: Callable[[AutomationRunRecord], None] | None,
    ) -> None:
        started_at = datetime.now(timezone.utc).isoformat()
        status = "error"
        summary = ""
        output = ""

        try:
            client = self._client_getter()
            if client is None or not client.check_health():
                status = "skipped"
                summary = "Skipped: Ollama server is offline."
                output = summary
            else:
                model = (job.model or "").strip()
                if not model:
                    raise ValueError("No model configured for this automation job.")

                output = self._run_chat_loop(client, job, model)
                status = "ok"
                summary = _make_summary(output)
        except Exception as exc:
            status = "error"
            summary = f"{type(exc).__name__}: {exc}"
            output = summary
        finally:
            finished_at = datetime.now(timezone.utc).isoformat()
            record = AutomationRunRecord(
                job_id=job.id,
                job_name=job.name,
                started_at=started_at,
                finished_at=finished_at,
                status=status,
                summary=summary,
                output=output,
            )
            with self._lock:
                self._running_jobs.discard(job.id)
                live_job = self._jobs.get(job.id)
                if live_job is not None:
                    live_job.last_run_at = finished_at
                    live_job.last_status = status
                    live_job.last_output = output
                    if live_job.enabled:
                        live_job.next_run_at = compute_next_run(live_job)
                self._history.insert(0, record)
                self._history = self._history[:_MAX_HISTORY]
                self._save()
                listeners = list(self._listeners)

            if on_complete is not None:
                try:
                    on_complete(record)
                except Exception:
                    pass
            for listener in listeners:
                try:
                    listener(record)
                except Exception:
                    pass

    def _run_chat_loop(self, client: Any, job: AutomationJob, model: str) -> str:
        system_parts = [
            "You are an automated local assistant executing a scheduled task.",
            "Be concise, accurate, and actionable in your final report.",
        ]
        if job.project_path:
            system_parts.append(f"Active project directory: {job.project_path}")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "\n".join(system_parts)},
            {"role": "user", "content": job.prompt},
        ]

        if not job.use_tools:
            resp = client.chat(model=model, messages=messages, stop_event=self._stop_event)
            return str((resp or {}).get("content") or "").strip()

        registry = BrainstormToolRegistry(
            lambda p=job.project_path: p,
            app=self._app,
            mcp_manager=getattr(self._app, "mcp_manager", None),
            terminal_runner=TerminalRunner(policy="auto_readonly"),
            stop_event_getter=lambda: self._stop_event,
            permission_mode_getter=lambda: "request_review",
            tool_approval_cb=lambda *_args: False,
        )
        has_project = bool((job.project_path or "").strip())
        tools = registry.get_ollama_tools(
            include_files=has_project,
            include_web=True,
            include_self=True,
            include_mcp=False,
            plan_mode=True,
        )

        last_content = ""
        for _step in range(_MAX_TOOL_STEPS):
            if self._stop_event.is_set():
                break
            resp = client.chat(
                model=model,
                messages=messages,
                tools=tools if tools else None,
                stop_event=self._stop_event,
            )
            if (resp or {}).get("aborted"):
                break
            content = str((resp or {}).get("content") or "").strip()
            if content:
                last_content = content
            tool_calls = (resp or {}).get("tool_calls") or []
            if not tool_calls:
                return content

            messages.append(
                {
                    "role": "assistant",
                    "content": str((resp or {}).get("content") or ""),
                    "tool_calls": tool_calls,
                }
            )
            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        targs = json.loads(raw_args)
                    except json.JSONDecodeError:
                        targs = {}
                elif isinstance(raw_args, dict):
                    targs = raw_args
                else:
                    targs = {}
                result = registry.execute(tname, targs)
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tname,
                        "content": result.output or result.summary,
                    }
                )

        return last_content or "(Automation reached the 6-step tool limit.)"
