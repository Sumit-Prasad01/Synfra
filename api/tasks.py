"""Single-worker background job queue with disk-persisted state for V3 API.

Uses one worker thread reading from a FIFO Queue so only a single GPU generation job runs
at a time. All job state is persisted atomically as JSON under ``jobs_root/{job_id}/status.json``.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from api.schemas import JobStatusEnum
from src.config import SYNTHETIC_DIR
from src.generation_service import run_generation_job
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_JOBS_DIR: Path = SYNTHETIC_DIR / "api_jobs"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_job_id(job_id: str) -> str:
    """Validate that ``job_id`` is a canonical UUID string before constructing any path."""
    try:
        parsed = uuid.UUID(str(job_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid job_id format: {job_id!r}") from exc
    return str(parsed)


def _atomic_write_json(path: Path, payload: dict[str, Any], retries: int = 5) -> None:
    """Atomically write JSON with Windows-safe retry on transient sharing violations."""
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    content = json.dumps(payload, indent=2)
    tmp.write_text(content, encoding="utf-8")
    try:
        for attempt in range(retries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


JobRunner = Callable[..., dict[str, Any]]


class JobManager:
    """Disk-backed single-worker FIFO queue for synthetic generation jobs."""

    def __init__(
        self,
        jobs_dir: Path = DEFAULT_JOBS_DIR,
        runner: JobRunner = run_generation_job,
    ) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._runner = runner
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._io_lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._ensure_worker()

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._stop_event.clear()
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="synfra-job-worker",
                    daemon=True,
                )
                self._worker.start()

    def _job_dir(self, job_id: str) -> Path:
        safe_id = validate_job_id(job_id)
        resolved_root = self.jobs_dir.resolve()
        candidate = (resolved_root / safe_id).resolve()
        if resolved_root not in candidate.parents:
            raise ValueError("Resolved job path escaped jobs_dir.")
        return candidate

    def _status_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "status.json"

    def _save_state(self, state: dict[str, Any]) -> None:
        with self._io_lock:
            state["updated_at"] = _utc_now()
            _atomic_write_json(self._status_path(state["job_id"]), state)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        try:
            path = self._status_path(job_id)
        except ValueError:
            return None
        with self._io_lock:
            if not path.is_file():
                return None
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed reading job status %s: %s", path, exc)
                return None

    def list_jobs(self, limit: int = 25) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.jobs_dir.exists():
            return records
        for child in self.jobs_dir.iterdir():
            if not child.is_dir():
                continue
            status_file = child / "status.json"
            if not status_file.is_file():
                continue
            try:
                with self._io_lock:
                    records.append(json.loads(status_file.read_text(encoding="utf-8")))
            except Exception:
                continue
        records.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return records[:limit]

    def submit_job(
        self,
        *,
        generator: str,
        ratio: float,
        seed: int,
        force_retrain: bool = False,
    ) -> dict[str, Any]:
        """Persist a new queued job with a server-made UUID and enqueue it."""
        self._ensure_worker()
        job_id = str(uuid.uuid4())
        now = _utc_now()
        state: dict[str, Any] = {
            "job_id": job_id,
            "status": JobStatusEnum.QUEUED.value,
            "generator": generator,
            "ratio": float(ratio),
            "seed": int(seed),
            "force_retrain": bool(force_retrain),
            "source_mode": None,
            "n_rows": None,
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "finished_at": None,
            "pdf_available": None,
            "pdf_note": None,
            "csv_path": None,
            "html_report_path": None,
            "pdf_report_path": None,
            "metrics": {},
            "error": None,
        }
        self._save_state(state)
        self._queue.put(job_id)
        logger.info("Queued job %s (%s, ratio=%.1fx, seed=%d)", job_id, generator, ratio, seed)
        return state

    def resolve_artifact_path(self, job_id: str, kind: str) -> Path | None:
        """Resolve a verified artifact path inside the job directory."""
        state = self.get_job(job_id)
        if state is None:
            return None
        key_map = {
            "csv": "csv_path",
            "html": "html_report_path",
            "pdf": "pdf_report_path",
        }
        raw = state.get(key_map[kind])
        if not raw:
            return None
        job_dir = self._job_dir(job_id)
        candidate = Path(raw).resolve()
        if job_dir not in candidate.parents or not candidate.is_file():
            return None
        return candidate

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                state = self.get_job(job_id)
                if state is None:
                    continue
                state["status"] = JobStatusEnum.RUNNING.value
                state["started_at"] = _utc_now()
                self._save_state(state)
                logger.info("Running job %s", job_id)

                result = self._runner(
                    job_id=job_id,
                    generator=state["generator"],
                    ratio=state["ratio"],
                    seed=state["seed"],
                    output_dir=self._job_dir(job_id),
                    force_retrain=state.get("force_retrain", False),
                )
                state["status"] = JobStatusEnum.DONE.value
                state["finished_at"] = _utc_now()
                state["source_mode"] = result.get("source_mode")
                state["n_rows"] = result.get("n_rows")
                state["csv_path"] = result.get("csv_path")
                state["html_report_path"] = result.get("html_report_path")
                state["pdf_report_path"] = result.get("pdf_report_path")
                state["pdf_available"] = result.get("pdf_available")
                state["pdf_note"] = result.get("pdf_note")
                state["metrics"] = result.get("metrics", {})
                state["error"] = None
                self._save_state(state)
                logger.info("Completed job %s (rows=%s)", job_id, state["n_rows"])
            except Exception as exc:
                logger.exception("Job %s failed: %s", job_id, exc)
                failed_state = self.get_job(job_id) or {"job_id": job_id}
                failed_state["status"] = JobStatusEnum.FAILED.value
                failed_state["finished_at"] = _utc_now()
                failed_state["error"] = str(exc)
                self._save_state(failed_state)
            finally:
                self._queue.task_done()
