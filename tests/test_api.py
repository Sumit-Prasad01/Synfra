"""FastAPI integration tests using TestClient (httpx) with mocked generation runner."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

from api.main import create_app
from api.tasks import JobManager


def _wait_for_terminal(client: TestClient, job_id: str, timeout_sec: float = 5.0) -> dict[str, Any]:
    deadline = time.time() + timeout_sec
    last: dict[str, Any] = {}
    while time.time() < deadline:
        resp = client.get(f"/api/v1/status/{job_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last["status"] in {"done", "failed"}:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish in {timeout_sec}s; last={last}")


def _make_mock_runner(delay_sec: float = 0.0, should_fail: bool = False):
    active_lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def _runner(
        *,
        job_id: str,
        generator: str,
        ratio: float,
        seed: int,
        output_dir: Path,
        force_retrain: bool = False,
    ) -> dict[str, Any]:
        with active_lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            if delay_sec > 0:
                time.sleep(delay_sec)
            if should_fail:
                raise RuntimeError("Simulated generator failure")

            output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = output_dir / "synthetic_fraud.csv"
            html_path = output_dir / "audit_report.html"
            pd.DataFrame({"TransactionAmt": [10.0, 25.5], "ProductCD": ["W", "C"], "isFraud": [1, 1]}).to_csv(
                csv_path, index=False
            )
            html_path.write_text("<html><body><h1>Mock Audit Report</h1></body></html>", encoding="utf-8")
            return {
                "job_id": job_id,
                "generator": generator,
                "ratio": ratio,
                "seed": seed,
                "source_mode": "mock",
                "n_rows": 2,
                "csv_path": str(csv_path),
                "html_report_path": str(html_path),
                "pdf_report_path": None,
                "pdf_available": False,
                "pdf_note": "PDF unavailable in mock test.",
                "metrics": {"pre_filter_sanity_pass_rate": 1.0, "n_rows": 2},
            }
        finally:
            with active_lock:
                state["active"] -= 1

    return _runner, state


def test_health_and_validation_errors(tmp_path: Path) -> None:
    runner, _ = _make_mock_runner()
    manager = JobManager(jobs_dir=tmp_path / "jobs", runner=runner)
    client = TestClient(create_app(job_manager=manager))

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["auth_enabled"] is False

    # Invalid generator rejected by Pydantic enum
    bad_gen = client.post("/api/v1/generate", json={"generator": "GPT", "ratio": 0.5, "seed": 42})
    assert bad_gen.status_code == 422

    # Invalid ratio rejected by Pydantic enum
    bad_ratio = client.post("/api/v1/generate", json={"generator": "CTGAN", "ratio": 3.0, "seed": 42})
    assert bad_ratio.status_code == 422


def test_generate_poll_download_and_unknown_job(tmp_path: Path) -> None:
    runner, _ = _make_mock_runner(delay_sec=0.05)
    manager = JobManager(jobs_dir=tmp_path / "jobs", runner=runner)
    client = TestClient(create_app(job_manager=manager))

    # Unknown & malformed job IDs return 404 (no path traversal)
    fake_id = str(uuid.uuid4())
    assert client.get(f"/api/v1/status/{fake_id}").status_code == 404
    assert client.get("/api/v1/status/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert client.get(f"/api/v1/download/{fake_id}/csv").status_code == 404
    assert client.get(f"/api/v1/download/{fake_id}/report").status_code == 404

    resp = client.post("/api/v1/generate", json={"generator": "TabDDPM", "ratio": 1, "seed": 42})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    uuid.UUID(job_id)  # valid server-generated UUID

    final = _wait_for_terminal(client, job_id)
    assert final["status"] == "done"
    assert final["n_rows"] == 2
    assert final["metrics"]["pre_filter_sanity_pass_rate"] == 1.0
    assert final["pdf_available"] is False

    # Download CSV
    csv_resp = client.get(f"/api/v1/download/{job_id}/csv")
    assert csv_resp.status_code == 200
    assert "TransactionAmt,ProductCD,isFraud" in csv_resp.text

    # Download report auto-falls back to HTML and explains PDF is unavailable
    rep_resp = client.get(f"/api/v1/download/{job_id}/report")
    assert rep_resp.status_code == 200
    assert "text/html" in rep_resp.headers["content-type"]
    assert rep_resp.headers["x-pdf-available"] == "false"
    assert "Mock Audit Report" in rep_resp.text

    # Explicit PDF request when unavailable returns 409
    pdf_resp = client.get(f"/api/v1/download/{job_id}/report?format=pdf")
    assert pdf_resp.status_code == 409

    # Persisted job state survives a new JobManager pointing at the same jobs_dir
    reloaded = JobManager(jobs_dir=tmp_path / "jobs", runner=runner)
    assert reloaded.get_job(job_id)["status"] == "done"


def test_download_returns_409_while_not_ready_and_single_worker_serializes(tmp_path: Path) -> None:
    gate = threading.Event()
    active_lock = threading.Lock()
    stats = {"active": 0, "max_active": 0}

    def _gated_runner(**kwargs) -> dict[str, Any]:
        with active_lock:
            stats["active"] += 1
            stats["max_active"] = max(stats["max_active"], stats["active"])
        try:
            gate.wait(timeout=3.0)
            out = Path(kwargs["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            csv_path = out / "synthetic_fraud.csv"
            html_path = out / "audit_report.html"
            csv_path.write_text("a\n1\n", encoding="utf-8")
            html_path.write_text("<html>ok</html>", encoding="utf-8")
            return {
                "job_id": kwargs["job_id"],
                "generator": kwargs["generator"],
                "ratio": kwargs["ratio"],
                "seed": kwargs["seed"],
                "source_mode": "mock",
                "n_rows": 1,
                "csv_path": str(csv_path),
                "html_report_path": str(html_path),
                "pdf_report_path": None,
                "pdf_available": False,
                "pdf_note": "unavailable",
                "metrics": {},
            }
        finally:
            with active_lock:
                stats["active"] -= 1

    manager = JobManager(jobs_dir=tmp_path / "jobs", runner=_gated_runner)
    client = TestClient(create_app(job_manager=manager))

    r1 = client.post("/api/v1/generate", json={"generator": "CTGAN", "ratio": 0.5, "seed": 42})
    r2 = client.post("/api/v1/generate", json={"generator": "TVAE", "ratio": 2.0, "seed": 100})
    assert r1.status_code == 202 and r2.status_code == 202
    j1, j2 = r1.json()["job_id"], r2.json()["job_id"]

    # While blocked, downloads must return 409 Conflict
    assert client.get(f"/api/v1/download/{j1}/csv").status_code == 409
    assert client.get(f"/api/v1/download/{j2}/report").status_code == 409

    gate.set()
    assert _wait_for_terminal(client, j1)["status"] == "done"
    assert _wait_for_terminal(client, j2)["status"] == "done"
    assert stats["max_active"] == 1


def test_failed_job_and_benchmark_endpoints(tmp_path: Path) -> None:
    runner, _ = _make_mock_runner(should_fail=True)
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    (fig_dir / "sample.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    manager = JobManager(jobs_dir=tmp_path / "jobs", runner=runner)
    client = TestClient(create_app(job_manager=manager, figures_dir=fig_dir))

    r = client.post("/api/v1/generate", json={"generator": "TVAE", "ratio": 0.5, "seed": 7})
    job_id = r.json()["job_id"]
    final = _wait_for_terminal(client, job_id)
    assert final["status"] == "failed"
    assert "Simulated generator failure" in (final["error"] or "")
    assert client.get(f"/api/v1/download/{job_id}/csv").status_code == 409

    summary = client.get("/api/v1/benchmark/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert "mia_threat_model" in body["disclaimers"]
    assert "sample.png" in body["figures"]

    assert client.get("/api/v1/benchmark/figures/sample.png").status_code == 200
    assert client.get("/api/v1/benchmark/figures/nonexistent.png").status_code == 404
    assert client.get("/api/v1/benchmark/figures/..%2Fsecret.png").status_code == 404
