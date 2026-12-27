"""FastAPI application for the fixed 50-feature IEEE-CIS synthetic fraud generator (V3).

Notes:
- No authentication is implemented; bind to 127.0.0.1 by default for local use.
- Fixed IEEE-CIS schema only (no arbitrary CSV uploads, no formal Differential Privacy).
- Zero ML logic lives here; all generation and reporting delegates to ``src/``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse

from api.schemas import (
    GenerateRequest,
    GenerateResponse,
    JobStatusEnum,
    JobStatusResponse,
)
from api.tasks import DEFAULT_JOBS_DIR, JobManager, validate_job_id
from src.config import MAX_FEATURES, SEEDS
from src.evaluation.privacy import (
    DCR_DISCLAIMER,
    MIA_INTERPRETATION_NOTE,
    MIA_THREAT_MODEL,
)
from src.evaluation.report_generator import (
    AUDIT_LIMITATIONS,
    FIGURES_DIR,
    KAGGLE_DATA_NOTICE,
    NO_COMPLIANCE_DISCLAIMER,
    SDV_LICENSE_NOTICE,
    load_benchmark_bundle,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def _df_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    return df.where(pd.notna(df), None).to_dict(orient="records")


def _allowed_figures(figures_dir: Path = FIGURES_DIR) -> list[str]:
    if not figures_dir.exists():
        return []
    return sorted(p.name for p in figures_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")


def create_app(
    *,
    jobs_dir: Path | None = None,
    job_manager: JobManager | None = None,
    figures_dir: Path = FIGURES_DIR,
) -> FastAPI:
    """App factory enabling isolated JobManager injection for tests."""
    app = FastAPI(
        title="Synfra — Synthetic Fraud Data Generator API",
        version="3.0.0",
        description=(
            "Fixed 50-feature IEEE-CIS synthetic fraud generation and audit API. "
            "No authentication (bind to localhost). No formal Differential Privacy; "
            "do not claim regulatory compliance."
        ),
    )

    resolved_jobs_dir = jobs_dir or Path(os.environ.get("SYNFRA_JOBS_DIR", str(DEFAULT_JOBS_DIR)))
    manager = job_manager or JobManager(jobs_dir=resolved_jobs_dir)
    app.state.job_manager = manager
    app.state.figures_dir = Path(figures_dir)

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "3.0.0",
            "schema_mode": f"fixed_ieee_cis_{MAX_FEATURES}_features",
            "seeds": list(SEEDS),
            "auth_enabled": False,
        }

    @app.post(
        "/api/v1/generate",
        response_model=GenerateResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def generate(req: GenerateRequest) -> GenerateResponse:
        state = app.state.job_manager.submit_job(
            generator=req.generator.value,
            ratio=float(req.ratio.value),
            seed=req.seed,
            force_retrain=req.force_retrain,
        )
        return GenerateResponse(
            job_id=state["job_id"],
            status=JobStatusEnum(state["status"]),
            generator=req.generator,
            ratio=float(req.ratio.value),
            seed=req.seed,
        )

    @app.get("/api/v1/jobs", response_model=list[JobStatusResponse])
    def list_jobs(limit: int = Query(25, ge=1, le=100)) -> list[JobStatusResponse]:
        items = app.state.job_manager.list_jobs(limit=limit)
        return [JobStatusResponse(**item) for item in items]

    @app.get("/api/v1/status/{job_id}", response_model=JobStatusResponse)
    def job_status(job_id: str) -> JobStatusResponse:
        try:
            safe_id = validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown job_id.") from exc

        state = app.state.job_manager.get_job(safe_id)
        if state is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown job_id.")
        return JobStatusResponse(**state)

    @app.get("/api/v1/download/{job_id}/csv")
    def download_csv(job_id: str) -> FileResponse:
        try:
            safe_id = validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown job_id.") from exc

        state = app.state.job_manager.get_job(safe_id)
        if state is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown job_id.")
        if state["status"] != JobStatusEnum.DONE.value:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Job is not ready (status={state['status']}).",
            )

        csv_path = app.state.job_manager.resolve_artifact_path(safe_id, "csv")
        if csv_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CSV artifact not found.")

        filename = f"synfra_{state['generator'].lower()}_{state['ratio']}x_seed{state['seed']}.csv"
        return FileResponse(path=csv_path, media_type="text/csv", filename=filename)

    @app.get("/api/v1/download/{job_id}/report")
    def download_report(
        job_id: str,
        report_format: str = Query("auto", alias="format", pattern="^(auto|html|pdf)$"),
    ) -> FileResponse:
        try:
            safe_id = validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown job_id.") from exc

        state = app.state.job_manager.get_job(safe_id)
        if state is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown job_id.")
        if state["status"] != JobStatusEnum.DONE.value:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Job is not ready (status={state['status']}).",
            )

        if report_format in {"auto", "pdf"}:
            pdf_path = app.state.job_manager.resolve_artifact_path(safe_id, "pdf")
            if pdf_path is not None:
                return FileResponse(
                    path=pdf_path,
                    media_type="application/pdf",
                    filename=f"synfra_audit_{safe_id[:8]}.pdf",
                )
            if report_format == "pdf":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=state.get("pdf_note") or "PDF export is unavailable; request format=html.",
                )

        html_path = app.state.job_manager.resolve_artifact_path(safe_id, "html")
        if html_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audit report not found.")

        headers = {
            "X-PDF-Available": "false",
            "X-PDF-Note": str(state.get("pdf_note") or "PDF unavailable; delivered HTML."),
        }
        return FileResponse(
            path=html_path,
            media_type="text/html; charset=utf-8",
            filename=f"synfra_audit_{safe_id[:8]}.html",
            headers=headers,
        )

    @app.get("/api/v1/benchmark/summary")
    def benchmark_summary() -> dict[str, Any]:
        bundle = load_benchmark_bundle()
        return {
            "disclaimers": {
                "compliance": NO_COMPLIANCE_DISCLAIMER,
                "dcr": DCR_DISCLAIMER,
                "mia_threat_model": MIA_THREAT_MODEL,
                "mia_interpretation": MIA_INTERPRETATION_NOTE,
                "kaggle_data_notice": KAGGLE_DATA_NOTICE,
                "sdv_license_notice": SDV_LICENSE_NOTICE,
            },
            "limitations": list(AUDIT_LIMITATIONS),
            "leaderboard": _df_records(bundle.get("leaderboard")),
            "win_loss": _df_records(bundle.get("win_loss")),
            "v1_summary": _df_records(bundle.get("v1_summary")),
            "v2_augmentation": _df_records(bundle.get("v2_augmentation")),
            "v2_fidelity": _df_records(bundle.get("v2_fidelity")),
            "v2_tstr": _df_records(bundle.get("v2_tstr")),
            "v2_privacy": _df_records(bundle.get("v2_privacy")),
            "model_card": _df_records(bundle.get("model_card")),
            "figures": _allowed_figures(app.state.figures_dir),
        }

    @app.get("/api/v1/benchmark/figures/{filename}")
    def benchmark_figure(filename: str) -> FileResponse:
        allowed = set(_allowed_figures(app.state.figures_dir))
        if filename not in allowed:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Figure not found.")
        return FileResponse(path=app.state.figures_dir / filename, media_type="image/png")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("API_HOST", "127.0.0.1")
    port = int(os.environ.get("API_PORT", "8000"))
    logger.info("Starting Synfra API on %s:%d (no auth — localhost default)", host, port)
    uvicorn.run("api.main:app", host=host, port=port, reload=False)
