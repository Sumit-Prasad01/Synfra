"""Pydantic request/response schemas with strict enums for the V3 FastAPI backend."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class GeneratorEnum(str, Enum):
    CTGAN = "CTGAN"
    TVAE = "TVAE"
    TabDDPM = "TabDDPM"


class RatioEnum(float, Enum):
    HALF = 0.5
    ONE = 1.0
    TWO = 2.0


class JobStatusEnum(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class GenerateRequest(BaseModel):
    generator: GeneratorEnum = Field(..., description="Synthetic fraud generator to use.")
    ratio: RatioEnum = Field(..., description="Synthetic-to-real fraud augmentation ratio (0.5, 1, or 2).")
    seed: int = Field(42, ge=0, le=2**31 - 1, description="Random seed for reproducibility.")
    force_retrain: bool = Field(
        False,
        description="If false, reuses pre-computed V1/V2 cached pools when available.",
    )


class GenerateResponse(BaseModel):
    job_id: str
    status: JobStatusEnum
    generator: GeneratorEnum
    ratio: float
    seed: int


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatusEnum
    generator: str
    ratio: float
    seed: int
    force_retrain: bool = False
    source_mode: str | None = None
    n_rows: int | None = None
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    pdf_available: bool | None = None
    pdf_note: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
