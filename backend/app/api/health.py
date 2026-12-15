"""Health endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.schemas.status import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = request.app.state
    return HealthResponse(
        status="ok",
        app_name=state.settings.app_name,
        version=state.settings.version,
        model_available=state.model_service.available,
        uptime_seconds=round(time.time() - state.started_at, 2),
    )
