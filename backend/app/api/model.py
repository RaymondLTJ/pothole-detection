"""Model status endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.status import ModelStatusResponse

router = APIRouter(tags=["model"])


@router.get("/model/status", response_model=ModelStatusResponse)
def model_status(request: Request) -> ModelStatusResponse:
    return request.app.state.model_service.status()
