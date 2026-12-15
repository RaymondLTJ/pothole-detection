"""FastAPI application entry point."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import files, health, image_inference, jobs, model, video_inference
from app.config import Settings, get_settings
from app.errors import AppError
from app.services.image_service import ImageService
from app.services.job_service import JobService
from app.services.model_service import ModelService
from app.services.storage_service import StorageService
from app.services.video_service import VideoService

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        storage = StorageService(resolved)
        model_service = ModelService(resolved)
        model_service.load()
        job_service = JobService(resolved)

        app.state.settings = resolved
        app.state.storage_service = storage
        app.state.model_service = model_service
        app.state.job_service = job_service
        app.state.image_service = ImageService(model_service, storage, resolved)
        app.state.video_service = VideoService(
            model_service, storage, resolved, job_service
        )
        try:
            yield
        finally:
            job_service.shutdown()

    app = FastAPI(
        title=resolved.app_name,
        version=resolved.version,
        description=(
            "Local pothole detection with a custom YOLO26 model. "
            "No cloud inference. The model must be supplied manually at models/best.pt."
        ),
        lifespan=lifespan,
    )
    app.state.started_at = time.time()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    prefix = resolved.api_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(model.router, prefix=prefix)
    app.include_router(image_inference.router, prefix=prefix)
    app.include_router(video_inference.router, prefix=prefix)
    app.include_router(jobs.router, prefix=prefix)
    app.include_router(files.router, prefix=prefix)

    dist: Path = resolved.frontend_dist
    dist_index = dist / "index.html"
    if dist_index.is_file():
        assets = dist / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_frontend(full_path: str):
            if full_path == "api" or full_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            if full_path:
                candidate = (dist / full_path).resolve()
                if candidate.is_file() and candidate.is_relative_to(dist.resolve()):
                    return FileResponse(candidate)
            return FileResponse(dist_index)
    else:

        @app.get("/", include_in_schema=False)
        def root() -> dict[str, str]:
            return {
                "name": resolved.app_name,
                "version": resolved.version,
                "docs": "/docs",
                "note": "Frontend build not found. Run the Vite dev server or npm run build.",
            }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=os.environ.get("APP_HOST", "127.0.0.1"),
        port=int(os.environ.get("APP_PORT", "8000")),
        reload=False,
    )
