"""Safe retrieval of generated output files."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

router = APIRouter(tags=["files"])

_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".mp4": "video/mp4",
}


@router.get("/files/outputs/{filename}")
def get_output_file(
    request: Request,
    filename: str,
    download: bool = Query(default=False),
) -> FileResponse:
    path = request.app.state.storage_service.resolve_output_file(filename)
    media_type = _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(
        path,
        media_type=media_type,
        filename=filename if download else None,
    )
