"""Application-specific exceptions mapped to HTTP responses."""

from __future__ import annotations


class AppError(Exception):
    """Base class for errors that have a safe, user-facing message."""

    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ValidationError(AppError):
    status_code = 400


class UnsupportedMediaError(AppError):
    status_code = 415


class UploadTooLargeError(AppError):
    status_code = 413


class NotFoundError(AppError):
    status_code = 404


class ConflictError(AppError):
    status_code = 409


class ModelUnavailableError(AppError):
    status_code = 503


class InferenceError(AppError):
    status_code = 500
