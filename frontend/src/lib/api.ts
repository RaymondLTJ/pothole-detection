import type {
  HealthResponse,
  ImageInferenceResponse,
  ModelStatusResponse,
  VideoJobCreateResponse,
  VideoJobResponse,
} from "../types/api";

const API_BASE = "/api/v1";

export class ApiRequestError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function formatValidationDetail(detail: unknown): string | null {
  if (!Array.isArray(detail)) {
    return null;
  }
  const messages = detail
    .map((item) => {
      if (!isRecord(item)) {
        return null;
      }
      const message = typeof item.msg === "string" ? item.msg : null;
      if (!message) {
        return null;
      }
      const location = Array.isArray(item.loc)
        ? item.loc.filter((part) => part !== "body").join(".")
        : "";
      return location ? `${location}: ${message}` : message;
    })
    .filter((value): value is string => Boolean(value));
  return messages.length > 0 ? messages.join("; ") : null;
}

async function extractErrorMessage(response: Response): Promise<string> {
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (isRecord(payload) && "detail" in payload) {
    const detail = payload.detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    const validation = formatValidationDetail(detail);
    if (validation) {
      return validation;
    }
  }

  return `Request failed with status ${response.status}${
    response.statusText ? ` (${response.statusText})` : ""
  }.`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiRequestError(
      "Could not reach the backend. Is the FastAPI server running on port 8000?",
      0,
    );
  }

  if (!response.ok) {
    throw new ApiRequestError(await extractErrorMessage(response), response.status);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function fetchModelStatus(): Promise<ModelStatusResponse> {
  return requestJson<ModelStatusResponse>("/model/status");
}

function buildInferenceForm(
  file: File,
  confidenceThreshold: number,
  imageSize: number,
): FormData {
  const form = new FormData();
  form.append("file", file);
  form.append("confidence_threshold", String(confidenceThreshold));
  form.append("image_size", String(imageSize));
  return form;
}

export function inferImage(
  file: File,
  confidenceThreshold: number,
  imageSize: number,
): Promise<ImageInferenceResponse> {
  return requestJson<ImageInferenceResponse>("/inference/image", {
    method: "POST",
    body: buildInferenceForm(file, confidenceThreshold, imageSize),
  });
}

export function createVideoJob(
  file: File,
  confidenceThreshold: number,
  imageSize: number,
): Promise<VideoJobCreateResponse> {
  return requestJson<VideoJobCreateResponse>("/inference/video", {
    method: "POST",
    body: buildInferenceForm(file, confidenceThreshold, imageSize),
  });
}

export function fetchVideoJob(jobId: string): Promise<VideoJobResponse> {
  return requestJson<VideoJobResponse>(`/jobs/${encodeURIComponent(jobId)}`);
}

export function outputDownloadUrl(outputUrl: string, download = true): string {
  const base = outputUrl.startsWith("/api/") ? outputUrl : `${API_BASE}${outputUrl}`;
  if (!download) {
    return base;
  }
  return `${base}${base.includes("?") ? "&" : "?"}download=true`;
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return "An unexpected error occurred.";
}
