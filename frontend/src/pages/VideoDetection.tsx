import { useEffect, useState } from "react";
import type { FormEvent } from "react";

import { ErrorAlert } from "../components/ErrorAlert";
import { FileDropField } from "../components/FileDropField";
import { ModelStatusBanner } from "../components/ModelStatusBanner";
import { useModelStatus } from "../hooks/useModelStatus";
import { createVideoJob, errorMessage, fetchVideoJob, outputDownloadUrl } from "../lib/api";
import { formatBytes, formatDateTime, formatNumber, formatSeconds } from "../lib/format";
import type { VideoJobCreateResponse, VideoJobResponse } from "../types/api";

const IMAGE_SIZES = [320, 416, 512, 640, 736, 832, 960, 1088, 1280, 1408, 1536];
const POLL_INTERVAL_MS = 1500;

function JobStatusPill({ status }: { status: VideoJobResponse["status"] }) {
  const className =
    status === "completed"
      ? "status-pill status-ok"
      : status === "failed"
        ? "status-pill status-error"
        : "status-pill status-busy";
  return (
    <span className={className}>
      <span className="status-dot" aria-hidden="true" />
      {status}
    </span>
  );
}

export function VideoDetectionPage() {
  const { status, loading: modelLoading, error: modelError } = useModelStatus();
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  // Start from the threshold the model was frozen at (/model/status); the slider can override it.
  // 0.29 is only the pre-fetch fallback; the server value wins as soon as status arrives.
  const [confidenceOverride, setConfidenceOverride] = useState<number | null>(null);
  const confidence = confidenceOverride ?? status?.confidence_threshold ?? 0.29;
  const [imageSize, setImageSize] = useState(640);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<VideoJobResponse | null>(null);
  const [queued, setQueued] = useState<VideoJobCreateResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [requestError, setRequestError] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file]);

  useEffect(() => {
    if (!jobId) {
      return;
    }

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function poll() {
      try {
        const response = await fetchVideoJob(jobId as string);
        if (cancelled) {
          return;
        }
        setJob(response);
        setRequestError(null);
        if (response.status === "queued" || response.status === "processing") {
          timer = setTimeout(poll, POLL_INTERVAL_MS);
        }
      } catch (error: unknown) {
        if (!cancelled) {
          setRequestError(errorMessage(error));
        }
      }
    }

    void poll();

    return () => {
      cancelled = true;
      if (timer !== undefined) {
        clearTimeout(timer);
      }
    };
  }, [jobId]);

  const modelReady = Boolean(status?.available);
  const jobActive = job?.status === "queued" || job?.status === "processing";
  const canSubmit = Boolean(file) && modelReady && !submitting && !jobActive;

  function selectFile(selected: File) {
    setFile(selected);
    setJobId(null);
    setJob(null);
    setQueued(null);
    setRequestError(null);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !modelReady || submitting || jobActive) {
      return;
    }

    setSubmitting(true);
    setRequestError(null);
    setJob(null);
    setQueued(null);
    setJobId(null);

    try {
      const response = await createVideoJob(file, confidence, imageSize);
      setQueued(response);
      setJobId(response.job_id);
    } catch (error: unknown) {
      setRequestError(errorMessage(error));
    } finally {
      setSubmitting(false);
    }
  }

  const progress = Math.min(100, Math.max(0, job?.progress ?? 0));
  const completedOutputUrl =
    job?.status === "completed" && job.output_url
      ? outputDownloadUrl(job.output_url, false)
      : null;
  const completedDownloadUrl =
    job?.status === "completed" && job.output_url
      ? outputDownloadUrl(job.output_url, true)
      : null;

  return (
    <div className="page">
      <section className="page-heading">
        <div>
          <p className="eyebrow">Video inference</p>
          <h1>Detect potholes in a video</h1>
          <p className="lede">
            Videos are processed frame by frame by a single background worker. Jobs live in
            memory, so restarting the backend clears them and deletes unfinished results.
          </p>
        </div>
      </section>

      <ModelStatusBanner status={status} loading={modelLoading} error={modelError} />

      <div className="grid grid-2 inference-layout">
        <form className="card" onSubmit={handleSubmit}>
          <div className="card-heading">
            <h2>Input</h2>
          </div>

          <FileDropField
            label="Video file"
            accept=".mp4,.m4v,.mov,.avi,.mkv,.webm,.wmv,.flv,.mpg,.mpeg,.ts,video/mp4,video/x-m4v,video/quicktime,video/x-msvideo,video/x-matroska,video/webm,video/x-ms-wmv,video/x-flv,video/mpeg,video/mp2t"
            hint="MP4, M4V, MOV, AVI, MKV, WebM, WMV, FLV, MPEG, or TS. Maximum size is set by the backend. Long videos take time."
            disabled={submitting || jobActive}
            onFile={selectFile}
          />

          {file ? (
            <p className="file-summary">
              <strong>{file.name}</strong> · {formatBytes(file.size)}
            </p>
          ) : null}

          <label className="field">
            <span>
              Confidence threshold <strong>{confidence.toFixed(2)}</strong>
            </span>
            <input
              type="range"
              min={0.01}
              max={0.99}
              step={0.01}
              value={confidence}
              onChange={(event) => setConfidenceOverride(Number(event.target.value))}
              disabled={submitting || jobActive}
            />
            <span className="field-hint">
              Applied identically to every frame. This is an application setting, not a model
              metric.
            </span>
          </label>

          <label className="field">
            <span>Inference image size</span>
            <select
              value={imageSize}
              onChange={(event) => setImageSize(Number(event.target.value))}
              disabled={submitting || jobActive}
            >
              {IMAGE_SIZES.map((size) => (
                <option key={size} value={size}>
                  {size} px
                </option>
              ))}
            </select>
            <span className="field-hint">Must be a multiple of 32. Larger sizes are slower.</span>
          </label>

          {requestError ? (
            <ErrorAlert title="Video request failed" message={requestError} />
          ) : null}

          <button type="submit" className="button button-primary" disabled={!canSubmit}>
            {submitting ? "Uploading…" : jobActive ? "Job in progress…" : "Start video job"}
          </button>
          {!modelReady && !modelLoading ? (
            <p className="muted small">
              Video processing is disabled until a model is available. See the dashboard for
              setup.
            </p>
          ) : null}
        </form>

        <section className="card">
          <div className="card-heading">
            <h2>{job ? "Job status" : "Preview"}</h2>
            {job ? <JobStatusPill status={job.status} /> : null}
          </div>

          {job ? (
            <>
              <div
                className="progress"
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(progress)}
              >
                <div className="progress-fill" style={{ width: `${progress}%` }} />
              </div>
              <p className="progress-label">
                {progress.toFixed(1)}% · {job.message}
              </p>

              <dl className="metric-list">
                <div className="metric-row">
                  <dt>File</dt>
                  <dd>{job.original_filename}</dd>
                </div>
                <div className="metric-row">
                  <dt>Resolution</dt>
                  <dd>
                    {formatNumber(job.video_width)} × {formatNumber(job.video_height)} px
                  </dd>
                </div>
                <div className="metric-row">
                  <dt>Frames</dt>
                  <dd>
                    {formatNumber(job.processed_frames)} /{" "}
                    {job.total_frames > 0 ? formatNumber(job.total_frames) : "unknown"}
                  </dd>
                </div>
                <div className="metric-row">
                  <dt>Frames with detections</dt>
                  <dd>{formatNumber(job.frames_with_detections)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Frame-level detections</dt>
                  <dd>{formatNumber(job.total_detections)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Original FPS</dt>
                  <dd>{job.original_fps > 0 ? job.original_fps.toFixed(2) : "unknown"}</dd>
                </div>
                <div className="metric-row">
                  <dt>Approx. inference FPS</dt>
                  <dd>{job.inference_fps > 0 ? job.inference_fps.toFixed(2) : "—"}</dd>
                </div>
                <div className="metric-row">
                  <dt>Processing time</dt>
                  <dd>{formatSeconds(job.processing_seconds)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Confidence used</dt>
                  <dd>{job.confidence_threshold.toFixed(2)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Inference size</dt>
                  <dd>{job.image_size} px</dd>
                </div>
                <div className="metric-row">
                  <dt>Created</dt>
                  <dd>{formatDateTime(job.created_at)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Completed</dt>
                  <dd>{formatDateTime(job.completed_at)}</dd>
                </div>
              </dl>

              {job.status === "failed" ? (
                <ErrorAlert
                  title="Video job failed"
                  message={job.error ?? "The backend did not provide an error message."}
                />
              ) : null}

              {completedOutputUrl && completedDownloadUrl ? (
                <>
                  <video
                    className="media-preview"
                    src={completedOutputUrl}
                    controls
                    playsInline
                    preload="metadata"
                  />
                  <a className="button button-secondary" href={completedDownloadUrl}>
                    Download processed video
                  </a>
                </>
              ) : null}

              <p className="muted small">
                Frame-level detections are not unique potholes. The same pothole can be detected
                in many consecutive frames.
              </p>
            </>
          ) : previewUrl ? (
            <video className="media-preview" src={previewUrl} controls />
          ) : (
            <div className="empty-preview">
              <span>No video selected</span>
              <p>
                {queued
                  ? queued.message
                  : "Choose a video to see a preview here."}
              </p>
            </div>
          )}
        </section>
      </div>

      {queued && !job ? (
        <section className="card">
          <h2>Job queued</h2>
          <p>{queued.message}</p>
          <p className="mono small">Job ID: {queued.job_id}</p>
        </section>
      ) : null}
    </div>
  );
}
