import { useEffect, useState } from "react";
import type { FormEvent } from "react";

import { ErrorAlert } from "../components/ErrorAlert";
import { FileDropField } from "../components/FileDropField";
import { ModelStatusBanner } from "../components/ModelStatusBanner";
import { useModelStatus } from "../hooks/useModelStatus";
import { errorMessage, inferImage, outputDownloadUrl } from "../lib/api";
import { formatBytes, formatNumber, formatPercent, formatSeconds } from "../lib/format";
import type { Detection, ImageInferenceResponse } from "../types/api";

const IMAGE_SIZES = [320, 416, 512, 640, 736, 832, 960, 1088, 1280, 1408, 1536];

function formatBox(values: number[]): string {
  return values.map((value) => value.toFixed(1)).join(", ");
}

function DetectionTable({ detections }: { detections: Detection[] }) {
  if (detections.length === 0) {
    return <p className="muted">No detections to list.</p>;
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th scope="col">#</th>
            <th scope="col">Class</th>
            <th scope="col">Confidence</th>
            <th scope="col">Box (x1, y1, x2, y2) px</th>
            <th scope="col">Normalized center/size</th>
          </tr>
        </thead>
        <tbody>
          {detections.map((detection, index) => (
            <tr key={`${detection.class_id}-${index}-${detection.confidence}`}>
              <td>{index + 1}</td>
              <td>
                {detection.class_name} <span className="muted">({detection.class_id})</span>
              </td>
              <td>{formatPercent(detection.confidence, 1)}</td>
              <td className="mono">{formatBox(detection.bbox_xyxy)}</td>
              <td className="mono">{formatBox(detection.bbox_xywhn)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ImageDetectionPage() {
  const { status, loading: modelLoading, error: modelError } = useModelStatus();
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  // Start from the threshold the model was frozen at (/model/status); the slider can override it.
  // 0.29 is only the pre-fetch fallback; the server value wins as soon as status arrives.
  const [confidenceOverride, setConfidenceOverride] = useState<number | null>(null);
  const confidence = confidenceOverride ?? status?.confidence_threshold ?? 0.29;
  const [imageSize, setImageSize] = useState(640);
  const [result, setResult] = useState<ImageInferenceResponse | null>(null);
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

  const modelReady = Boolean(status?.available);

  function selectFile(selected: File) {
    setFile(selected);
    setResult(null);
    setRequestError(null);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !modelReady || submitting) {
      return;
    }

    setSubmitting(true);
    setRequestError(null);
    setResult(null);

    try {
      const response = await inferImage(file, confidence, imageSize);
      setResult(response);
    } catch (error: unknown) {
      setRequestError(errorMessage(error));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="page">
      <section className="page-heading">
        <div>
          <p className="eyebrow">Image inference</p>
          <h1>Detect potholes in an image</h1>
          <p className="lede">
            The backend saves the upload temporarily, runs the custom model once, removes the
            upload, and returns an annotated copy in the outputs directory.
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
            label="Image file"
            accept="image/jpeg,image/png,image/bmp,image/webp"
            hint="JPG, PNG, BMP, or WebP. Maximum size is set by the backend."
            disabled={submitting}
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
              disabled={submitting}
            />
            <span className="field-hint">
              Lower values find more candidates but increase false positives. This is an
              application setting, not a model metric.
            </span>
          </label>

          <label className="field">
            <span>Inference image size</span>
            <select
              value={imageSize}
              onChange={(event) => setImageSize(Number(event.target.value))}
              disabled={submitting}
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
            <ErrorAlert title="Detection failed" message={requestError} />
          ) : null}

          <button
            type="submit"
            className="button button-primary"
            disabled={!file || !modelReady || submitting}
          >
            {submitting ? "Running detection…" : "Detect potholes"}
          </button>
          {!modelReady && !modelLoading ? (
            <p className="muted small">
              Detection is disabled until a model is available. See the dashboard for setup.
            </p>
          ) : null}
        </form>

        <section className="card preview-card">
          <div className="card-heading">
            <h2>Preview</h2>
            {result ? (
              <a
                className="button button-secondary button-small"
                href={outputDownloadUrl(result.output_url)}
              >
                Download annotated image
              </a>
            ) : null}
          </div>

          {result ? (
            <>
              <img
                className="media-preview"
                src={result.output_url}
                alt={`Annotated result for ${result.original_filename}`}
              />
              <dl className="metric-list">
                <div className="metric-row">
                  <dt>Original file</dt>
                  <dd>{result.original_filename}</dd>
                </div>
                <div className="metric-row">
                  <dt>Dimensions</dt>
                  <dd>
                    {formatNumber(result.width)} × {formatNumber(result.height)} px
                  </dd>
                </div>
                <div className="metric-row">
                  <dt>Detections</dt>
                  <dd>{formatNumber(result.detection_count)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Confidence used</dt>
                  <dd>{result.confidence_threshold.toFixed(2)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Inference size</dt>
                  <dd>{result.image_size} px</dd>
                </div>
                <div className="metric-row">
                  <dt>Processing time</dt>
                  <dd>{formatSeconds(result.processing_time_ms / 1000)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Model</dt>
                  <dd>{result.model_name}</dd>
                </div>
              </dl>
            </>
          ) : previewUrl ? (
            <img className="media-preview" src={previewUrl} alt={`Selected input ${file?.name ?? ""}`} />
          ) : (
            <div className="empty-preview">
              <span>No image selected</span>
              <p>Choose a road image to see a preview here.</p>
            </div>
          )}
        </section>
      </div>

      {result ? (
        <section className="card">
          <div className="card-heading">
            <h2>Detections</h2>
            <span className="muted">{result.detection_count} detected at this threshold</span>
          </div>
          {result.detection_count === 0 ? (
            <p>
              No potholes passed the confidence threshold of {result.confidence_threshold.toFixed(2)}.
              This reflects the model output for this image; it is not proof that the road is
              damage-free.
            </p>
          ) : null}
          <DetectionTable detections={result.detections} />
        </section>
      ) : null}
    </div>
  );
}
