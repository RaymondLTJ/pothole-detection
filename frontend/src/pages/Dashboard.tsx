import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { ErrorAlert } from "../components/ErrorAlert";
import { useModelStatus } from "../hooks/useModelStatus";
import { errorMessage, fetchHealth } from "../lib/api";
import { formatDateTime, formatSeconds } from "../lib/format";
import type { HealthResponse, JsonValue } from "../types/api";

function displayScalar(value: JsonValue): string {
  if (value === null) {
    return "—";
  }
  if (typeof value === "number") {
    return Number.isInteger(value)
      ? value.toLocaleString()
      : value.toLocaleString(undefined, { maximumFractionDigits: 6 });
  }
  if (typeof value === "boolean") {
    return value ? "yes" : "no";
  }
  if (typeof value === "string") {
    return value;
  }
  return JSON.stringify(value);
}

function isScalar(value: JsonValue): boolean {
  return value === null || typeof value !== "object" || Array.isArray(value);
}

function shortHash(value: string | null): string {
  if (!value) {
    return "—";
  }
  if (value.length <= 20) {
    return value;
  }
  return `${value.slice(0, 12)}…${value.slice(-6)}`;
}

interface MetricRecordProps {
  title: string;
  record: Record<string, JsonValue> | null;
}

function MetricRecord({ title, record }: MetricRecordProps) {
  if (!record || Object.keys(record).length === 0) {
    return null;
  }

  return (
    <section className="metadata-section">
      <h4>{title}</h4>
      <dl className="metric-list">
        {Object.entries(record).map(([key, value]) => {
          if (!isScalar(value)) {
            return null;
          }
          return (
            <div className="metric-row" key={key}>
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd>{displayScalar(value)}</dd>
            </div>
          );
        })}
      </dl>

      {Object.entries(record).map(([key, value]) => {
        if (isScalar(value)) {
          return null;
        }
        const nested = value as Record<string, JsonValue>;
        const scalarEntries = Object.entries(nested).filter(([, nestedValue]) =>
          isScalar(nestedValue),
        );
        if (scalarEntries.length === 0) {
          return null;
        }
        return (
          <div className="nested-metrics" key={key}>
            <h5>{key.replaceAll("_", " ")}</h5>
            <dl className="metric-list">
              {scalarEntries.map(([nestedKey, nestedValue]) => (
                <div className="metric-row" key={nestedKey}>
                  <dt>{nestedKey.replaceAll("_", " ")}</dt>
                  <dd>{displayScalar(nestedValue)}</dd>
                </div>
              ))}
            </dl>
          </div>
        );
      })}
    </section>
  );
}

export function DashboardPage() {
  const { status, loading, error, refresh } = useModelStatus();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthToken, setHealthToken] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setHealthLoading(true);
    setHealthError(null);

    fetchHealth()
      .then((response) => {
        if (!cancelled) {
          setHealth(response);
        }
      })
      .catch((requestError: unknown) => {
        if (!cancelled) {
          setHealthError(errorMessage(requestError));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setHealthLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [healthToken]);

  const metadata = status?.metadata ?? null;
  const ready = Boolean(status?.available);
  const modelStatusLabel = loading
    ? "Checking model…"
    : error
      ? "Model status unknown"
      : ready
        ? "Model ready"
        : "Model unavailable";

  return (
    <div className="page">
      <section className="page-heading">
        <div>
          <p className="eyebrow">Overview</p>
          <h1>Local pothole detection</h1>
          <p className="lede">
            Upload an image or video and the backend runs a single-class YOLOv8 model on this
            machine. Nothing is sent to a cloud service.
          </p>
        </div>
        <div className={`status-pill ${ready ? "status-ok" : "status-off"}`}>
          <span className="status-dot" aria-hidden="true" />
          {modelStatusLabel}
        </div>
      </section>

      {healthError ? (
        <ErrorAlert
          title="Backend health check failed"
          message={healthError}
          onRetry={() => setHealthToken((token) => token + 1)}
        />
      ) : null}

      <div className="grid grid-2">
        <section className="card">
          <div className="card-heading">
            <h2>Backend status</h2>
            {healthLoading ? <span className="muted">Loading…</span> : null}
          </div>
          {health ? (
            <dl className="metric-list">
              <div className="metric-row">
                <dt>Service</dt>
                <dd>{health.app_name}</dd>
              </div>
              <div className="metric-row">
                <dt>API version</dt>
                <dd>{health.version}</dd>
              </div>
              <div className="metric-row">
                <dt>Health</dt>
                <dd>{health.status}</dd>
              </div>
              <div className="metric-row">
                <dt>Model available</dt>
                <dd>{health.model_available ? "yes" : "no"}</dd>
              </div>
              <div className="metric-row">
                <dt>Uptime</dt>
                <dd>{formatSeconds(health.uptime_seconds)}</dd>
              </div>
            </dl>
          ) : (
            <p className="muted">No health response received.</p>
          )}
        </section>

        <section className="card">
          <div className="card-heading">
            <h2>Model</h2>
            <button
              type="button"
              className="button button-secondary button-small"
              onClick={refresh}
              disabled={loading}
            >
              Refresh
            </button>
          </div>

          {error ? (
            <ErrorAlert
              title="Model status could not be loaded"
              message={error}
              onRetry={refresh}
            />
          ) : null}

          {status ? (
            <>
              <dl className="metric-list">
                <div className="metric-row">
                  <dt>Available</dt>
                  <dd>{status.available ? "yes" : "no"}</dd>
                </div>
                <div className="metric-row">
                  <dt>Name</dt>
                  <dd>{status.model_name ?? "—"}</dd>
                </div>
                <div className="metric-row">
                  <dt>Device</dt>
                  <dd>{status.device}</dd>
                </div>
                <div className="metric-row">
                  <dt>Classes</dt>
                  <dd>{status.class_names.length ? status.class_names.join(", ") : "—"}</dd>
                </div>
                <div className="metric-row">
                  <dt>Pothole class ID</dt>
                  <dd>{status.pothole_class_id ?? "—"}</dd>
                </div>
                <div className="metric-row">
                  <dt>Default confidence</dt>
                  <dd>{status.confidence_threshold.toFixed(2)}</dd>
                </div>
                <div className="metric-row">
                  <dt>Inference size</dt>
                  <dd>{status.image_size}</dd>
                </div>
                <div className="metric-row">
                  <dt>Loaded at</dt>
                  <dd>{formatDateTime(status.loaded_at)}</dd>
                </div>
                <div className="metric-row metric-row-wide">
                  <dt>Model path</dt>
                  <dd>
                    <code>{status.model_path}</code>
                  </dd>
                </div>
              </dl>

              {status.reason ? (
                <div className="notice notice-warn">
                  <strong>Why is the model unavailable?</strong>
                  <p>{status.reason}</p>
                  <p>
                    Put your trained <code>best.pt</code> at <code>models/best.pt</code> and
                    restart the backend. The app never substitutes COCO weights.
                  </p>
                </div>
              ) : null}
            </>
          ) : null}
        </section>
      </div>

      <section className="card">
        <div className="card-heading">
          <h2>Model metadata</h2>
          {metadata ? <span className="muted">Read from models/model_metadata.json</span> : null}
        </div>

        {metadata ? (
          <>
            <dl className="metric-list metadata-provenance">
              <div className="metric-row">
                <dt>Model version</dt>
                <dd>{metadata.model_version ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Trained at</dt>
                <dd>{formatDateTime(metadata.trained_at)}</dd>
              </div>
              <div className="metric-row">
                <dt>Dataset version</dt>
                <dd>{metadata.dataset_version ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Split seed</dt>
                <dd>{metadata.split_seed ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Ultralytics</dt>
                <dd>{metadata.ultralytics_version ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Experiment</dt>
                <dd>{metadata.experiment_id ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Architecture</dt>
                <dd>{metadata.architecture ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Base checkpoint</dt>
                <dd>{metadata.base_checkpoint ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Checkpoint SHA-256</dt>
                <dd title={metadata.checkpoint_sha256 ?? undefined}>
                  {shortHash(metadata.checkpoint_sha256)}
                </dd>
              </div>
              <div className="metric-row">
                <dt>Dataset manifest SHA-256</dt>
                <dd title={metadata.dataset_manifest_sha256 ?? undefined}>
                  {shortHash(metadata.dataset_manifest_sha256)}
                </dd>
              </div>
              <div className="metric-row">
                <dt>Training image size</dt>
                <dd>{metadata.image_size ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Frozen threshold</dt>
                <dd>{metadata.confidence_threshold ?? "—"}</dd>
              </div>
              <div className="metric-row">
                <dt>Training GPU</dt>
                <dd>{metadata.gpu ?? "—"}</dd>
              </div>
            </dl>

            {metadata.notes ? (
              <p className="metadata-notes">
                {Array.isArray(metadata.notes) ? metadata.notes.join(" ") : metadata.notes}
              </p>
            ) : null}

            <div className="grid grid-2">
              <MetricRecord title="Frozen evaluation metrics" record={metadata.metrics} />
              <MetricRecord title="Per-source metrics" record={metadata.per_source} />
            </div>
            <MetricRecord title="Per-country metrics" record={metadata.per_country} />
          </>
        ) : (
          <p className="muted">
            No metadata loaded. Add <code>models/model_metadata.json</code> generated by the
            training notebook to show actual evaluation values. Nothing is invented here.
          </p>
        )}
      </section>

      <div className="grid grid-2">
        <Link to="/image" className="action-card">
          <span className="action-icon" aria-hidden="true">
            ▣
          </span>
          <span>
            <strong>Image detection</strong>
            <span>Upload a road photo, tune confidence, download the annotated result.</span>
          </span>
        </Link>
        <Link to="/video" className="action-card">
          <span className="action-icon" aria-hidden="true">
            ▶
          </span>
          <span>
            <strong>Video detection</strong>
            <span>Queue a video, follow progress, download the processed MP4.</span>
          </span>
        </Link>
      </div>
    </div>
  );
}
