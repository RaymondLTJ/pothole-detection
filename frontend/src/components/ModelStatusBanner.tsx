import { Link } from "react-router-dom";

import type { ModelStatusResponse } from "../types/api";

interface ModelStatusBannerProps {
  status: ModelStatusResponse | null;
  loading: boolean;
  error: string | null;
}

export function ModelStatusBanner({ status, loading, error }: ModelStatusBannerProps) {
  if (loading) {
    return (
      <div className="model-banner model-banner-neutral" role="status">
        Checking model status…
      </div>
    );
  }

  if (error) {
    return (
      <div className="model-banner model-banner-error" role="alert">
        <span>Model status could not be loaded: {error}</span>
        <Link to="/">Open dashboard</Link>
      </div>
    );
  }

  if (!status) {
    return (
      <div className="model-banner model-banner-error" role="alert">
        Model status is unavailable.
      </div>
    );
  }

  if (!status.available) {
    return (
      <div className="model-banner model-banner-error" role="alert">
        <span>
          <strong>Model unavailable.</strong>{" "}
          {status.reason ?? "Place your trained best.pt in the models directory and restart the backend."}
        </span>
        <Link to="/">Setup details</Link>
      </div>
    );
  }

  return (
    <div className="model-banner model-banner-ok" role="status">
      <span>
        <strong>{status.model_name ?? "Custom model"}</strong> loaded on {status.device} ·{" "}
        classes: {status.class_names.join(", ")} · default confidence{" "}
        {status.confidence_threshold.toFixed(2)}
      </span>
      <Link to="/">Model details</Link>
    </div>
  );
}
