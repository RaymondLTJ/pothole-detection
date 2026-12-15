import { useCallback, useEffect, useState } from "react";

import { errorMessage, fetchModelStatus } from "../lib/api";
import type { ModelStatusResponse } from "../types/api";

interface ModelStatusState {
  status: ModelStatusResponse | null;
  loading: boolean;
  error: string | null;
  refresh: () => void;
}

export function useModelStatus(): ModelStatusState {
  const [status, setStatus] = useState<ModelStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetchModelStatus()
      .then((response) => {
        if (!cancelled) {
          setStatus(response);
        }
      })
      .catch((requestError: unknown) => {
        if (!cancelled) {
          setError(errorMessage(requestError));
          setStatus(null);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [reloadToken]);

  const refresh = useCallback(() => {
    setReloadToken((token) => token + 1);
  }, []);

  return { status, loading, error, refresh };
}
