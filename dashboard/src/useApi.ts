import { useEffect, useState } from "react";

// Load something from the API when the page opens, and again whenever `deps` change.
// Returns the data, the error message if it failed, and whether it is still loading.
export function useApi<T>(load: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let current = true; // ignore an older request that finishes after a newer one
    setLoading(true);
    setError(null);
    load()
      .then((d) => current && setData(d))
      .catch((e: Error) => current && setError(e.message))
      .finally(() => current && setLoading(false));
    return () => {
      current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return { data, error, loading };
}
