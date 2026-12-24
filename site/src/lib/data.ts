import { useEffect, useState } from "react";

const cache = new Map<string, Promise<unknown>>();

export function dataUrl(relPath: string): string {
  const clean = relPath.replace(/^\/+/, "");
  return new URL(`data/${clean}`, window.location.href).toString();
}

export function fetchJson<T>(relPath: string): Promise<T> {
  const hit = cache.get(relPath);
  if (hit) return hit as Promise<T>;
  const req = fetch(dataUrl(relPath)).then((res) => {
    if (!res.ok) {
      cache.delete(relPath);
      throw new Error(`HTTP ${res.status} loading data/${relPath}`);
    }
    return res.json() as Promise<T>;
  });
  cache.set(relPath, req);
  return req;
}

export function safeShardStem(rawId: string): string {
  return rawId.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || "item";
}

export function useJson<T>(relPath: string | null): {
  data: T | null;
  loading: boolean;
  error: string | null;
} {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState<boolean>(Boolean(relPath));
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!relPath) {
      setData(null);
      setLoading(false);
      setError(null);
      return;
    }
    let alive = true;
    setLoading(true);
    setError(null);
    fetchJson<T>(relPath)
      .then((res) => {
        if (!alive) return;
        setData(res);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!alive) return;
        setError(err instanceof Error ? err.message : String(err));
        setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [relPath]);

  return { data, loading, error };
}

export function pillClass(score: number, strictPass = false): string {
  if (strictPass || score >= 0.99) return "pill pill-good";
  if (score <= 0) return "pill pill-bad";
  return "pill pill-mid";
}
