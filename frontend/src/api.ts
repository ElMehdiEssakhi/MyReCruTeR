/**
 * Plain fetch wrapper. No retries, no logging, no content parsing beyond JSON.
 *
 * The backend guards every data route with X-API-Key (and adds no CORS layer).
 * Both failures are surfaced verbatim instead of being hidden.
 */

const configuredBase = (import.meta.env.VITE_API_URL ?? "").trim();
export const API_BASE = (configuredBase === "" ? "http://localhost:8000" : configuredBase).replace(
  /\/+$/,
  "",
);

const API_KEY = (import.meta.env.VITE_API_KEY ?? "").trim();

export class ApiError extends Error {
  readonly status: number;
  readonly bodyText: string;
  readonly bodyJson: unknown;
  readonly method: string;
  readonly url: string;

  constructor(
    status: number,
    bodyText: string,
    bodyJson: unknown,
    method: string,
    url: string,
  ) {
    super(`HTTP ${status} for ${method} ${url}`);
    this.name = "ApiError";
    this.status = status;
    this.bodyText = bodyText;
    this.bodyJson = bodyJson;
    this.method = method;
    this.url = url;
  }
}

export class NetworkError extends Error {
  readonly method: string;
  readonly url: string;

  constructor(method: string, url: string, cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause));
    this.name = "NetworkError";
    this.method = method;
    this.url = url;
  }
}

export type QueryValue =
  | string
  | number
  | boolean
  | null
  | undefined
  | readonly (string | number)[];

export function buildUrl(
  path: string,
  query?: Record<string, QueryValue>,
): string {
  const url = new URL(API_BASE + (path.startsWith("/") ? path : `/${path}`));
  if (query !== undefined) {
    for (const [key, value] of Object.entries(query)) {
      if (value === null || value === undefined) continue;
      if (Array.isArray(value)) {
        for (const item of value) url.searchParams.append(key, String(item));
        continue;
      }
      if (typeof value === "string" && value === "") continue;
      url.searchParams.append(key, String(value));
    }
  }
  return url.toString();
}

export interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  query?: Record<string, QueryValue>;
  /** multipart body: the browser sets Content-Type with the boundary. */
  form?: FormData;
  /** JSON body (unused by this UI today, kept for future routes). */
  json?: unknown;
  signal?: AbortSignal;
}

export async function apiFetch<T>(
  path: string,
  options: RequestOptions = {},
): Promise<T> {
  const method = options.method ?? "GET";
  const url = buildUrl(path, options.query);
  const headers: Record<string, string> = { Accept: "application/json" };
  if (API_KEY !== "") headers["X-API-Key"] = API_KEY;

  let body: BodyInit | undefined;
  if (options.form !== undefined) {
    body = options.form;
  } else if (options.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.json);
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method,
      headers,
      body,
      signal: options.signal,
    });
  } catch (cause) {
    throw new NetworkError(method, url, cause);
  }

  const bodyText = await response.text();
  let bodyJson: unknown;
  if (bodyText !== "") {
    try {
      bodyJson = JSON.parse(bodyText);
    } catch {
      bodyJson = undefined;
    }
  }

  if (!response.ok) {
    throw new ApiError(response.status, bodyText, bodyJson, method, url);
  }

  return (bodyJson === undefined ? null : bodyJson) as T;
}
