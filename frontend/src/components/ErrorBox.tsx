import { ApiError, NetworkError } from "../api";

function bodyText(error: ApiError): string {
  if (error.bodyJson !== undefined) {
    return JSON.stringify(error.bodyJson, null, 2);
  }
  return error.bodyText === "" ? "(empty response body)" : error.bodyText;
}

interface ErrorBoxProps {
  error: unknown;
  title?: string;
}

/** Renders API failures verbatim: status line plus the untouched response body. */
export function ErrorBox({ error, title }: ErrorBoxProps) {
  if (error === null || error === undefined) return null;
  const prefix = title === undefined ? "" : `${title}: `;

  if (error instanceof ApiError) {
    return (
      <div className="my-2 border border-red-600 bg-red-50 p-2 text-sm">
        <div className="font-mono font-bold text-red-800">
          {prefix}HTTP {error.status} — {error.method} {error.url}
        </div>
        <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-all text-xs text-red-900">
          {bodyText(error)}
        </pre>
      </div>
    );
  }

  if (error instanceof NetworkError) {
    return (
      <div className="my-2 border border-red-600 bg-red-50 p-2 text-sm">
        <div className="font-mono font-bold text-red-800">
          {prefix}NETWORK ERROR — request did not reach the API
        </div>
        <div className="mt-1 font-mono text-xs">
          {error.method} {error.url}
        </div>
        <div className="mt-1 text-xs text-red-900">{error.message}</div>
        <div className="mt-1 text-xs text-red-900">
          If the browser reports a CORS failure, the backend needs
          CORSMiddleware; see the README for the exact snippet.
        </div>
      </div>
    );
  }

  return (
    <div className="my-2 border border-red-600 bg-red-50 p-2 text-sm">
      <div className="font-mono font-bold text-red-800">{prefix}Unexpected error</div>
      <pre className="mt-1 whitespace-pre-wrap break-all text-xs text-red-900">
        {error instanceof Error ? `${error.name}: ${error.message}` : String(error)}
      </pre>
    </div>
  );
}
