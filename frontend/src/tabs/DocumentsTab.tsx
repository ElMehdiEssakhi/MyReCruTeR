import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import type { DocumentListResponse } from "../types";
import { DOCUMENT_STATUSES } from "../types";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import { StatusBadge } from "../components/StatusBadge";
import { text } from "../components/Field";

interface DocumentsTabProps {
  onOpen: (documentId: string) => void;
}

export function DocumentsTab({ onOpen }: DocumentsTabProps) {
  const [status, setStatus] = useState("");
  const [limit, setLimit] = useState(25);
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<DocumentListResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    apiFetch<DocumentListResponse>("/documents", {
      query: { status: status === "" ? undefined : status, limit, offset },
    })
      .then((response) => {
        if (!cancelled) setData(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) {
          setData(null);
          setError(cause);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [status, limit, offset]);

  const total = data?.total ?? 0;
  const shownFrom = data === null || data.items.length === 0 ? 0 : data.offset + 1;
  const shownTo = data === null ? 0 : data.offset + data.items.length;

  return (
    <div className="space-y-3">
      <section className="flex flex-wrap items-end gap-3 border border-gray-400 p-3 text-sm">
        <label className="flex flex-col gap-1">
          <span className="text-xs text-gray-600">status query param</span>
          <select
            value={status}
            onChange={(event) => {
              setStatus(event.target.value);
              setOffset(0);
            }}
            className="border border-gray-400 px-1 py-0.5"
          >
            <option value="">(all)</option>
            {DOCUMENT_STATUSES.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-xs text-gray-600">limit</span>
          <select
            value={limit}
            onChange={(event) => {
              setLimit(Number(event.target.value));
              setOffset(0);
            }}
            className="border border-gray-400 px-1 py-0.5"
          >
            {[10, 25, 50, 100].map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </label>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={offset === 0 || loading}
            onClick={() => setOffset(Math.max(0, offset - limit))}
            className="border border-gray-500 bg-gray-100 px-2 py-0.5 disabled:cursor-not-allowed disabled:opacity-50"
          >
            prev
          </button>
          <span className="font-mono text-xs">
            offset {offset} · showing {shownFrom}–{shownTo} of {total}
          </span>
          <button
            type="button"
            disabled={loading || offset + limit >= total}
            onClick={() => setOffset(offset + limit)}
            className="border border-gray-500 bg-gray-100 px-2 py-0.5 disabled:cursor-not-allowed disabled:opacity-50"
          >
            next
          </button>
        </div>
        {loading ? <Spinner label="GET /documents" /> : null}
      </section>

      <ErrorBox error={error} />

      {data === null ? null : data.items.length === 0 ? (
        <p className="text-sm text-gray-600">No documents for this filter.</p>
      ) : (
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr className="bg-gray-100 text-left">
              <th className="border border-gray-300 px-2 py-1">filename</th>
              <th className="border border-gray-300 px-2 py-1">status</th>
              <th className="border border-gray-300 px-2 py-1">error_code</th>
              <th className="border border-gray-300 px-2 py-1">received_at</th>
              <th className="border border-gray-300 px-2 py-1">id</th>
            </tr>
          </thead>
          <tbody>
            {data.items.map((document) => (
              <tr
                key={document.id}
                onClick={() => onOpen(document.id)}
                className="cursor-pointer align-top hover:bg-yellow-50"
              >
                <td className="border border-gray-300 px-2 py-1 break-all">
                  {text(document.original_filename)}
                </td>
                <td className="border border-gray-300 px-2 py-1">
                  <StatusBadge status={document.status} />
                </td>
                <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                  {text(document.error_code)}
                </td>
                <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                  {text(document.received_at)}
                </td>
                <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                  <span title={document.id}>{document.id.slice(0, 8)}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <p className="text-xs text-gray-600">
        Click a row to open the document detail. The list returns exactly what
        the API returns; no client-side sorting.
      </p>
    </div>
  );
}
