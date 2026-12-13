import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { apiFetch } from "../api";
import type { DocumentDetail } from "../types";
import { isTerminalStatus } from "../types";
import { Elapsed } from "../components/Elapsed";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import { StatusBadge } from "../components/StatusBadge";

type UploadState = "queued" | "uploading" | "done" | "error";

interface UploadItem {
  key: string;
  file: File;
  state: UploadState;
  startedAt: number | null;
  endedAt: number | null;
  doc: DocumentDetail | null;
  error: unknown;
  pollError: unknown;
  lastCheckedAt: number | null;
}

interface UploadTabProps {
  onOpen: (documentId: string) => void;
}

const POLL_MS = 3000;

export function UploadTab({ onOpen }: UploadTabProps) {
  const [items, setItems] = useState<UploadItem[]>([]);
  const itemsRef = useRef<UploadItem[]>(items);
  itemsRef.current = items;
  const inflight = useRef<Set<string>>(new Set());

  function patch(key: string, changes: Partial<UploadItem>) {
    setItems((previous) =>
      previous.map((item) => (item.key === key ? { ...item, ...changes } : item)),
    );
  }

  async function poll(item: UploadItem) {
    const doc = item.doc;
    if (doc === null) return;
    if (inflight.current.has(item.key)) return;
    inflight.current.add(item.key);
    try {
      const fresh = await apiFetch<DocumentDetail>(`/documents/${doc.id}`);
      patch(item.key, { doc: fresh, pollError: null, lastCheckedAt: Date.now() });
    } catch (error) {
      patch(item.key, { pollError: error, lastCheckedAt: Date.now() });
    } finally {
      inflight.current.delete(item.key);
    }
  }

  useEffect(() => {
    const id = setInterval(() => {
      for (const item of itemsRef.current) {
        if (item.doc === null || isTerminalStatus(item.doc.status)) continue;
        void poll(item);
      }
    }, POLL_MS);
    return () => clearInterval(id);
    // poll only touches state setters and refs, so an empty dep list is safe.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function upload(item: UploadItem) {
    const startedAt = Date.now();
    patch(item.key, { state: "uploading", startedAt, error: null });
    const form = new FormData();
    form.append("file", item.file, item.file.name);
    try {
      const doc = await apiFetch<DocumentDetail>("/documents", {
        method: "POST",
        form,
      });
      patch(item.key, { state: "done", doc, endedAt: Date.now(), error: null });
    } catch (error) {
      patch(item.key, { state: "error", error, endedAt: Date.now() });
    }
  }

  async function handleFiles(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    event.target.value = "";
    if (files.length === 0) return;

    const stamp = Date.now();
    const created: UploadItem[] = files.map((file, index) => ({
      key: `${stamp}-${index}-${file.name}`,
      file,
      state: "queued",
      startedAt: null,
      endedAt: null,
      doc: null,
      error: null,
      pollError: null,
      lastCheckedAt: null,
    }));

    setItems((previous) => [...previous, ...created]);
    // One POST /documents per file: the route accepts a single "file" field.
    for (const item of created) {
      await upload(item);
    }
  }

  return (
    <div className="space-y-4">
      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">Upload documents</h2>
        <input
          type="file"
          multiple
          accept="application/pdf,.pdf"
          onChange={(event) => {
            void handleFiles(event);
          }}
          className="text-sm"
        />
        <p className="mt-2 text-xs text-gray-700">
          Each file is sent as its own <code>POST /documents</code> (the endpoint
          takes one <code>file</code> field; processing is synchronous, so a
          large/scanned CV can block this request for minutes). Every 3 s the
          document is re-read with <code>GET /documents/&#123;id&#125;</code>
          until its status is <code>parsed</code>, <code>needs_review</code> or
          <code>failed</code>.
        </p>
      </section>

      {items.length === 0 ? (
        <p className="text-sm text-gray-600">No uploads in this session yet.</p>
      ) : (
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr className="bg-gray-100 text-left">
              <th className="border border-gray-300 px-2 py-1">File</th>
              <th className="border border-gray-300 px-2 py-1">State</th>
              <th className="border border-gray-300 px-2 py-1">Document</th>
              <th className="border border-gray-300 px-2 py-1">Status</th>
              <th className="border border-gray-300 px-2 py-1">error_code</th>
            </tr>
          </thead>
          <tbody>
            {items.map((item) => {
              const doc = item.doc;
              const polling = doc !== null && !isTerminalStatus(doc.status);
              return (
                <tr key={item.key} className="align-top">
                  <td className="border border-gray-300 px-2 py-1">
                    <div className="break-all">{item.file.name}</div>
                    <div className="text-xs text-gray-600">{item.file.size} bytes</div>
                  </td>
                  <td className="border border-gray-300 px-2 py-1">
                    {item.state === "queued" ? (
                      <span>queued</span>
                    ) : item.state === "uploading" ? (
                      <span className="flex items-center gap-2">
                        <Spinner label="POST /documents" />
                        <Elapsed since={item.startedAt} until={item.endedAt} />
                      </span>
                    ) : item.state === "done" ? (
                      <span className="text-green-800">done</span>
                    ) : (
                      <span className="text-red-800">request failed</span>
                    )}
                    {doc?.duplicate === true ? (
                      <div className="mt-1 border border-amber-600 bg-amber-100 px-1 text-xs">
                        duplicate of an existing document
                      </div>
                    ) : null}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {doc === null ? (
                      "—"
                    ) : (
                      <>
                        <div className="break-all">{doc.id}</div>
                        <button
                          type="button"
                          onClick={() => onOpen(doc.id)}
                          className="mt-1 border border-gray-500 bg-gray-100 px-1 hover:bg-white"
                        >
                          open
                        </button>
                      </>
                    )}
                  </td>
                  <td className="border border-gray-300 px-2 py-1">
                    <StatusBadge status={doc?.status ?? null} />
                    {polling ? (
                      <div className="mt-1 flex items-center gap-2">
                        <Spinner label="polling 3s" />
                        <Elapsed since={item.startedAt} />
                      </div>
                    ) : null}
                    {doc === null || item.lastCheckedAt === null ? null : (
                      <div className="mt-1 text-xs text-gray-600">
                        last poll {new Date(item.lastCheckedAt).toLocaleTimeString()}
                      </div>
                    )}
                    <ErrorBox error={item.pollError} title="poll" />
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {doc === null ? (
                      "—"
                    ) : doc.error_code === null ? (
                      "—"
                    ) : (
                      <span className="text-red-800">{doc.error_code}</span>
                    )}
                    <ErrorBox error={item.error} title="upload" />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}
