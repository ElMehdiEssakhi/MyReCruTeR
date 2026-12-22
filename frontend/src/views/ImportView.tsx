import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { apiFetch } from "../api";
import type { DocumentDetail, DocumentListResponse } from "../types";
import { DOCUMENT_STATUSES, isTerminalStatus } from "../types";
import { Elapsed } from "../components/Elapsed";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import { StatusBadge, statusLabel } from "../components/StatusBadge";
import { text } from "../components/Field";
import { date } from "../format";
import { DocumentSheet } from "./DocumentSheet";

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

const POLL_MS = 3000;

interface ImportViewProps {
  documentId: string | null;
  onOpenDocument: (documentId: string) => void;
  onCloseDocument: () => void;
}

export function ImportView({
  documentId,
  onOpenDocument,
  onCloseDocument,
}: ImportViewProps) {
  const [items, setItems] = useState<UploadItem[]>([]);
  const itemsRef = useRef<UploadItem[]>(items);
  itemsRef.current = items;
  const inflight = useRef<Set<string>>(new Set());

  const [status, setStatus] = useState("");
  const [limit, setLimit] = useState(25);
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<DocumentListResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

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
    } catch (pollError) {
      patch(item.key, { pollError, lastCheckedAt: Date.now() });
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
    } catch (uploadError) {
      patch(item.key, { state: "error", error: uploadError, endedAt: Date.now() });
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
  }, [status, limit, offset, refreshKey]);

  const total = data?.total ?? 0;
  const shownFrom = data === null || data.items.length === 0 ? 0 : data.offset + 1;
  const shownTo = data === null ? 0 : data.offset + data.items.length;

  return (
    <div className="stack">
      <header className="view-head">
        <h1>Importer</h1>
        <p>
          Choisissez des CV en PDF. Chaque fichier est envoyé seul et suivi
          jusqu'à sa prise en charge.
        </p>
      </header>

      <section className="dropzone">
        <label className="font-medium">
          Ajouter des CV (PDF)
          <input
            type="file"
            multiple
            accept="application/pdf,.pdf"
            onChange={(event) => {
              void handleFiles(event);
            }}
            className="mt-2 block text-sm"
          />
        </label>
        <p className="note">
          L'envoi est synchrone côté serveur : un CV scanné peut bloquer plusieurs
          minutes. L'état est relu toutes les 3 secondes jusqu'à Analysé, À
          vérifier ou Échec.
        </p>
      </section>

      {items.length === 0 ? null : (
        <section className="sheet">
          <div className="sheet-head">
            <h2>Envois de cette session</h2>
          </div>
          <div className="sheet-body">
            <div className="overflow-x-auto">
              <table className="ledger">
                <thead>
                  <tr>
                    <th>Fichier</th>
                    <th>Envoi</th>
                    <th>Statut</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {items.map((item) => {
                    const doc = item.doc;
                    const polling = doc !== null && !isTerminalStatus(doc.status);
                    return (
                      <tr key={item.key}>
                        <td>
                          <div className="break-all">{item.file.name}</div>
                          <div className="num text-xs text-muted">
                            {Math.max(1, Math.round(item.file.size / 1024))} Ko
                          </div>
                        </td>
                        <td>
                          {item.state === "queued" ? (
                            <span className="text-muted">En attente</span>
                          ) : item.state === "uploading" ? (
                            <span className="flex items-center gap-2">
                              <Spinner label="Envoi…" />
                              <Elapsed since={item.startedAt} until={item.endedAt} />
                            </span>
                          ) : item.state === "done" ? (
                            <span className="text-ok">Envoyé</span>
                          ) : (
                            <span className="text-fail">Échec de l'envoi</span>
                          )}
                          {doc?.duplicate === true ? (
                            <div className="mt-1">
                              <span className="badge border-review bg-review-wash text-review">
                                Doublon d'un document existant
                              </span>
                            </div>
                          ) : null}
                          <ErrorBox error={item.error} title="envoi" />
                        </td>
                        <td>
                          <StatusBadge status={doc?.status ?? null} />
                          {polling ? (
                            <div className="mt-1 flex items-center gap-2">
                              <Spinner label="Suivi" />
                              <Elapsed since={item.startedAt} />
                            </div>
                          ) : null}
                          {doc === null || item.lastCheckedAt === null ? null : (
                            <div className="num text-xs text-muted">
                              vérifié à{" "}
                              {new Date(item.lastCheckedAt).toLocaleTimeString("fr-FR")}
                            </div>
                          )}
                          <ErrorBox error={item.pollError} title="suivi" />
                        </td>
                        <td>
                          {doc === null ? (
                            "—"
                          ) : (
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => onOpenDocument(doc.id)}
                            >
                              Ouvrir
                            </button>
                          )}
                          {doc !== null && doc.error_code !== null ? (
                            <div className="mono mt-1 text-xs text-fail">
                              {doc.error_code}
                            </div>
                          ) : null}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      <div className={documentId === null ? "stack" : "split-doc"}>
        <div className="stack">
          <div className="flex flex-wrap items-end gap-3">
            <label className="w-40">
              <span className="label">Statut</span>
              <select
                className="select"
                value={status}
                onChange={(event) => {
                  setStatus(event.target.value);
                  setOffset(0);
                }}
              >
                <option value="">Tous</option>
                {DOCUMENT_STATUSES.map((value) => (
                  <option key={value} value={value}>
                    {statusLabel(value)}
                  </option>
                ))}
              </select>
            </label>
            <label className="w-24">
              <span className="label">Par page</span>
              <select
                className="select"
                value={limit}
                onChange={(event) => {
                  setLimit(Number(event.target.value));
                  setOffset(0);
                }}
              >
                {[10, 25, 50, 100].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
            <div className="ml-auto flex items-center gap-2">
              <button
                type="button"
                className="btn btn-sm"
                disabled={offset === 0 || loading}
                onClick={() => setOffset(Math.max(0, offset - limit))}
              >
                Précédent
              </button>
              <span className="num text-xs text-muted">
                {shownFrom}–{shownTo} sur {total}
              </span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={loading || offset + limit >= total}
                onClick={() => setOffset(offset + limit)}
              >
                Suivant
              </button>
            </div>
            {loading ? <Spinner label="Chargement…" /> : null}
          </div>

          <ErrorBox error={error} />

          {data === null ? null : data.items.length === 0 ? (
            <p className="text-sm text-muted">Aucun document pour ce filtre.</p>
          ) : (
            <div className="overflow-x-auto rounded border border-rule bg-sheet">
              <table className="ledger">
                <thead>
                  <tr>
                    <th>Fichier</th>
                    <th>Statut</th>
                    <th>Reçu le</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((document) => (
                    <tr
                      key={document.id}
                      data-clickable="true"
                      aria-selected={documentId === document.id}
                      tabIndex={0}
                      onClick={() => onOpenDocument(document.id)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          onOpenDocument(document.id);
                        }
                      }}
                    >
                      <td>
                        <div className="name break-all">
                          {text(document.original_filename)}
                        </div>
                        {document.error_code === null ? null : (
                          <div className="mono text-xs text-fail">
                            {document.error_code}
                          </div>
                        )}
                      </td>
                      <td>
                        <StatusBadge status={document.status} />
                      </td>
                      <td className="num text-xs">{date(document.received_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {documentId === null ? null : (
          <DocumentSheet
            documentId={documentId}
            onClose={onCloseDocument}
            onOpenDocument={onOpenDocument}
            onDeleted={() => {
              onCloseDocument();
              setRefreshKey((value) => value + 1);
            }}
          />
        )}
      </div>
    </div>
  );
}
