import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import type {
  DocumentDetail,
  DuplicatesResponse,
  ParseMeta,
  Registries,
} from "../types";
import { Elapsed } from "../components/Elapsed";
import { ErrorBox } from "../components/ErrorBox";
import { Field, text } from "../components/Field";
import { JsonTree } from "../components/JsonTree";
import { Spinner } from "../components/Spinner";
import { StatusBadge } from "../components/StatusBadge";
import { StringList } from "../components/StringList";

export function DocumentDetailTab({
  documentId,
  onOpen,
  onDeleted,
}: {
  documentId: string | null;
  onOpen: (documentId: string) => void;
  onDeleted: () => void;
}) {
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [registries, setRegistries] = useState<Registries | null>(null);
  const [registriesError, setRegistriesError] = useState<unknown>(null);
  const [parser, setParser] = useState("");
  const [embed, setEmbed] = useState(true);
  const [reparsing, setReparsing] = useState(false);
  const [reparseStart, setReparseStart] = useState<number | null>(null);
  const [reparseError, setReparseError] = useState<unknown>(null);
  const [deleting, setDeleting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleteError, setDeleteError] = useState<unknown>(null);
  const [duplicates, setDuplicates] = useState<DuplicatesResponse | null>(null);
  const [duplicatesError, setDuplicatesError] = useState<unknown>(null);
  const [duplicatesLoading, setDuplicatesLoading] = useState(false);
  const [duplicatesStart, setDuplicatesStart] = useState<number | null>(null);
  const [duplicatesEnd, setDuplicatesEnd] = useState<number | null>(null);

  useEffect(() => {
    if (documentId === null) {
      setDetail(null);
      setError(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setDetail(null);
    setReparseError(null);
    setConfirmDelete(false);
    setDeleteError(null);
    setDuplicates(null);
    setDuplicatesError(null);
    setDuplicatesLoading(false);
    setDuplicatesStart(null);
    setDuplicatesEnd(null);
    apiFetch<DocumentDetail>(`/documents/${documentId}`)
      .then((response) => {
        if (!cancelled) setDetail(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setError(cause);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [documentId]);

  useEffect(() => {
    let cancelled = false;
    apiFetch<Registries>("/meta/registries")
      .then((response) => {
        if (!cancelled) setRegistries(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setRegistriesError(cause);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function runReparse() {
    if (documentId === null) return;
    setReparsing(true);
    setReparseStart(Date.now());
    setReparseError(null);
    try {
      const response = await apiFetch<DocumentDetail>(
        `/documents/${documentId}/reparse`,
        {
          method: "POST",
          query: {
            parser: parser === "" ? undefined : parser,
            embed,
          },
        },
      );
      setDetail(response);
    } catch (cause) {
      setReparseError(cause);
    } finally {
      setReparsing(false);
      setReparseStart(null);
    }
  }

  async function runDelete() {
    if (documentId === null) return;
    if (!confirmDelete) {
      setConfirmDelete(true);
      return;
    }
    setDeleting(true);
    setDeleteError(null);
    try {
      await apiFetch<null>(`/documents/${documentId}`, { method: "DELETE" });
      setConfirmDelete(false);
      setDeleting(false);
      onDeleted();
    } catch (cause) {
      setDeleteError(cause);
      setDeleting(false);
    }
  }

  async function runDuplicates() {
    if (documentId === null) return;
    setDuplicatesLoading(true);
    setDuplicatesError(null);
    setDuplicates(null);
    setDuplicatesStart(Date.now());
    setDuplicatesEnd(null);
    try {
      const response = await apiFetch<DuplicatesResponse>(
        `/documents/${documentId}/duplicates`,
      );
      setDuplicates(response);
    } catch (cause) {
      setDuplicatesError(cause);
    } finally {
      setDuplicatesLoading(false);
      setDuplicatesEnd(Date.now());
    }
  }

  if (documentId === null) {
    return (
      <p className="text-sm text-gray-600">
        No document selected. Open one from the Documents list or from an
        Upload row.
      </p>
    );
  }

  const extraction = detail?.extraction ?? null;
  const parse = detail?.current_parse ?? null;
  const meta: Partial<ParseMeta> = parse === null ? {} : (parse.meta ?? {});

  return (
    <div className="space-y-4">
      <section className="border border-gray-400 p-3">
        <div className="mb-2 flex flex-wrap items-center gap-3">
          <h2 className="text-base font-bold">Document</h2>
          <span className="font-mono text-xs">{documentId}</span>
          {loading ? <Spinner label="GET /documents/{id}" /> : null}
        </div>

        <div className="mb-3 flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1 text-sm">
            parser
            <select
              value={parser}
              onChange={(event) => setParser(event.target.value)}
              className="border border-gray-400 px-1 py-0.5"
            >
              <option value="">(server default)</option>
              {(registries?.parsers ?? []).map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label
            className="flex items-center gap-1 text-sm"
            title="Recompute chunk embeddings after the new parse; without it retrieval loses this document's vectors"
          >
            <input
              type="checkbox"
              checked={embed}
              onChange={(event) => setEmbed(event.target.checked)}
            />
            embed
          </label>
          <button
            type="button"
            onClick={() => {
              void runReparse();
            }}
            disabled={reparsing}
            className="border border-gray-600 bg-gray-100 px-2 py-0.5 text-sm hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            {reparsing ? "reparsing…" : "reparse"}
          </button>
          {reparsing ? (
            <>
              <Spinner label="POST /documents/{id}/reparse" />
              <Elapsed since={reparseStart} />
            </>
          ) : null}
          <button
            type="button"
            onClick={() => {
              void runDelete();
            }}
            disabled={deleting}
            className="border border-red-700 bg-red-50 px-2 py-0.5 text-sm text-red-800 hover:bg-red-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {deleting
              ? "deleting…"
              : confirmDelete
                ? "confirm delete CV"
                : "delete CV"}
          </button>
          {confirmDelete && !deleting ? (
            <button
              type="button"
              onClick={() => setConfirmDelete(false)}
              className="border border-gray-400 px-2 py-0.5 text-sm hover:bg-white"
            >
              cancel
            </button>
          ) : null}
          <button
            type="button"
            onClick={() => {
              void runDuplicates();
            }}
            disabled={duplicatesLoading}
            title="GET /documents/{id}/duplicates"
            className="border border-gray-600 bg-gray-100 px-2 py-0.5 text-sm hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            {duplicatesLoading ? "checking duplicates…" : "possible duplicates"}
          </button>
          {duplicatesLoading ? (
            <>
              <Spinner label="GET /documents/{id}/duplicates" />
              <Elapsed since={duplicatesStart} />
            </>
          ) : duplicatesStart === null ? null : (
            <Elapsed since={duplicatesStart} until={duplicatesEnd} />
          )}
        </div>
        <p className="mb-2 text-xs text-gray-700">
          Reparse is synchronous and can take minutes; it replays the parser over
          the stored extraction. It replaces the parse and its chunks, so{" "}
          <code>embed</code> is on by default: without it the document keeps no
          vectors and retrieval degrades silently. A failed embed keeps the new
          parse and records <code>EMBEDDING_FAILED</code> on the document.
          Delete CV removes the document, file, extraction, parses, chunks and
          profiles. Possible duplicates compares the stored{" "}
          <code>email</code> and <code>phone_e164</code> only, excludes deleted
          documents and never merges anything.
        </p>
        {detail?.embedding === undefined ? null : detail.embedding.status ===
          "ok" ? (
          <p className="mb-2 text-xs text-green-800">
            embeddings: {detail.embedding.embedded ?? 0} embedded,{" "}
            {detail.embedding.skipped ?? 0} skipped
          </p>
        ) : detail.embedding.status === "failed" ? (
          <p className="mb-2 text-xs text-red-800">
            Parse kept, but embeddings failed ({detail.embedding.error}). The
            document now carries <code>error_code=EMBEDDING_FAILED</code>; retry
            with <code>POST /documents/&#123;id&#125;/embed</code>.
          </p>
        ) : (
          <p className="mb-2 text-xs text-gray-600">embedding skipped</p>
        )}
        <ErrorBox error={registriesError} title="GET /meta/registries" />
        <ErrorBox error={reparseError} title="reparse" />
        <ErrorBox error={deleteError} title="DELETE /documents/{id}" />
        <ErrorBox error={duplicatesError} title="GET /documents/{id}/duplicates" />
        <ErrorBox error={error} title="GET /documents/{id}" />

        {detail === null ? null : (
          <>
            <Field label="original_filename" value={text(detail.original_filename)} />
            <Field label="status" value={<StatusBadge status={detail.status} />} />
            <Field label="error_code" value={text(detail.error_code)} />
            <Field label="error_detail" value={text(detail.error_detail)} />
            <Field label="received_at" value={text(detail.received_at)} />
            <Field label="source_path" value={text(detail.source_path)} />
            <Field label="sha256" value={text(detail.sha256)} />
            {detail.duplicate === undefined ? null : (
              <Field label="duplicate (upload)" value={String(detail.duplicate)} />
            )}
          </>
        )}

        {duplicates === null ? null : duplicates.items.length === 0 ? (
          <p className="mt-3 text-sm text-gray-600">
            — no other non-deleted document shares this email or phone
          </p>
        ) : (
          <>
            <h3 className="mt-3 mb-1 text-sm font-bold">
              Possible duplicates ({duplicates.items.length})
            </h3>
            <div className="overflow-x-auto">
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr className="bg-gray-100 text-left">
                  <th className="border border-gray-300 px-2 py-1">filename</th>
                  <th className="border border-gray-300 px-2 py-1">status</th>
                  <th className="border border-gray-300 px-2 py-1">matched_on</th>
                  <th className="border border-gray-300 px-2 py-1">received_at</th>
                  <th className="border border-gray-300 px-2 py-1">id</th>
                </tr>
              </thead>
              <tbody>
                {duplicates.items.map((item) => (
                  <tr
                    key={item.document_id}
                    onClick={() => onOpen(item.document_id)}
                    className="cursor-pointer align-top hover:bg-yellow-50"
                  >
                    <td className="border border-gray-300 px-2 py-1 break-all">
                      {text(item.original_filename)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1">
                      <StatusBadge status={item.status} />
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {item.matched_on.length === 0
                        ? "—"
                        : item.matched_on.join(", ")}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {text(item.received_at)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      <span title={item.document_id}>
                        {item.document_id.slice(0, 8)}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
          </>
        )}
      </section>

      {detail === null ? null : (
        <>
          <section className="border border-gray-400 p-3">
            <h2 className="mb-2 text-base font-bold">Extraction</h2>
            {extraction === null ? (
              <p className="text-sm text-gray-600">
                — no extraction stored for this document
              </p>
            ) : (
              <>
                <Field label="extractor_name" value={text(extraction.extractor_name)} />
                <Field label="extractor_version" value={text(extraction.extractor_version)} />
                <Field label="method" value={text(extraction.method)} />
                <Field label="char_count" value={text(extraction.char_count)} />
                <Field label="created_at" value={text(extraction.created_at)} />
                <Field label="warnings" value={<StringList items={extraction.warnings} />} />
              </>
            )}
            <details className="mt-3 border border-gray-300 p-2">
              <summary className="cursor-pointer text-sm font-bold">
                Raw extracted text
              </summary>
              <p className="mt-2 text-sm text-gray-700">
                Not available. <code>GET /documents/&#123;id&#125;</code> returns only
                extraction metadata (id, extractor, method, warnings, char_count);
                there is no endpoint that returns the stored text, so this panel
                cannot be populated.
              </p>
            </details>
          </section>

          <section className="border border-gray-400 p-3">
            <h2 className="mb-2 text-base font-bold">Current parse</h2>
            {parse === null ? (
              <p className="text-sm text-gray-600">
                — no parse stored (status is{" "}
                <span className="font-mono">{detail.status}</span>)
              </p>
            ) : (
              <>
                <Field label="parser_name" value={text(parse.parser_name)} />
                <Field label="parser_version" value={text(parse.parser_version)} />
                <Field label="schema_version" value={text(parse.schema_version)} />
                <Field label="is_current" value={text(parse.is_current)} />
                <Field label="created_at" value={text(parse.created_at)} />
                <Field label="parse id" value={text(parse.id)} />
                <Field label="extraction_id" value={text(parse.extraction_id)} />

                <h3 className="mt-3 mb-1 text-sm font-bold">meta</h3>
                <Field label="needs_review" value={<StringList items={meta.needs_review} />} />
                <Field label="warnings" value={<StringList items={meta.warnings} />} />
                <Field label="llm_calls" value={text(meta.llm_calls)} />
                <Field label="llm_model" value={text(meta.llm_model)} />
                <Field label="fallback_used" value={text(meta.fallback_used)} />
                <Field label="sections_found" value={<StringList items={meta.sections_found} />} />
                <Field
                  label="source_by_field"
                  value={
                    meta.source_by_field === undefined ? null : (
                      <JsonTree value={meta.source_by_field} />
                    )
                  }
                />
              </>
            )}
          </section>

          <details open className="border border-gray-400 p-3">
            <summary className="cursor-pointer text-base font-bold">
              Parsed CV (JSON)
            </summary>
            <div className="mt-2">
              {parse === null ? (
                <span className="text-sm text-gray-500">—</span>
              ) : (
                <JsonTree value={parse.cv} />
              )}
            </div>
          </details>
        </>
      )}
    </div>
  );
}
