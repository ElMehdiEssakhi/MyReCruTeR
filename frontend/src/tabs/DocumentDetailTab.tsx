import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import type {
  DocumentDetail,
  ParseMeta,
  Registries,
} from "../types";
import { Elapsed } from "../components/Elapsed";
import { ErrorBox } from "../components/ErrorBox";
import { Field, text } from "../components/Field";
import { JsonTree } from "../components/JsonTree";
import { Spinner } from "../components/Spinner";
import { StatusBadge } from "../components/StatusBadge";

function StringList({ items }: { items: string[] | undefined }) {
  if (items === undefined || items.length === 0) {
    return <span className="text-gray-500">—</span>;
  }
  return (
    <ul className="list-disc pl-4">
      {items.map((item, index) => (
        <li key={`${index}-${item}`} className="break-all font-mono text-xs">
          {item}
        </li>
      ))}
    </ul>
  );
}

export function DocumentDetailTab({ documentId }: { documentId: string | null }) {
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [registries, setRegistries] = useState<Registries | null>(null);
  const [registriesError, setRegistriesError] = useState<unknown>(null);
  const [parser, setParser] = useState("");
  const [reparsing, setReparsing] = useState(false);
  const [reparseStart, setReparseStart] = useState<number | null>(null);
  const [reparseError, setReparseError] = useState<unknown>(null);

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
          query: { parser: parser === "" ? undefined : parser },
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
            disabled
            title="GET /documents/{id}/duplicates does not exist in the backend"
            className="cursor-not-allowed border border-gray-400 px-2 py-0.5 text-sm text-gray-400"
          >
            possible duplicates (not implemented)
          </button>
        </div>
        <p className="mb-2 text-xs text-gray-700">
          Reparse is synchronous and can take minutes; it replays the parser over
          the stored extraction. Possible duplicates would need{" "}
          <code>GET /documents/&#123;id&#125;/duplicates</code>, which is missing.
        </p>
        <ErrorBox error={registriesError} title="GET /meta/registries" />
        <ErrorBox error={reparseError} title="reparse" />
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
