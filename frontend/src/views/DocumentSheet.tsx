import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import type {
  CV,
  DocumentDetail,
  DuplicatesResponse,
  Extraction,
  ParseMeta,
  Registries,
} from "../types";
import { Chips } from "../components/Chips";
import { DomainBadge } from "../components/DomainBadge";
import { Elapsed } from "../components/Elapsed";
import { ErrorBox } from "../components/ErrorBox";
import { Field, text } from "../components/Field";
import { JsonTree } from "../components/JsonTree";
import { Spinner } from "../components/Spinner";
import { StatusBadge } from "../components/StatusBadge";
import { StringList } from "../components/StringList";
import { TechnicalDetails } from "../components/TechnicalDetails";
import { date, range } from "../format";

function safeUrl(value: string): string | null {
  return /^https?:\/\//i.test(value) ? value : null;
}

const EXPERIENCE_TYPES: Record<string, string> = {
  fulltime: "temps plein",
  internship: "stage",
  alternance: "alternance",
};

function experienceType(value: string | null): string {
  if (value === null || value === "") return "";
  return EXPERIENCE_TYPES[value] ?? value;
}

function CvView({ cv }: { cv: CV }) {
  const { identity } = cv;
  return (
    <div className="stack">
      <section>
        <h3 className="section-title mb-2">Identité</h3>
        <p className="font-medium">{identity.full_name || "Nom non détecté"}</p>
        <p className="text-[13px] text-muted">
          {[identity.email, identity.phone_raw, identity.city, identity.country]
            .filter((value) => value !== "")
            .join(", ") || "Aucune coordonnée détectée."}
        </p>
        {identity.links.length === 0 ? null : (
          <p className="mt-1 flex flex-wrap gap-3 text-[13px]">
            {identity.links.map((link, index) => {
              const href = safeUrl(link.url);
              return href === null ? (
                <span key={index} className="break-all text-muted">
                  {link.kind} : {link.url}
                </span>
              ) : (
                <a
                  key={index}
                  className="break-all text-petrol underline underline-offset-2"
                  href={href}
                  target="_blank"
                  rel="noreferrer noopener"
                >
                  {link.kind}
                </a>
              );
            })}
          </p>
        )}
      </section>

      {cv.summary === "" ? null : (
        <section>
          <h3 className="section-title mb-1">Résumé</h3>
          <p className="max-w-[68ch] text-[13px]">{cv.summary}</p>
        </section>
      )}

      <section>
        <h3 className="section-title mb-2">Expériences</h3>
        {cv.experiences.length === 0 ? (
          <p className="text-sm text-muted">—</p>
        ) : (
          <ol className="stack" style={{ gap: 10 }}>
            {cv.experiences.map((item, index) => (
              <li key={index} className="border-l-2 border-rule pl-3">
                <div className="font-medium">
                  {item.title}
                  {item.company === "" ? "" : ` chez ${item.company}`}
                </div>
                <div className="text-xs text-muted">
                  {[
                    range(item.start_iso, item.end_iso, item.start, item.end, item.is_current),
                    item.location,
                    experienceType(item.type),
                  ]
                    .filter((value) => value !== "")
                    .join(", ") || "—"}
                </div>
                {item.bullets.length === 0 ? null : (
                  <ul className="mt-1 list-disc pl-4 text-[13px]">
                    {item.bullets.map((bullet, bulletIndex) => (
                      <li key={bulletIndex}>{bullet}</li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ol>
        )}
      </section>

      {cv.projects.length === 0 ? null : (
        <section>
          <h3 className="section-title mb-2">Projets</h3>
          <ol className="stack" style={{ gap: 10 }}>
            {cv.projects.map((item, index) => (
              <li key={index} className="border-l-2 border-rule pl-3">
                <div className="font-medium">
                  {item.name || "Projet"}
                  {item.role === "" ? "" : `, ${item.role}`}
                </div>
                <div className="text-xs text-muted">
                  {[range(item.start_iso, item.end_iso, item.start, item.end, false), item.technologies.join(", ")]
                    .filter((value) => value !== "" && value !== "—")
                    .join(", ") || "—"}
                </div>
                {item.description === "" ? null : (
                  <p className="text-[13px]">{item.description}</p>
                )}
                {item.bullets.length === 0 ? null : (
                  <ul className="mt-1 list-disc pl-4 text-[13px]">
                    {item.bullets.map((bullet, bulletIndex) => (
                      <li key={bulletIndex}>{bullet}</li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ol>
        </section>
      )}

      <section>
        <h3 className="section-title mb-2">Formation</h3>
        {cv.education.length === 0 ? (
          <p className="text-sm text-muted">—</p>
        ) : (
          <ul className="stack" style={{ gap: 6 }}>
            {cv.education.map((item, index) => (
              <li key={index} className="text-[13px]">
                <span className="font-medium">
                  {[item.degree, item.field].filter((value) => value !== "").join(", ") || "Diplôme"}
                </span>
                {", "}
                {[item.institution, item.location].filter((value) => value !== "").join(", ")}
                {item.start_year === "" && item.end_year === "" ? null : (
                  <span className="num text-muted">
                    {" "}
                    ({[item.start_year, item.end_year].filter((value) => value !== "").join(" – ")})
                  </span>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>

      <section>
        <h3 className="section-title mb-2">Compétences</h3>
        <Chips items={cv.skills} />
      </section>

      <section>
        <h3 className="section-title mb-2">Langues</h3>
        <Chips
          items={cv.languages.map(
            (language) =>
              [language.name, language.level].filter((value) => value !== "").join(" ") ||
              "—",
          )}
        />
      </section>

      {cv.certifications.length === 0 ? null : (
        <section>
          <h3 className="section-title mb-2">Certifications</h3>
          <ul className="list-disc pl-4 text-[13px]">
            {cv.certifications.map((item, index) => (
              <li key={index}>
                {[item.name, item.issuer, item.year].filter((value) => value !== "").join(", ")}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

interface DocumentSheetProps {
  documentId: string;
  onClose: () => void;
  onOpenDocument: (documentId: string) => void;
  onDeleted: () => void;
}

export function DocumentSheet({
  documentId,
  onClose,
  onOpenDocument,
  onDeleted,
}: DocumentSheetProps) {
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
    setReparsing(true);
    setReparseStart(Date.now());
    setReparseError(null);
    try {
      const response = await apiFetch<DocumentDetail>(
        `/documents/${documentId}/reparse`,
        {
          method: "POST",
          query: { parser: parser === "" ? undefined : parser, embed },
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

  const extraction: Extraction | null = detail?.extraction ?? null;
  const parse = detail?.current_parse ?? null;
  const meta: Partial<ParseMeta> = parse === null ? {} : (parse.meta ?? {});

  return (
    <section className="sheet">
      <div className="sheet-head">
        <h2 className="break-all">
          {detail?.original_filename ?? "Document"}
        </h2>
        {detail === null ? null : <StatusBadge status={detail.status} />}
        {loading ? <Spinner label="Chargement…" /> : null}
        <div className="actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              void runDuplicates();
            }}
            disabled={duplicatesLoading}
            title="GET /documents/{id}/duplicates"
          >
            {duplicatesLoading ? "Recherche…" : "Doublons possibles"}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              void runReparse();
            }}
            disabled={reparsing || detail === null}
            title="POST /documents/{id}/reparse"
          >
            {reparsing ? "Analyse…" : "Relancer l'analyse"}
          </button>
          <button
            type="button"
            className="btn btn-danger btn-sm"
            onClick={() => {
              void runDelete();
            }}
            disabled={deleting}
            title="DELETE /documents/{id}"
          >
            {deleting
              ? "Suppression…"
              : confirmDelete
                ? "Confirmer la suppression"
                : "Supprimer"}
          </button>
          {confirmDelete && !deleting ? (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setConfirmDelete(false)}
            >
              Annuler
            </button>
          ) : null}
          <button type="button" className="btn btn-sm" onClick={onClose}>
            Fermer
          </button>
        </div>
        <div className="sub">
          {detail === null
            ? ""
            : `Reçu le ${date(detail.received_at)}${
                detail.error_code === null ? "" : `, erreur ${detail.error_code}`
              }`}
        </div>
      </div>

      <div className="sheet-body">
        {reparsing ? (
          <span className="flex items-center gap-2">
            <Spinner label="Analyse en cours" />
            <Elapsed since={reparseStart} />
          </span>
        ) : null}
        {detail === null ? null : (
          <section>
            <h3 className="section-title mb-2">Domaine</h3>
            <DomainBadge field={detail.field} score={detail.field_score} />
          </section>
        )}

        {duplicatesLoading ? (
          <span className="flex items-center gap-2">
            <Spinner label="Recherche de doublons" />
            <Elapsed since={duplicatesStart} />
          </span>
        ) : duplicatesStart === null ? null : (
          <p className="text-xs text-muted">
            Recherche terminée en <Elapsed since={duplicatesStart} until={duplicatesEnd} />
          </p>
        )}

        <ErrorBox error={error} title="GET /documents/{id}" />
        <ErrorBox error={reparseError} title="reparse" />
        <ErrorBox error={deleteError} title="DELETE /documents/{id}" />
        <ErrorBox error={duplicatesError} title="GET /documents/{id}/duplicates" />

        {detail?.embedding === undefined ? null : detail.embedding.status === "ok" ? (
          <p className="text-xs text-ok">
            Embeddings : {detail.embedding.embedded ?? 0} calculés,{" "}
            {detail.embedding.skipped ?? 0} ignorés.
          </p>
        ) : detail.embedding.status === "failed" ? (
          <p className="text-xs text-fail">
            Analyse conservée, mais les embeddings ont échoué (
            {detail.embedding.error}). Le document porte error_code=EMBEDDING_FAILED ;
            relancez avec POST /documents/&#123;id&#125;/embed.
          </p>
        ) : (
          <p className="text-xs text-muted">Embeddings ignorés.</p>
        )}

        {duplicates === null ? null : duplicates.items.length === 0 ? (
          <p className="text-sm text-muted">
            Aucun autre document non supprimé ne partage cet e-mail ou ce téléphone.
          </p>
        ) : (
          <div className="stack">
            <h3 className="section-title">
              Doublons possibles ({duplicates.items.length})
            </h3>
            <div className="overflow-x-auto rounded border border-rule">
              <table className="ledger">
                <thead>
                  <tr>
                    <th>Fichier</th>
                    <th>Statut</th>
                    <th>Correspond sur</th>
                    <th>Reçu le</th>
                  </tr>
                </thead>
                <tbody>
                  {duplicates.items.map((item) => (
                    <tr
                      key={item.document_id}
                      data-clickable="true"
                      tabIndex={0}
                      onClick={() => onOpenDocument(item.document_id)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          onOpenDocument(item.document_id);
                        }
                      }}
                    >
                      <td>{text(item.original_filename)}</td>
                      <td>
                        <StatusBadge status={item.status} />
                      </td>
                      <td className="text-xs">
                        {item.matched_on.length === 0 ? "—" : item.matched_on.join(", ")}
                      </td>
                      <td className="num text-xs">{date(item.received_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {detail === null ? null : parse === null ? (
          <p className="text-sm text-muted">
            Aucune analyse enregistrée pour ce document (statut {detail.status}).
          </p>
        ) : (
          <CvView cv={parse.cv} />
        )}

        {extraction === null ? null : (
          <p className="note">
            Extraction : {text(extraction.extractor_name)} {text(extraction.extractor_version)},
            méthode {text(extraction.method)}, {text(extraction.char_count)} caractères
            {extraction.warnings.length === 0
              ? "."
              : `, ${extraction.warnings.length} avertissement(s).`}
          </p>
        )}

        <TechnicalDetails>
          <ErrorBox error={registriesError} title="GET /meta/registries" />
          <div className="flex flex-wrap items-end gap-3">
            <label className="w-52">
              <span className="label">Parser (prochain « Relancer l'analyse »)</span>
              <select
                className="select"
                value={parser}
                onChange={(event) => setParser(event.target.value)}
              >
                <option value="">(défaut du serveur)</option>
                {(registries?.parsers ?? []).map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            <label
              className="flex items-center gap-2 text-[13px]"
              title="Recalcule les vecteurs des fragments après la nouvelle analyse ; sans cela la recherche sémantique perd ce document."
            >
              <input
                type="checkbox"
                checked={embed}
                onChange={(event) => setEmbed(event.target.checked)}
              />
              Recalculer les embeddings
            </label>
          </div>
          <p className="note">
            Relancer l'analyse est synchrone et peut prendre plusieurs minutes sur
            un scan : il rejoue le parser sur le texte extrait stocké et remplace
            l'analyse et ses fragments. Garder les embeddings est coché par défaut.
            Supprimer retire le document, le fichier, les analyses, fragments et
            profils. Les doublons ne comparent que l'e-mail et le téléphone et ne
            fusionnent rien.
          </p>

          {detail === null ? null : (
            <>
              <Field label="id" value={<span className="mono break-all">{detail.id}</span>} />
              <Field label="sha256" value={<span className="mono break-all">{detail.sha256}</span>} />
              <Field label="source_path" value={<span className="mono break-all">{detail.source_path}</span>} />
              <Field label="status" value={text(detail.status)} />
              <Field label="field" value={text(detail.field)} />
              <Field label="field_score" value={text(detail.field_score)} />
              <Field label="error_code" value={text(detail.error_code)} />
              <Field label="error_detail" value={text(detail.error_detail)} />
              <Field label="received_at" value={text(detail.received_at)} />
              {detail.duplicate === undefined ? null : (
                <Field label="duplicate (upload)" value={String(detail.duplicate)} />
              )}
            </>
          )}

          {extraction === null ? (
            <p className="text-xs text-muted">Aucune extraction stockée.</p>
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

          {parse === null ? null : (
            <>
              <Field label="parser_name" value={text(parse.parser_name)} />
              <Field label="parser_version" value={text(parse.parser_version)} />
              <Field label="schema_version" value={text(parse.schema_version)} />
              <Field label="is_current" value={text(parse.is_current)} />
              <Field label="created_at" value={text(parse.created_at)} />
              <Field label="parse id" value={<span className="mono break-all">{parse.id}</span>} />
              <Field label="extraction_id" value={<span className="mono break-all">{parse.extraction_id}</span>} />
              <Field label="needs_review" value={<StringList items={meta.needs_review} />} />
              <Field label="warnings" value={<StringList items={meta.warnings} />} />
              <Field label="llm_calls" value={text(meta.llm_calls)} />
              <Field label="llm_model" value={text(meta.llm_model)} />
              <Field label="fallback_used" value={text(meta.fallback_used)} />
              <Field label="sections_found" value={<StringList items={meta.sections_found} />} />
              {meta.source_by_field === undefined ? null : (
                <Field label="source_by_field" value={<JsonTree value={meta.source_by_field} />} />
              )}
              <details className="tech" open>
                <summary>CV analysé (JSON)</summary>
                <JsonTree value={parse.cv} />
              </details>
            </>
          )}

          <p className="note">
            Le texte extrait brut n'est pas exposé par GET /documents/&#123;id&#125; :
            seul le CV analysé ci-dessus et les métadonnées d'extraction sont
            disponibles.
          </p>
        </TechnicalDetails>
      </div>
    </section>
  );
}
