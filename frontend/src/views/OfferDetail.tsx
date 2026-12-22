import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import type { OfferDetail as OfferDetailData, OfferMatchesResponse } from "../types";
import { Chips } from "../components/Chips";
import { ErrorBox } from "../components/ErrorBox";
import { Field, text } from "../components/Field";
import { JsonTree } from "../components/JsonTree";
import { MatchEvidence, MatchFit } from "../components/MatchBreakdown";
import { OfferForm, type OfferFormSubmit } from "../components/OfferForm";
import { Spinner } from "../components/Spinner";
import { StatusBadge } from "../components/StatusBadge";
import { StringList } from "../components/StringList";
import { TechnicalDetails } from "../components/TechnicalDetails";
import { VerdictSpine } from "../components/VerdictSpine";
import { date } from "../format";

function experienceRange(min: number | null, max: number | null): string {
  if (min === null && max === null) return "—";
  return `${min === null ? "?" : min} à ${max === null ? "?" : max} ans`;
}

const REQUIREMENT_LABELS: Record<string, string> = {
  required: "requise",
  preferred: "appréciée",
  excluded: "exclue",
  unspecified: "non précisée",
};

function OfferSections({ detail }: { detail: OfferDetailData }) {
  const offer = detail.offer;
  const languages = offer.languages.map(
    (language) =>
      `${language.language}${language.level ? ` ${language.level}` : ""} (${
        REQUIREMENT_LABELS[language.requirement] ?? language.requirement
      })`,
  );
  return (
    <>
      <section>
        <h3 className="section-title mb-2">Poste</h3>
        <Field label="Entreprise" value={text(detail.company)} />
        <Field label="Lieu" value={text(detail.location)} />
        <Field label="Contrat" value={text(detail.contract)} />
        {offer.contract_terms?.length ? (
          <Field label="Termes du contrat" value={offer.contract_terms.join(", ")} />
        ) : null}
        <Field label="Télétravail" value={text(offer.remote)} />
        <Field label="Salaire" value={text(offer.salary)} />
        <Field label="Séniorité" value={text(offer.seniority)} />
        {offer.seniority_inferred ? (
          <Field label="Séniorité déduite" value={offer.seniority_inferred} />
        ) : null}
        <Field
          label="Expérience requise"
          value={experienceRange(
            offer.experience.min_years ?? detail.min_years,
            offer.experience.max_years ?? detail.max_years,
          )}
        />
        <Field
          label="Formation"
          value={
            offer.education_level.min === "" && offer.education_level.max === ""
              ? "—"
              : `${offer.education_level.min || "?"} à ${offer.education_level.max || "?"}`
          }
        />
        <Field label="Langues" value={<StringList items={languages} />} />
      </section>

      {offer.description === "" ? null : (
        <section>
          <h3 className="section-title mb-1">Description</h3>
          <p className="max-w-[68ch] text-[13px]">{offer.description}</p>
        </section>
      )}

      {offer.responsibilities.length === 0 ? null : (
        <section>
          <h3 className="section-title mb-1">Missions</h3>
          <StringList items={offer.responsibilities} />
        </section>
      )}

      {offer.benefits?.length ? (
        <section>
          <h3 className="section-title mb-1">Avantages</h3>
          <StringList items={offer.benefits} />
        </section>
      ) : null}

      <section>
        <h3 className="section-title mb-2">Compétences</h3>
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center gap-1">
            <span className="text-xs text-muted">Requises</span>
            <Chips items={offer.required_skills} />
          </div>
          <div className="flex flex-wrap items-center gap-1">
            <span className="text-xs text-muted">Appréciées</span>
            <Chips items={offer.preferred_skills} />
          </div>
          {offer.other_skills.length === 0 ? null : (
            <div className="flex flex-wrap items-center gap-1">
              <span className="text-xs text-muted">Autres</span>
              <Chips items={offer.other_skills} />
            </div>
          )}
          {offer.unknown_skills.length === 0 ? null : (
            <div className="flex flex-wrap items-center gap-1">
              <span className="text-xs text-muted">Non résolues</span>
              <Chips items={offer.unknown_skills} tone="miss" />
            </div>
          )}
        </div>
      </section>
    </>
  );
}

interface OfferDetailProps {
  offerId: string;
  onClose: () => void;
  onDeleted: () => void;
  onChanged: () => void;
}

export function OfferDetail({
  offerId,
  onClose,
  onDeleted,
  onChanged,
}: OfferDetailProps) {
  const [detail, setDetail] = useState<OfferDetailData | null>(null);
  const [detailError, setDetailError] = useState<unknown>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [editingOffer, setEditingOffer] = useState(false);
  const [savingEdit, setSavingEdit] = useState(false);
  const [editError, setEditError] = useState<unknown>(null);
  const [publishing, setPublishing] = useState(false);
  const [publishError, setPublishError] = useState<unknown>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<unknown>(null);
  const [version, setVersion] = useState(0);

  const [matches, setMatches] = useState<OfferMatchesResponse | null>(null);
  const [matchesError, setMatchesError] = useState<unknown>(null);
  const [loadingMatches, setLoadingMatches] = useState(false);
  const [minScoreText, setMinScoreText] = useState("");

  useEffect(() => {
    let cancelled = false;
    setLoadingDetail(true);
    setDetailError(null);
    setDetail(null);
    setEditingOffer(false);
    setEditError(null);
    setPublishError(null);
    setDeleteError(null);
    apiFetch<OfferDetailData>(`/offers/${offerId}`)
      .then((response) => {
        if (!cancelled) setDetail(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setDetailError(cause);
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [offerId]);

  const selectedIsDraft =
    detail !== null && detail.id === offerId && detail.status === "draft";

  useEffect(() => {
    if (selectedIsDraft) {
      setMatches(null);
      setMatchesError(null);
      setLoadingMatches(false);
      return;
    }
    let cancelled = false;
    setLoadingMatches(true);
    setMatchesError(null);
    setMatches(null);
    const parsedMinScore = minScoreText.trim() === "" ? null : Number(minScoreText);
    apiFetch<OfferMatchesResponse>(`/offers/${offerId}/matches`, {
      query: {
        limit: 20,
        offset: 0,
        ...(parsedMinScore !== null && !Number.isNaN(parsedMinScore)
          ? { min_score: parsedMinScore }
          : {}),
      },
    })
      .then((response) => {
        if (!cancelled) setMatches(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setMatchesError(cause);
      })
      .finally(() => {
        if (!cancelled) setLoadingMatches(false);
      });
    return () => {
      cancelled = true;
    };
  }, [offerId, minScoreText, selectedIsDraft, version]);

  async function handleEditOffer(payload: OfferFormSubmit) {
    setSavingEdit(true);
    setEditError(null);
    try {
      const updated = await apiFetch<OfferDetailData>(`/offers/${offerId}`, {
        method: "PATCH",
        json:
          payload.status === undefined
            ? { fields: payload.fields }
            : { fields: payload.fields, status: payload.status },
      });
      setDetail(updated);
      setEditingOffer(false);
      setVersion((value) => value + 1);
      onChanged();
    } catch (cause) {
      setEditError(cause);
    } finally {
      setSavingEdit(false);
    }
  }

  async function handlePublishOffer() {
    if (publishing) return;
    setPublishing(true);
    setPublishError(null);
    try {
      const updated = await apiFetch<OfferDetailData>(`/offers/${offerId}`, {
        method: "PATCH",
        json: { status: "published" },
      });
      setDetail(updated);
      setVersion((value) => value + 1);
      onChanged();
    } catch (cause) {
      setPublishError(cause);
    } finally {
      setPublishing(false);
    }
  }

  async function handleDeleteOffer() {
    if (deleting) return;
    const label = detail?.title ? `${detail.title} (${offerId})` : offerId;
    if (
      !window.confirm(
        `Supprimer l'offre ${label} ? Ses exigences, ses vecteurs et ses liens vers les compétences sont supprimés avec elle.`,
      )
    ) {
      return;
    }
    setDeleting(true);
    setDeleteError(null);
    try {
      await apiFetch<null>(`/offers/${offerId}`, { method: "DELETE" });
      onDeleted();
    } catch (cause) {
      setDeleteError(cause);
      setDeleting(false);
    }
  }

  return (
    <div className="stack">
      <section className="sheet">
        <div className="sheet-head">
          <h2 className="break-all">{detail?.title ?? "Offre"}</h2>
          {detail === null ? null : <StatusBadge status={detail.status} />}
          {loadingDetail ? <Spinner label="Chargement…" /> : null}
          <div className="actions">
            {detail === null ? null : (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setEditingOffer((value) => !value);
                  setEditError(null);
                }}
              >
                {editingOffer ? "Fermer l'éditeur" : "Modifier"}
              </button>
            )}
            {detail !== null && detail.status === "draft" && !editingOffer ? (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => {
                  void handlePublishOffer();
                }}
                disabled={publishing}
              >
                {publishing ? "Publication…" : "Publier"}
              </button>
            ) : null}
            <button
              type="button"
              className="btn btn-danger btn-sm"
              onClick={() => {
                void handleDeleteOffer();
              }}
              disabled={deleting}
              title="DELETE /offers/{id} : retire l'offre, ses exigences et vecteurs, et ses liens de compétences."
            >
              {deleting ? "Suppression…" : "Supprimer"}
            </button>
            <button type="button" className="btn btn-sm" onClick={onClose}>
              Fermer
            </button>
          </div>
          {detail === null ? null : (
            <div className="sub">
              {[detail.company, detail.contract, detail.location]
                .filter((value) => value !== null && value !== "")
                .join(", ") || "—"}
            </div>
          )}
        </div>
        <div className="sheet-body">
          <ErrorBox error={detailError} title="GET /offers/{id}" />
          <ErrorBox error={deleteError} title="DELETE /offers/{id}" />
          <ErrorBox error={publishError} title="PATCH /offers/{id}" />

          {detail !== null && editingOffer ? (
            <div className="rounded border border-rule bg-paper p-3">
              <p className="note mb-2">
                Enregistrer les champs structurés normalise l'offre côté serveur
                et marque son parser comme manual.
              </p>
              <OfferForm
                mode="edit"
                initial={detail}
                submitting={savingEdit}
                error={editError}
                onSubmit={handleEditOffer}
                onCancel={() => {
                  setEditingOffer(false);
                  setEditError(null);
                }}
              />
            </div>
          ) : null}

          {detail === null ? null : <OfferSections detail={detail} />}
        </div>
      </section>

      <section className="sheet">
        <div className="sheet-head">
          <h2>Candidats classés</h2>
          {loadingMatches ? <Spinner label="Évaluation…" /> : null}
          <label className="flex items-center gap-2 text-xs text-muted">
            Score minimum
            <input
              type="number"
              min={0}
              max={100}
              value={minScoreText}
              onChange={(event) => setMinScoreText(event.target.value)}
              placeholder="tous"
              className="input w-20"
            />
          </label>
          {matches === null ? null : (
            <span className="num text-xs text-muted">
              {matches.profiles_scored} profils évalués, scoring{" "}
              {matches.scoring_version}
            </span>
          )}
          {matches !== null && !matches.semantic_available ? (
            <span
              className="badge border-review bg-review-wash text-review"
              title="Le scoring 2.0 exige les vecteurs bge-m3 à jour sur l'offre et sur chaque candidat de la réponse ; sinon toute la réponse retombe en matching-1.1 plutôt que de mélanger deux scores."
            >
              Sémantique désactivée : {matches.semantic_status}. Lancer python -m
              app.cli embed (ajouter --offers pour les offres).
            </span>
          ) : null}
        </div>
        <div className="sheet-body">
          <ErrorBox error={matchesError} title="GET /offers/{id}/matches" />
          {matches?.offer_needs_review === true ? (
            <p className="rounded border border-review bg-review-wash px-2 py-1 text-xs text-review">
              Cette offre est marquée « À vérifier » : les scores sont provisoires
              tant que l'analyse n'a pas été revue.
            </p>
          ) : null}
          {matches !== null && matches.matches.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="ledger">
                <thead>
                  <tr>
                    <th>Score</th>
                    <th>Candidat</th>
                    <th>Compétences</th>
                    <th>Langues, expérience, formation</th>
                  </tr>
                </thead>
                <tbody>
                  {matches.matches.map((match) => (
                    <tr key={match.parse_id}>
                      <td>
                        <VerdictSpine score={match.score} breakdown={match.breakdown} />
                      </td>
                      <td>
                        <div className="name">{text(match.full_name)}</div>
                        <div className="text-xs text-muted">
                          {text(match.city)}
                          {match.country_iso ? ` (${match.country_iso})` : ""}
                        </div>
                      </td>
                      <td>
                        <MatchEvidence breakdown={match.breakdown} />
                      </td>
                      <td>
                        <MatchFit breakdown={match.breakdown} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : loadingMatches ? null : (
            <p className="text-sm text-muted">
              {selectedIsDraft
                ? "Cette offre est un brouillon. Publiez-la pour évaluer les candidats."
                : "Aucun candidat à évaluer pour l'instant."}
            </p>
          )}
          {matches === null || matches.unscored_unknown_skills.length === 0 ? null : (
            <p className="text-xs text-muted">
              Non évaluées (absentes du dictionnaire de compétences) :{" "}
              {matches.unscored_unknown_skills.join(", ")}
            </p>
          )}
        </div>
      </section>

      {detail === null ? null : (
        <section className="sheet">
          <div className="sheet-body">
            <TechnicalDetails>
              <Field label="id" value={<span className="mono break-all">{detail.id}</span>} />
              <Field label="stable_id" value={<span className="mono break-all">{detail.stable_id}</span>} />
              <Field label="text_hash" value={<span className="mono break-all">{detail.text_hash}</span>} />
              <Field label="parser_name" value={text(detail.parser_name)} />
              <Field label="parser_version" value={text(detail.parser_version)} />
              <Field label="schema_version" value={text(detail.schema_version)} />
              <Field label="created_at" value={text(detail.created_at)} />
              <Field label="source" value={text(detail.offer.source)} />
              {detail.duplicate === undefined ? null : (
                <Field label="duplicate (create)" value={String(detail.duplicate)} />
              )}
              {detail.meta.model ? <Field label="model" value={detail.meta.model} /> : null}
              {detail.meta.prompt_version ? (
                <Field label="prompt_version" value={detail.meta.prompt_version} />
              ) : null}
              <Field label="needs_review" value={<StringList items={detail.meta.needs_review} />} />
              <Field label="warnings" value={<StringList items={detail.meta.warnings} />} />
              <Field label="sections_found" value={<StringList items={detail.meta.sections_found} />} />
              {detail.meta.source_by_field === undefined ? null : (
                <Field
                  label="source_by_field"
                  value={<JsonTree value={detail.meta.source_by_field} />}
                />
              )}
              <details className="tech" open>
                <summary>Offre analysée (JSON)</summary>
                <JsonTree value={detail.offer} />
              </details>
              <details className="tech">
                <summary>Meta (JSON)</summary>
                <JsonTree value={detail.meta} />
              </details>
              <details className="tech">
                <summary>Texte stocké (normalisé, PII masquée)</summary>
                <pre className="mt-2 whitespace-pre-wrap break-words rounded border border-rule bg-paper p-2 text-xs">
                  {detail.raw_text}
                </pre>
              </details>
              <p className="note">Créée le {date(detail.created_at)}.</p>
            </TechnicalDetails>
          </div>
        </section>
      )}
    </div>
  );
}
