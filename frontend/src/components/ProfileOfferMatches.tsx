import type { ProfileOfferMatchesResponse } from "../types";
import { ErrorBox } from "./ErrorBox";
import { text } from "./Field";
import { MatchEvidence, MatchFit } from "./MatchBreakdown";
import { Spinner } from "./Spinner";
import { VerdictSpine } from "./VerdictSpine";

/**
 * Ranked profile -> offers list, used by the candidate dossier.
 * Endpoint: GET /profiles/{parse_id}/matches.
 */
export function ProfileOfferMatches({
  data,
  loading,
  error,
  emptyMessage = "Aucune offre enregistrée pour l'instant.",
}: {
  data: ProfileOfferMatchesResponse | null;
  loading: boolean;
  error: unknown;
  emptyMessage?: string;
}) {
  return (
    <div className="stack">
      <ErrorBox error={error} title="GET /profiles/{id}/matches" />
      {loading ? <Spinner label="Calcul des correspondances…" /> : null}
      {data === null ? null : (
        <>
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
            <span className="num">
              {data.offers_scored} offres évaluées, scoring {data.scoring_version}
            </span>
            {data.semantic_available ? null : (
              <span
                className="badge border-review bg-review-wash text-review"
                title="Le scoring 2.0 exige les vecteurs bge-m3 à jour sur ce profil et sur toutes les offres de la réponse ; sinon toute la réponse retombe en matching-1.1 plutôt que de mélanger deux scores."
              >
                Sémantique désactivée : {data.semantic_status}
                {data.semantic_blocker_offer_id === null
                  ? ""
                  : ` (offre ${data.semantic_blocker_offer_id.slice(0, 8)})`}
              </span>
            )}
          </div>
          {data.matches.length === 0 ? (
            <p className="text-sm text-muted">{emptyMessage}</p>
          ) : (
            <ol className="stack" style={{ gap: 10 }}>
              {data.matches.map((match) => (
                <li
                  key={match.offer_id}
                  className="rounded border border-rule bg-sheet p-3"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="name break-words">{text(match.title)}</div>
                      <div className="text-xs text-muted">
                        {[match.company, match.contract, match.location]
                          .filter((value) => value !== null && value !== "")
                          .join(", ") || "—"}
                      </div>
                      {match.needs_review ? (
                        <span className="badge mt-1 border-review bg-review-wash text-review">
                          À vérifier
                        </span>
                      ) : null}
                    </div>
                    <VerdictSpine score={match.score} breakdown={match.breakdown} />
                  </div>
                  <div className="mt-2 flex flex-col gap-2 border-t border-rule pt-2">
                    <MatchEvidence breakdown={match.breakdown} />
                    <MatchFit breakdown={match.breakdown} />
                  </div>
                </li>
              ))}
            </ol>
          )}
        </>
      )}
    </div>
  );
}
