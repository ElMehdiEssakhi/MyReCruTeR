import type { ProfileOfferMatchesResponse } from "../types";
import { ErrorBox } from "./ErrorBox";
import { text } from "./Field";
import {
  FitBreakdown,
  RequiredSkillsBreakdown,
  scoreLabel,
} from "./MatchBreakdown";
import { Spinner } from "./Spinner";

/**
 * Ranked profile -> offers list, shared by the Profiles row expansion and
 * the Profile detail tab. Endpoint: GET /profiles/{parse_id}/matches.
 */
export function ProfileOfferMatches({
  data,
  loading,
  error,
  emptyMessage = "No offers stored yet.",
}: {
  data: ProfileOfferMatchesResponse | null;
  loading: boolean;
  error: unknown;
  emptyMessage?: string;
}) {
  return (
    <div className="space-y-2">
      <ErrorBox error={error} title="GET /profiles/{id}/matches" />
      {loading ? <Spinner label="GET /profiles/{id}/matches" /> : null}
      {data === null ? null : (
        <>
          <div className="flex flex-wrap items-center gap-2 text-xs text-gray-600">
            <span>
              {data.offers_scored} offers scored · scoring{" "}
              {data.scoring_version}
            </span>
            {data.semantic_available ? null : (
              <span
                className="border border-amber-600 bg-amber-100 px-2 py-0.5 text-amber-900"
                title="matching-2.0 needs current bge-m3 vectors on this profile and on every offer in the response; the whole response falls back to matching-1.1 rather than mixing scores."
              >
                semantic off: {data.semantic_status}
                {data.semantic_blocker_offer_id === null
                  ? ""
                  : ` (offer ${data.semantic_blocker_offer_id.slice(0, 8)})`}
              </span>
            )}
          </div>
          {data.matches.length === 0 ? (
            <p className="text-sm text-gray-600">{emptyMessage}</p>
          ) : (
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr className="bg-gray-100 text-left">
                  <th className="border border-gray-300 px-2 py-1">#</th>
                  <th className="border border-gray-300 px-2 py-1">Offer</th>
                  <th className="border border-gray-300 px-2 py-1">Score</th>
                  <th className="border border-gray-300 px-2 py-1">
                    Required skills
                  </th>
                  <th className="border border-gray-300 px-2 py-1">
                    Languages / exp / edu
                  </th>
                </tr>
              </thead>
              <tbody>
                {data.matches.map((match, index) => (
                  <tr key={match.offer_id} className="align-top">
                    <td className="border border-gray-300 px-2 py-1">
                      {index + 1}
                    </td>
                    <td className="border border-gray-300 px-2 py-1">
                      <div>{text(match.title)}</div>
                      <div className="text-xs text-gray-600">
                        {text(match.company)}
                        {match.contract ? ` · ${match.contract}` : ""}
                        {match.location ? ` · ${match.location}` : ""}
                      </div>
                      {match.needs_review ? (
                        <div className="mt-1 inline-block border border-amber-600 bg-amber-100 px-1 text-xs">
                          needs_review
                        </div>
                      ) : null}
                      <div className="break-all font-mono text-xs text-gray-500">
                        {match.offer_id}
                      </div>
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-bold">
                      {match.score}
                      {scoreLabel(match.score)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 text-xs">
                      <RequiredSkillsBreakdown breakdown={match.breakdown} />
                    </td>
                    <td className="border border-gray-300 px-2 py-1 text-xs">
                      <FitBreakdown breakdown={match.breakdown} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </div>
  );
}
