import type { OfferMatchBreakdown } from "../types";
import { Chips } from "./Chips";
import { text } from "./Field";

/** Required/preferred skill evidence for one match. */
export function MatchEvidence({ breakdown }: { breakdown: OfferMatchBreakdown }) {
  const viaText = [
    ...breakdown.required_matched_via_text,
    ...breakdown.preferred_matched_via_text,
  ];
  return (
    <div className="flex flex-col gap-1">
      {breakdown.required_matched.length === 0 ? null : (
        <div className="flex flex-wrap items-center gap-1">
          <span className="text-xs text-muted">Requis</span>
          <Chips items={breakdown.required_matched} tone="ok" />
        </div>
      )}
      {breakdown.required_missing.length === 0 ? null : (
        <div className="flex flex-wrap items-center gap-1">
          <span className="text-xs text-muted">Manque</span>
          <Chips items={breakdown.required_missing} tone="miss" />
        </div>
      )}
      {breakdown.preferred_matched.length === 0 ? null : (
        <div className="flex flex-wrap items-center gap-1">
          <span className="text-xs text-muted">Appréciés</span>
          <Chips items={breakdown.preferred_matched} />
        </div>
      )}
      {viaText.length === 0 ? null : (
        <p className="text-xs text-muted">
          Repéré dans le texte du CV : {viaText.join(", ")}
        </p>
      )}
      {breakdown.unknown_hints.length === 0 ? null : (
        <p className="text-xs text-muted">
          Possible :{" "}
          {breakdown.unknown_hints
            .map((hint) => `${hint.candidate_raw} (${hint.unknown})`)
            .join(", ")}
        </p>
      )}
    </div>
  );
}

/** Languages, experience, education and semantic summary for one match. */
export function MatchFit({ breakdown }: { breakdown: OfferMatchBreakdown }) {
  const languages = breakdown.languages
    .filter((item) => item.requirement === "required")
    .map(
      (item) =>
        `${item.language}${item.candidate_level ? ` ${item.candidate_level}` : ""}${
          item.level_required ? ` (min. ${item.level_required})` : ""
        } ${item.met ? "✓" : "✗"}`,
    )
    .join(", ");
  const experience = breakdown.experience;
  const education = breakdown.education;
  return (
    <div className="flex flex-col gap-1 text-xs">
      <div>
        <span className="text-muted">Langues </span>
        {languages || "—"}
      </div>
      <div>
        <span className="text-muted">Expérience </span>
        {experience.candidate_years} ans
        {experience.offer_min_years === null
          ? ""
          : ` (min. ${experience.offer_min_years} ans)`}
        {experience.met === null ? "" : experience.met ? " ✓" : " ✗"}
      </div>
      <div>
        <span className="text-muted">Formation </span>
        {text(education.candidate_level) === "—"
          ? "non renseignée"
          : text(education.candidate_level)}
        {education.offer_min === null ? "" : ` (min. ${education.offer_min})`}
        {education.met === null ? "" : education.met ? " ✓" : " ✗"}
      </div>
      <div className="text-muted">
        Sémantique{" "}
        {breakdown.semantic_score === null
          ? "indisponible (repli matching-1.1)"
          : `${Math.round(breakdown.semantic_score * 100)} % (${breakdown.semantic.filter((item) => item.evidenced).length}/${breakdown.semantic.length} preuves)`}
      </div>
    </div>
  );
}
