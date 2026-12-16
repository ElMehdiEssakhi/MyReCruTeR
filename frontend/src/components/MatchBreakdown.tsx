import type { OfferMatchBreakdown } from "../types";
import { text } from "./Field";

/** Strength label shared by offer -> candidates and profile -> offers. */
export function scoreLabel(score: number): string {
  return score >= 75
    ? " Strong"
    : score >= 60
      ? " Good"
      : score >= 45
        ? " Fair"
        : "";
}

/** Required/preferred skill coverage for one match (inner content of a cell). */
export function RequiredSkillsBreakdown({
  breakdown,
}: {
  breakdown: OfferMatchBreakdown;
}) {
  return (
    <>
      <div>
        matched:{" "}
        {breakdown.required_matched.length === 0
          ? "—"
          : breakdown.required_matched.join(", ")}
      </div>
      {breakdown.required_missing.length === 0 ? null : (
        <div className="text-red-800">
          missing: {breakdown.required_missing.join(", ")}
        </div>
      )}
      {breakdown.preferred_matched.length === 0 ? null : (
        <div className="text-gray-600">
          preferred: {breakdown.preferred_matched.join(", ")}
        </div>
      )}
      {breakdown.required_matched_via_text.length === 0 &&
      breakdown.preferred_matched_via_text.length === 0 ? null : (
        <div className="text-gray-600">
          via CV text:{" "}
          {[
            ...breakdown.required_matched_via_text,
            ...breakdown.preferred_matched_via_text,
          ].join(", ")}
        </div>
      )}
      {breakdown.unknown_hints.length === 0 ? null : (
        <div className="text-gray-600">
          possible:{" "}
          {breakdown.unknown_hints
            .map((hint) => `${hint.candidate_raw} (? ${hint.unknown})`)
            .join("; ")}
        </div>
      )}
    </>
  );
}

/** Languages, experience, education and semantic summary for one match. */
export function FitBreakdown({
  breakdown,
}: {
  breakdown: OfferMatchBreakdown;
}) {
  const languageSummary = breakdown.languages
    .filter((item) => item.requirement === "required")
    .map(
      (item) =>
        `${item.language}${item.candidate_level ? ` ${item.candidate_level}` : ""}${
          item.level_required ? ` (needs ${item.level_required})` : ""
        } ${item.met ? "✓" : "✗"}`,
    )
    .join(" · ");
  return (
    <>
      <div>{languageSummary || "—"}</div>
      <div>
        {breakdown.experience.candidate_years}y experience
        {breakdown.experience.offer_min_years
          ? ` (min ${breakdown.experience.offer_min_years}y)`
          : ""}{" "}
        {breakdown.experience.met === null
          ? ""
          : breakdown.experience.met
            ? "✓"
            : "✗"}
      </div>
      <div>
        {text(breakdown.education.candidate_level) || "no degree recorded"}
        {breakdown.education.offer_min
          ? ` (min ${breakdown.education.offer_min})`
          : ""}{" "}
        {breakdown.education.met === null
          ? ""
          : breakdown.education.met
            ? "✓"
            : "✗"}
      </div>
      <div className="text-gray-600">
        semantic{" "}
        {breakdown.semantic_score === null
          ? "off (matching-1.1 fallback)"
          : `${Math.round(breakdown.semantic_score * 100)}% (${
              breakdown.semantic.filter((item) => item.evidenced).length
            }/${breakdown.semantic.length} evidenced)`}
      </div>
    </>
  );
}
