import type { OfferMatchBreakdown } from "../types";

/** Strength label shared by offer → candidates and profile → offers. */
export function verdictLabel(score: number): string {
  if (score >= 75) return "Fort";
  if (score >= 60) return "Bon";
  if (score >= 45) return "Moyen";
  return "Faible";
}

function share(matched: number, total: number): number | null {
  return total === 0 ? null : matched / total;
}

interface Component {
  label: string;
  value: number | null;
  tone?: "required";
}

/**
 * A score the recruiter can read at a glance: the number plus one bar per
 * scoring component. Required skills is the only bar that turns red when
 * uncovered, because it carries the most weight in the score.
 */
export function VerdictSpine({
  score,
  breakdown,
}: {
  score: number;
  breakdown: OfferMatchBreakdown;
}) {
  const requiredTotal =
    breakdown.required_matched.length + breakdown.required_missing.length;
  const preferredTotal =
    breakdown.preferred_matched.length + breakdown.preferred_missing.length;
  const requiredLanguages = breakdown.languages.filter(
    (item) => item.requirement === "required",
  );
  const languagesMet = requiredLanguages.filter((item) => item.met === true).length;

  const components: Component[] = [
    {
      label: `Requis ${breakdown.required_matched.length}/${requiredTotal}`,
      value: share(breakdown.required_matched.length, requiredTotal),
      tone: "required",
    },
    {
      label: `Appréciés ${breakdown.preferred_matched.length}/${preferredTotal}`,
      value: share(breakdown.preferred_matched.length, preferredTotal),
    },
    {
      label: `Langues ${languagesMet}/${requiredLanguages.length}`,
      value: share(languagesMet, requiredLanguages.length),
    },
    {
      label: `Expérience ${breakdown.experience.candidate_years} ans`,
      value:
        breakdown.experience.met === null ? null : breakdown.experience.met ? 1 : 0,
    },
    {
      label: `Formation ${breakdown.education.candidate_level ?? "non renseignée"}`,
      value: breakdown.education.met === null ? null : breakdown.education.met ? 1 : 0,
    },
    {
      label: `Sémantique ${
        breakdown.semantic_score === null
          ? "indisponible"
          : `${Math.round(breakdown.semantic_score * 100)} %`
      }`,
      value: breakdown.semantic_score,
    },
  ];

  return (
    <div
      className="spine"
      role="img"
      aria-label={`Score ${score} sur 100, ${verdictLabel(score)}. ${components
        .map((component) => component.label)
        .join(", ")}`}
    >
      <span className="spine-score">{score}</span>
      <span className="spine-bars" aria-hidden="true">
        {components.map((component) => (
          <span
            key={component.label}
            className="spine-bar"
            data-tone={component.value === null ? "na" : component.tone}
          >
            <i style={{ width: `${Math.round((component.value ?? 0) * 100)}%` }} />
          </span>
        ))}
      </span>
      <span className="spine-verdict">{verdictLabel(score)}</span>
    </div>
  );
}
