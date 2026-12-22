const DOMAIN_LABELS: Record<string, string> = {
  tech: "Tech",
  finance: "Finance",
  hr: "RH",
  sales_marketing: "Ventes & marketing",
  logistics: "Logistique",
  engineering: "Ingénierie",
  other: "Autre",
};

/**
 * CV domain classification from the backend (`field`, `field_score`).
 * Null means the classifier was unavailable or off; raw keys stay in the title.
 */
export function DomainBadge({
  field,
  score,
}: {
  field: string | null;
  score: number | null;
}) {
  const classified = field !== null && field !== "";
  const label = classified ? (DOMAIN_LABELS[field] ?? field) : "Non classé";
  const percent =
    score === null ? null : `${Math.round(score * 100)} %`;
  const raw = `field: ${classified ? field : "null"}, field_score: ${
    score === null ? "null" : score
  }`;

  return (
    <span
      className={`badge ${
        classified
          ? "border-petrol bg-petrol-wash text-petrol"
          : "border-rule bg-paper text-muted"
      }`}
      title={raw}
    >
      {label}
      {percent === null ? null : <span className="num"> · {percent}</span>}
    </span>
  );
}
