/** "3 ans 2 mois" from a month count; empty ranges stay visible as "—". */
export function months(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  if (value <= 0) return "0 mois";
  const years = Math.floor(value / 12);
  const rest = value % 12;
  const parts: string[] = [];
  if (years > 0) parts.push(`${years} an${years > 1 ? "s" : ""}`);
  if (rest > 0) parts.push(`${rest} mois`);
  return parts.join(" ");
}

/** ISO timestamp or date → "12 mars 2024"; unparseable values print verbatim. */
export function date(value: string | null | undefined): string {
  if (value === null || value === undefined || value === "") return "—";
  const match = /^(\d{4})-(\d{2})(?:-(\d{2}))?/.exec(value);
  if (match === null) return value;
  const parsed = new Date(
    Number(match[1]),
    Number(match[2]) - 1,
    match[3] === undefined ? 1 : Number(match[3]),
  );
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleDateString("fr-FR", {
    day: match[3] === undefined ? undefined : "numeric",
    month: "short",
    year: "numeric",
  });
}

/** Start/end range from ISO dates, falling back to the parser's raw strings. */
export function range(
  startIso: string | null,
  endIso: string | null,
  start: string,
  end: string,
  current: boolean,
): string {
  const from = startIso === null ? start || "—" : date(startIso);
  const to = current ? "aujourd'hui" : endIso !== null ? date(endIso) : end;
  if (to === "") return from;
  return `${from} – ${to}`;
}
