const LABELS: Record<string, string> = {
  new: "Nouveau",
  text_extracted: "Texte extrait",
  parsed: "Analysé",
  needs_review: "À vérifier",
  failed: "Échec",
  draft: "Brouillon",
  published: "Publiée",
};

const COLORS: Record<string, string> = {
  parsed: "border-ok bg-ok-wash text-ok",
  published: "border-ok bg-ok-wash text-ok",
  needs_review: "border-review bg-review-wash text-review",
  draft: "border-review bg-review-wash text-review",
  failed: "border-fail bg-fail-wash text-fail",
  text_extracted: "border-petrol bg-petrol-wash text-petrol",
  new: "border-rule bg-paper text-muted",
};

export function statusLabel(status: string): string {
  return LABELS[status] ?? status;
}

export function StatusBadge({ status }: { status: string | null | undefined }) {
  if (status === null || status === undefined || status === "") {
    return <span className="text-muted">—</span>;
  }
  return (
    <span
      className={`badge ${COLORS[status] ?? "border-rule bg-paper text-muted"}`}
      title={status}
    >
      {LABELS[status] ?? status}
    </span>
  );
}
