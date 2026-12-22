export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-xs text-muted">
      <span
        aria-hidden="true"
        className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-ink border-t-transparent"
      />
      {label === undefined ? null : <span>{label}</span>}
    </span>
  );
}
