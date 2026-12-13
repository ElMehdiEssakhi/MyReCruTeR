export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm">
      <span
        aria-hidden="true"
        className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-gray-600 border-t-transparent"
      />
      {label === undefined ? null : <span>{label}</span>}
    </span>
  );
}
