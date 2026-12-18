const COLORS: Record<string, string> = {
  parsed: "border-green-700 bg-green-200 text-green-900",
  needs_review: "border-amber-700 bg-amber-200 text-amber-900",
  failed: "border-red-700 bg-red-200 text-red-900",
  new: "border-gray-500 bg-gray-200 text-gray-800",
  text_extracted: "border-blue-700 bg-blue-200 text-blue-900",
  draft: "border-amber-700 bg-amber-100 text-amber-900",
  published: "border-green-700 bg-green-100 text-green-900",
};

export function StatusBadge({ status }: { status: string | null | undefined }) {
  if (status === null || status === undefined || status === "") {
    return <span className="text-gray-500">—</span>;
  }
  return (
    <span
      className={`inline-block border px-1.5 py-0.5 font-mono text-xs ${
        COLORS[status] ?? "border-gray-400 bg-gray-100"
      }`}
    >
      {status}
    </span>
  );
}
