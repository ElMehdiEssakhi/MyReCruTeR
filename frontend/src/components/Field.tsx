import type { ReactNode } from "react";

/**
 * Parsing gaps stay visible: null, undefined and empty strings render as "—".
 * No field is silently dropped.
 */
export function text(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value === "" ? "—" : value;
  return String(value);
}

export function Field({ label, value }: { label: string; value: ReactNode }) {
  const shown =
    value === null || value === undefined || value === "" ? "—" : value;

  return (
    <div className="grid grid-cols-[14rem_1fr] gap-2 border-b border-gray-200 py-1 text-sm">
      <div className="text-gray-600">{label}</div>
      <div className="break-words">{shown}</div>
    </div>
  );
}
