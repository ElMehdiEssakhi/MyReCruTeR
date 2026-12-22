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
    <div className="field">
      <span>{label}</span>
      <span>{shown}</span>
    </div>
  );
}
