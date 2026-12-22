import type { ReactNode } from "react";

/**
 * Everything the RH view keeps but does not lead with: endpoint names, raw
 * JSON, parser knobs, request timings. Nothing is hidden, only folded.
 */
export function TechnicalDetails({
  children,
  summary = "Détails techniques",
}: {
  children: ReactNode;
  summary?: string;
}) {
  return (
    <details className="tech">
      <summary>{summary}</summary>
      <div className="stack">{children}</div>
    </details>
  );
}
