function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function primitive(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return JSON.stringify(value);
  return String(value);
}

interface JsonTreeProps {
  value: unknown;
  name?: string;
  depth?: number;
}

/**
 * Collapsible JSON tree. Leaves print null as "—" so parsing gaps stay visible.
 * Arrays and objects show their size in the summary.
 */
export function JsonTree({ value, name, depth = 0 }: JsonTreeProps) {
  const label = name === undefined ? "" : `${name}: `;
  const indent = { marginLeft: `${depth * 12}px` } as const;

  if (Array.isArray(value)) {
    return (
      <details open={depth < 1} className="text-xs" style={indent}>
        <summary className="mono cursor-pointer text-muted">
          {label}[{value.length}]
        </summary>
        {value.length === 0 ? (
          <div className="mono text-muted">(tableau vide)</div>
        ) : (
          value.map((item, index) => (
            <JsonTree key={index} value={item} name={String(index)} depth={depth + 1} />
          ))
        )}
      </details>
    );
  }

  if (isRecord(value)) {
    const entries = Object.entries(value);
    return (
      <details open={depth < 1} className="text-xs" style={indent}>
        <summary className="mono cursor-pointer text-muted">
          {label}
          {"{"}
          {entries.length}
          {"}"}
        </summary>
        {entries.length === 0 ? (
          <div className="mono text-muted">(objet vide)</div>
        ) : (
          entries.map(([key, item]) => (
            <JsonTree key={key} value={item} name={key} depth={depth + 1} />
          ))
        )}
      </details>
    );
  }

  return (
    <div className="mono" style={indent}>
      <span className="text-muted">{label}</span>
      {primitive(value)}
    </div>
  );
}
