/** Shared list renderer: empty arrays and missing values stay visible. */
export function StringList({ items }: { items: string[] | null | undefined }) {
  if (items === null || items === undefined || items.length === 0) {
    return <span className="text-muted">—</span>;
  }
  return (
    <ul className="list-disc pl-4 text-[13px]">
      {items.map((item, index) => (
        <li key={`${index}-${item}`} className="break-words">
          {item}
        </li>
      ))}
    </ul>
  );
}
