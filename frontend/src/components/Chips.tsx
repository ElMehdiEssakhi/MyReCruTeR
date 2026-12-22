export function Chips({
  items,
  tone = "plain",
  empty = "—",
}: {
  items: readonly string[];
  tone?: "plain" | "ok" | "miss";
  empty?: string;
}) {
  if (items.length === 0) return <span className="text-muted">{empty}</span>;
  const cls =
    tone === "ok" ? "chip chip-ok" : tone === "miss" ? "chip chip-miss" : "chip";
  return (
    <span className="flex flex-wrap gap-1">
      {items.map((item) => (
        <span key={item} className={cls}>
          {item}
        </span>
      ))}
    </span>
  );
}
