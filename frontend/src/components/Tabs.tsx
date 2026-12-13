export interface TabItem {
  id: string;
  label: string;
  disabled?: boolean;
  title?: string;
}

interface TabsProps {
  items: readonly TabItem[];
  active: string;
  onSelect: (id: string) => void;
}

export function Tabs({ items, active, onSelect }: TabsProps) {
  return (
    <nav className="flex flex-wrap gap-1 border-b border-gray-400 bg-gray-100 px-2 pt-2">
      {items.map((item) => {
        const disabled = item.disabled === true;
        return (
          <button
            key={item.id}
            type="button"
            disabled={disabled}
            title={item.title}
            onClick={() => onSelect(item.id)}
            className={[
              "border border-b-0 px-3 py-1 text-sm",
              active === item.id ? "border-gray-400 bg-white font-bold" : "border-gray-300 bg-gray-200",
              disabled
                ? "cursor-not-allowed text-gray-400"
                : "cursor-pointer hover:bg-white",
            ].join(" ")}
          >
            {item.label}
          </button>
        );
      })}
    </nav>
  );
}
