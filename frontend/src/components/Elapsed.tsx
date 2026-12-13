import { useEffect, useState } from "react";

interface ElapsedProps {
  /** epoch ms when the operation started; null renders nothing */
  since: number | null;
  /** epoch ms when it finished; while unset the component ticks every second */
  until?: number | null;
}

export function Elapsed({ since, until }: ElapsedProps) {
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (since === null || (until !== null && until !== undefined)) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [since, until]);

  if (since === null) return null;

  const end = until ?? now;
  const seconds = Math.max(0, Math.floor((end - since) / 1000));
  return <span className="font-mono text-xs text-gray-700">{seconds}s</span>;
}
