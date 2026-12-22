import { API_BASE } from "../api";

export type View = "candidates" | "offers" | "import";
export type ApiState = "unknown" | "ok" | "down";

const VIEWS: readonly { id: View; label: string }[] = [
  { id: "candidates", label: "Candidats" },
  { id: "offers", label: "Offres" },
  { id: "import", label: "Importer" },
];

export function Sidebar({
  view,
  onChange,
  apiState,
}: {
  view: View;
  onChange: (view: View) => void;
  apiState: ApiState;
}) {
  return (
    <aside className="rail">
      <div className="rail-brand">
        Recrutement
        <small>Outil interne</small>
      </div>

      <nav className="rail-nav" aria-label="Sections">
        {VIEWS.map((item) => (
          <button
            key={item.id}
            type="button"
            className="rail-link"
            aria-current={view === item.id ? "page" : undefined}
            onClick={() => onChange(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>

      <div className="rail-foot">
        <p>Données réelles — usage interne uniquement.</p>
        <p>
          <span className="dot" data-state={apiState} /> API{" "}
          {API_BASE.replace(/^https?:\/\//, "")} ·{" "}
          {apiState === "ok"
            ? "connectée"
            : apiState === "down"
              ? "injoignable"
              : "vérification…"}
        </p>
        <details>
          <summary>Ce que l'API n'expose pas</summary>
          <p>
            Recherche d'offres (GET/POST /search), retour de shortlist/rejet,
            GET /profiles/&#123;id&#125;, texte extrait brut. Un onglet désactivé
            dans l'ancienne interface signalait un endpoint absent.
          </p>
        </details>
      </div>
    </aside>
  );
}
