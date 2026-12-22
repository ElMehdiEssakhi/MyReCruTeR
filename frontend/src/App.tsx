import { useEffect, useState } from "react";
import { apiFetch } from "./api";
import { Sidebar, type ApiState, type View } from "./components/Sidebar";
import type { ProfileItem } from "./types";
import { CandidatesView } from "./views/CandidatesView";
import { ImportView } from "./views/ImportView";
import { OffersView } from "./views/OffersView";

export default function App() {
  const [view, setView] = useState<View>("candidates");
  const [documentId, setDocumentId] = useState<string | null>(null);
  const [profile, setProfile] = useState<ProfileItem | null>(null);
  const [apiState, setApiState] = useState<ApiState>("unknown");

  useEffect(() => {
    let cancelled = false;
    apiFetch<unknown>("/meta/registries")
      .then(() => {
        if (!cancelled) setApiState("ok");
      })
      .catch(() => {
        if (!cancelled) setApiState("down");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function openDocument(id: string) {
    setDocumentId(id);
    setView("import");
  }

  // Esc closes the open dossier, unless the user is typing.
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (view === "import" && documentId !== null) setDocumentId(null);
      else if (view === "candidates" && profile !== null) setProfile(null);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [view, documentId, profile]);

  return (
    <div className="shell">
      <Sidebar view={view} onChange={setView} apiState={apiState} />
      <main className="workspace">
        {view === "candidates" ? (
          <CandidatesView
            selected={profile}
            onSelect={setProfile}
            onOpenDocument={openDocument}
          />
        ) : null}
        {view === "offers" ? <OffersView /> : null}
        {view === "import" ? (
          <ImportView
            documentId={documentId}
            onOpenDocument={setDocumentId}
            onCloseDocument={() => setDocumentId(null)}
          />
        ) : null}
      </main>
    </div>
  );
}
