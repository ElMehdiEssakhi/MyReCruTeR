import { useState } from "react";
import { API_BASE } from "./api";
import { Banner } from "./components/Banner";
import { Tabs, type TabItem } from "./components/Tabs";
import { DocumentDetailTab } from "./tabs/DocumentDetailTab";
import { DocumentsTab } from "./tabs/DocumentsTab";
import { OffersTab } from "./tabs/OffersTab";
import { ProfileDetailTab } from "./tabs/ProfileDetailTab";
import { ProfilesTab } from "./tabs/ProfilesTab";
import { UploadTab } from "./tabs/UploadTab";
import type { ProfileItem } from "./types";

const TABS: readonly TabItem[] = [
  { id: "upload", label: "1. Upload" },
  { id: "documents", label: "2. Documents" },
  { id: "detail", label: "3. Document detail" },
  { id: "profiles", label: "4. Profiles" },
  { id: "profile", label: "5. Profile detail" },
  { id: "offers", label: "6. Offers" },
  {
    id: "search",
    label: "7. Search — not implemented",
    disabled: true,
    title:
      "Offer search (GET/POST /search) and the shortlist/reject feedback endpoint do not exist in the backend",
  },
];

export default function App() {
  const [tab, setTab] = useState("upload");
  const [documentId, setDocumentId] = useState<string | null>(null);
  const [profile, setProfile] = useState<ProfileItem | null>(null);

  function openDocument(id: string) {
    setDocumentId(id);
    setTab("detail");
  }

  function openProfile(item: ProfileItem) {
    setProfile(item);
    setTab("profile");
  }

  function documentDeleted() {
    setDocumentId(null);
    // The Documents tab remounts, so its list refetches without the row.
    setTab("documents");
  }

  return (
    <div className="min-h-screen">
      <Banner />
      <header className="flex flex-wrap items-baseline gap-3 border-b border-gray-300 px-3 py-2">
        <h1 className="text-lg font-bold">CV ATS test UI</h1>
        <span className="font-mono text-xs text-gray-600">{API_BASE}</span>
      </header>

      <Tabs items={TABS} active={tab} onSelect={setTab} />

      <main className="p-3">
        {tab === "upload" ? <UploadTab onOpen={openDocument} /> : null}
        {tab === "documents" ? <DocumentsTab onOpen={openDocument} /> : null}
        {tab === "detail" ? (
          <DocumentDetailTab
            documentId={documentId}
            onOpen={openDocument}
            onDeleted={documentDeleted}
          />
        ) : null}
        {tab === "profiles" ? <ProfilesTab onOpen={openProfile} /> : null}
        {tab === "profile" ? (
          <ProfileDetailTab profile={profile} onOpenDocument={openDocument} />
        ) : null}
        {tab === "offers" ? <OffersTab /> : null}
      </main>

      <footer className="border-t border-gray-300 px-3 py-2 text-xs text-gray-600">
        A disabled tab means the endpoint is absent from{" "}
        <code>{API_BASE}/openapi.json</code>. Missing today: the offer matcher{" "}
        <code>GET/POST /search</code>, the shortlist/reject feedback endpoint,{" "}
        <code>GET /profiles/&#123;id&#125;</code> and an endpoint for the raw
        extracted text. No sorting or scoring is done in the browser.
      </footer>
    </div>
  );
}
