import { useState } from "react";
import { API_BASE } from "./api";
import { Banner } from "./components/Banner";
import { Tabs, type TabItem } from "./components/Tabs";
import { DocumentDetailTab } from "./tabs/DocumentDetailTab";
import { DocumentsTab } from "./tabs/DocumentsTab";
import { UploadTab } from "./tabs/UploadTab";

const TABS: readonly TabItem[] = [
  { id: "upload", label: "1. Upload" },
  { id: "documents", label: "2. Documents" },
  { id: "detail", label: "3. Document detail" },
  {
    id: "profiles",
    label: "4. Profiles — not implemented",
    disabled: true,
    title: "GET /profiles and GET /profiles/{id} do not exist in the backend",
  },
  {
    id: "search",
    label: "6. Search — not implemented",
    disabled: true,
    title: "GET /search and the feedback endpoint do not exist in the backend",
  },
];

export default function App() {
  const [tab, setTab] = useState("upload");
  const [documentId, setDocumentId] = useState<string | null>(null);

  function openDocument(id: string) {
    setDocumentId(id);
    setTab("detail");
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
        {tab === "detail" ? <DocumentDetailTab documentId={documentId} /> : null}
      </main>

      <footer className="border-t border-gray-300 px-3 py-2 text-xs text-gray-600">
        Disabled tabs mean the endpoint is absent from{" "}
        <code>{API_BASE}/openapi.json</code>. Missing today:{" "}
        <code>GET /profiles</code>, <code>GET /profiles/&#123;id&#125;</code>,{" "}
        <code>GET /search</code>, the feedback endpoint and{" "}
        <code>GET /documents/&#123;id&#125;/duplicates</code>. No sorting or
        scoring is done in the browser.
      </footer>
    </div>
  );
}
