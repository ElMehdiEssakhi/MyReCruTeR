import { useEffect, useState, type ChangeEvent } from "react";
import { apiFetch } from "../api";
import type { OfferDetail, OfferListResponse, OfferStatus } from "../types";
import { Elapsed } from "../components/Elapsed";
import { ErrorBox } from "../components/ErrorBox";
import { text } from "../components/Field";
import { OfferAgentPanel } from "../components/OfferAgentPanel";
import { OfferForm, type OfferFormSubmit } from "../components/OfferForm";
import { Spinner } from "../components/Spinner";
import { StatusBadge } from "../components/StatusBadge";
import { OfferDetail as OfferDetailPane } from "./OfferDetail";

type SendState = "queued" | "sending" | "done" | "error";

interface OfferSendItem {
  key: string;
  /** File name, or "(texte collé)" for the textarea path. */
  label: string;
  state: SendState;
  startedAt: number | null;
  endedAt: number | null;
  offer: OfferDetail | null;
  error: unknown;
}

interface CreationPanelProps {
  items: OfferSendItem[];
  pasteText: string;
  setPasteText: (value: string) => void;
  sendingPaste: boolean;
  onFiles: (event: ChangeEvent<HTMLInputElement>) => void;
  onPaste: () => void;
  onOpen: (offerId: string) => void;
  creatingOffer: boolean;
  createError: unknown;
  createKey: number;
  onCreate: (payload: OfferFormSubmit) => Promise<void>;
  onAgentSaved: () => void;
}

function CreationPanel({
  items,
  pasteText,
  setPasteText,
  sendingPaste,
  onFiles,
  onPaste,
  onOpen,
  creatingOffer,
  createError,
  createKey,
  onCreate,
  onAgentSaved,
}: CreationPanelProps) {
  return (
    <section className="sheet">
      <div className="sheet-head">
        <h2>Créer une offre</h2>
        <div className="sub">
          Trois façons d'ajouter une annonce. Les brouillons sont exclus du
          matching jusqu'à leur publication.
        </div>
      </div>
      <div className="sheet-body">
        <details className="tech" open>
          <summary>Rédiger avec l'agent</summary>
          <OfferAgentPanel onSaved={onAgentSaved} />
        </details>

        <details className="tech">
          <summary>Coller une annonce ou charger un fichier .txt</summary>
          <div className="stack">
            <label>
              <span className="label">Fichiers .txt (lus en UTF-8 dans le navigateur)</span>
              <input
                type="file"
                multiple
                accept=".txt,text/plain"
                onChange={onFiles}
                className="block text-sm"
              />
            </label>
            <label>
              <span className="label">Ou coller le texte de l'annonce</span>
              <textarea
                className="textarea"
                rows={6}
                value={pasteText}
                onChange={(event) => setPasteText(event.target.value)}
                placeholder="Collez l'annonce ici…"
              />
            </label>
            <div>
              <button
                type="button"
                className="btn btn-primary"
                onClick={onPaste}
                disabled={pasteText.trim() === "" || sendingPaste}
              >
                {sendingPaste ? "Envoi…" : "Analyser le texte"}
              </button>
            </div>
            <p className="note">
              Chaque envoi est un POST /offers avec un corps {"{"}"text": ...{"}"} .
              Renvoyer la même annonce retourne l'offre existante (doublon).
            </p>
          </div>
        </details>

        <details className="tech">
          <summary>Saisir les champs manuellement</summary>
          <p className="note mb-3">
            Les champs sont normalisés côté serveur : compétences résolues contre
            le dictionnaire, compétences inconnues gardées pour revue, contrat,
            télétravail et diplôme canonicalisés.
          </p>
          <OfferForm
            key={createKey}
            mode="create"
            submitting={creatingOffer}
            error={createError}
            onSubmit={onCreate}
          />
        </details>

        {items.length === 0 ? null : (
          <section>
            <h3 className="section-title mb-2">Envois de cette session</h3>
            <div className="overflow-x-auto rounded border border-rule">
              <table className="ledger">
                <thead>
                  <tr>
                    <th>Source</th>
                    <th>État</th>
                    <th>Offre</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((item) => {
                    const offer = item.offer;
                    return (
                      <tr key={item.key}>
                        <td className="break-all">{item.label}</td>
                        <td>
                          {item.state === "queued" ? (
                            <span className="text-muted">En attente</span>
                          ) : item.state === "sending" ? (
                            <span className="flex items-center gap-2">
                              <Spinner label="Envoi…" />
                              <Elapsed since={item.startedAt} until={item.endedAt} />
                            </span>
                          ) : item.state === "done" ? (
                            <span className="text-ok">Envoyée</span>
                          ) : (
                            <span className="text-fail">Échec de l'envoi</span>
                          )}
                          {offer?.duplicate === true ? (
                            <div className="mt-1">
                              <span className="badge border-review bg-review-wash text-review">
                                Doublon d'une offre existante
                              </span>
                            </div>
                          ) : null}
                          <ErrorBox error={item.error} title="envoi" />
                        </td>
                        <td>
                          {offer === null ? (
                            "—"
                          ) : (
                            <>
                              <div className="text-[13px]">{text(offer.title)}</div>
                              <button
                                type="button"
                                className="btn btn-sm mt-1"
                                onClick={() => onOpen(offer.id)}
                              >
                                Ouvrir
                              </button>
                            </>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </section>
  );
}

export function OffersView() {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [items, setItems] = useState<OfferSendItem[]>([]);
  const [pasteText, setPasteText] = useState("");
  const [sendingPaste, setSendingPaste] = useState(false);

  const [limit, setLimit] = useState(25);
  const [offset, setOffset] = useState(0);
  const [statusFilter, setStatusFilter] = useState<"all" | OfferStatus>("all");
  const [data, setData] = useState<OfferListResponse | null>(null);
  const [listError, setListError] = useState<unknown>(null);
  const [loadingList, setLoadingList] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  const [creatingOffer, setCreatingOffer] = useState(false);
  const [createError, setCreateError] = useState<unknown>(null);
  const [createKey, setCreateKey] = useState(0);

  useEffect(() => {
    if (selectedId === null) return;
    function onKey(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      setSelectedId(null);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedId]);

  useEffect(() => {
    let cancelled = false;
    setLoadingList(true);
    setListError(null);
    apiFetch<OfferListResponse>("/offers", {
      query: {
        limit,
        offset,
        status: statusFilter === "all" ? undefined : statusFilter,
      },
    })
      .then((response) => {
        if (!cancelled) setData(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) {
          setData(null);
          setListError(cause);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingList(false);
      });
    return () => {
      cancelled = true;
    };
  }, [limit, offset, statusFilter, refreshKey]);

  function patch(key: string, changes: Partial<OfferSendItem>) {
    setItems((previous) =>
      previous.map((item) => (item.key === key ? { ...item, ...changes } : item)),
    );
  }

  async function send(item: OfferSendItem, textContent: string): Promise<boolean> {
    const startedAt = Date.now();
    patch(item.key, { state: "sending", startedAt, error: null });
    try {
      const offer = await apiFetch<OfferDetail>("/offers", {
        method: "POST",
        json: { text: textContent },
      });
      patch(item.key, { state: "done", offer, endedAt: Date.now(), error: null });
      setRefreshKey((value) => value + 1);
      return true;
    } catch (error) {
      patch(item.key, { state: "error", error, endedAt: Date.now() });
      return false;
    }
  }

  async function handleFiles(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    event.target.value = "";
    if (files.length === 0) return;

    const stamp = Date.now();
    const created: OfferSendItem[] = files.map((file, index) => ({
      key: `${stamp}-${index}-${file.name}`,
      label: file.name,
      state: "queued",
      startedAt: null,
      endedAt: null,
      offer: null,
      error: null,
    }));

    setItems((previous) => [...previous, ...created]);
    // One POST /offers per file: the route accepts one {"text": ...} body.
    for (const [index, file] of files.entries()) {
      const textContent = await file.text();
      await send(created[index], textContent);
    }
  }

  async function handlePaste() {
    if (pasteText.trim() === "" || sendingPaste) return;
    setSendingPaste(true);
    const item: OfferSendItem = {
      key: `${Date.now()}-paste`,
      label: "(texte collé)",
      state: "queued",
      startedAt: null,
      endedAt: null,
      offer: null,
      error: null,
    };
    setItems((previous) => [...previous, item]);
    const ok = await send(item, pasteText);
    if (ok) setPasteText("");
    setSendingPaste(false);
  }

  async function handleCreateOffer(payload: OfferFormSubmit) {
    setCreatingOffer(true);
    setCreateError(null);
    try {
      const offer = await apiFetch<OfferDetail>("/offers", {
        method: "POST",
        json:
          payload.status === undefined
            ? { fields: payload.fields }
            : { fields: payload.fields, status: payload.status },
      });
      setSelectedId(offer.id);
      setCreateKey((value) => value + 1);
      setRefreshKey((value) => value + 1);
    } catch (error) {
      setCreateError(error);
    } finally {
      setCreatingOffer(false);
    }
  }

  const total = data?.total ?? 0;
  const shownFrom = data === null || data.items.length === 0 ? 0 : data.offset + 1;
  const shownTo = data === null ? 0 : data.offset + data.items.length;

  return (
    <div className="stack">
      <header className="view-head">
        <h1>Offres</h1>
        <p>
          Annonces analysées et enregistrées. Sélectionnez une offre pour voir
          les candidats classés.
        </p>
      </header>

      <div className="split-wide">
        <div className="stack">
          <div className="flex flex-wrap items-end gap-2">
            <label className="w-32">
              <span className="label">Statut</span>
              <select
                className="select"
                value={statusFilter}
                onChange={(event) => {
                  setStatusFilter(event.target.value as "all" | OfferStatus);
                  setOffset(0);
                }}
              >
                <option value="all">Toutes</option>
                <option value="draft">Brouillon</option>
                <option value="published">Publiée</option>
              </select>
            </label>
            <label className="w-24">
              <span className="label">Par page</span>
              <select
                className="select"
                value={limit}
                onChange={(event) => {
                  setLimit(Number(event.target.value));
                  setOffset(0);
                }}
              >
                {[10, 25, 50, 100].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              className="btn btn-sm"
              disabled={offset === 0 || loadingList}
              onClick={() => setOffset(Math.max(0, offset - limit))}
            >
              Précédent
            </button>
            <span className="num text-xs text-muted">
              {shownFrom}–{shownTo} sur {total}
            </span>
            <button
              type="button"
              className="btn btn-sm"
              disabled={loadingList || offset + limit >= total}
              onClick={() => setOffset(offset + limit)}
            >
              Suivant
            </button>
            {loadingList ? <Spinner label="Chargement…" /> : null}
          </div>

          <ErrorBox error={listError} />

          {data === null ? null : data.items.length === 0 ? (
            <p className="text-sm text-muted">Aucune offre enregistrée pour l'instant.</p>
          ) : (
            <div className="overflow-x-auto rounded border border-rule bg-sheet">
              <table className="ledger">
                <thead>
                  <tr>
                    <th>Offre</th>
                    <th>Statut</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((offer) => (
                    <tr
                      key={offer.id}
                      data-clickable="true"
                      aria-selected={offer.id === selectedId}
                      tabIndex={0}
                      onClick={() => setSelectedId(offer.id)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          setSelectedId(offer.id);
                        }
                      }}
                    >
                      <td>
                        <div className="name break-words">{text(offer.title)}</div>
                        <div className="text-xs text-muted">
                          {[offer.company, offer.contract, offer.location]
                            .filter((value) => value !== null && value !== "")
                            .join(", ") || "—"}
                        </div>
                        <div className="num text-xs text-muted">
                          {offer.min_years ?? "?"} à {offer.max_years ?? "?"} ans
                          d'expérience
                        </div>
                      </td>
                      <td>
                        <StatusBadge status={offer.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="stack">
          {selectedId === null ? (
            <CreationPanel
              items={items}
              pasteText={pasteText}
              setPasteText={setPasteText}
              sendingPaste={sendingPaste}
              onFiles={(event) => {
                void handleFiles(event);
              }}
              onPaste={() => {
                void handlePaste();
              }}
              onOpen={setSelectedId}
              creatingOffer={creatingOffer}
              createError={createError}
              createKey={createKey}
              onCreate={handleCreateOffer}
              onAgentSaved={() => setRefreshKey((value) => value + 1)}
            />
          ) : (
            <OfferDetailPane
              offerId={selectedId}
              onClose={() => setSelectedId(null)}
              onDeleted={() => {
                setSelectedId(null);
                setRefreshKey((value) => value + 1);
              }}
              onChanged={() => setRefreshKey((value) => value + 1)}
            />
          )}
        </div>
      </div>
    </div>
  );
}
