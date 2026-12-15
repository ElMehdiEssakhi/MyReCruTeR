import { useEffect, useState, type ChangeEvent } from "react";
import { apiFetch } from "../api";
import type {
  OfferDetail,
  OfferListResponse,
  OfferMatchesResponse,
} from "../types";
import { Elapsed } from "../components/Elapsed";
import { ErrorBox } from "../components/ErrorBox";
import { Field, text } from "../components/Field";
import { JsonTree } from "../components/JsonTree";
import { Spinner } from "../components/Spinner";

type SendState = "queued" | "sending" | "done" | "error";

interface OfferSendItem {
  key: string;
  /** File name, or "(pasted text)" for the textarea path. */
  label: string;
  state: SendState;
  startedAt: number | null;
  endedAt: number | null;
  offer: OfferDetail | null;
  error: unknown;
}

function StringList({ items }: { items: string[] | undefined }) {
  if (items === undefined || items.length === 0) {
    return <span className="text-gray-500">—</span>;
  }
  return (
    <ul className="list-disc pl-4">
      {items.map((item, index) => (
        <li key={`${index}-${item}`} className="break-all font-mono text-xs">
          {item}
        </li>
      ))}
    </ul>
  );
}

export function OffersTab() {
  const [items, setItems] = useState<OfferSendItem[]>([]);
  const [pasteText, setPasteText] = useState("");
  const [sendingPaste, setSendingPaste] = useState(false);

  const [limit, setLimit] = useState(25);
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<OfferListResponse | null>(null);
  const [listError, setListError] = useState<unknown>(null);
  const [loadingList, setLoadingList] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<OfferDetail | null>(null);
  const [detailError, setDetailError] = useState<unknown>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const [matches, setMatches] = useState<OfferMatchesResponse | null>(null);
  const [matchesError, setMatchesError] = useState<unknown>(null);
  const [loadingMatches, setLoadingMatches] = useState(false);
  const [minScoreText, setMinScoreText] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<unknown>(null);

  useEffect(() => {
    let cancelled = false;
    setLoadingList(true);
    setListError(null);
    apiFetch<OfferListResponse>("/offers", { query: { limit, offset } })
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
  }, [limit, offset, refreshKey]);

  useEffect(() => {
    if (selectedId === null) {
      setDetail(null);
      setDetailError(null);
      return;
    }
    let cancelled = false;
    setLoadingDetail(true);
    setDetailError(null);
    setDetail(null);
    apiFetch<OfferDetail>(`/offers/${selectedId}`)
      .then((response) => {
        if (!cancelled) setDetail(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setDetailError(cause);
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  useEffect(() => {
    if (selectedId === null) {
      setMatches(null);
      setMatchesError(null);
      return;
    }
    let cancelled = false;
    setLoadingMatches(true);
    setMatchesError(null);
    setMatches(null);
    const parsedMinScore =
      minScoreText.trim() === "" ? null : Number(minScoreText);
    apiFetch<OfferMatchesResponse>(`/offers/${selectedId}/matches`, {
      query: {
        limit: 20,
        offset: 0,
        ...(parsedMinScore !== null && !Number.isNaN(parsedMinScore)
          ? { min_score: parsedMinScore }
          : {}),
      },
    })
      .then((response) => {
        if (!cancelled) setMatches(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setMatchesError(cause);
      })
      .finally(() => {
        if (!cancelled) setLoadingMatches(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, minScoreText]);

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
      setSelectedId(offer.id);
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
    // Files are read in the browser as UTF-8 text.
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
      label: "(pasted text)",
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

  const total = data?.total ?? 0;
  const shownFrom = data === null || data.items.length === 0 ? 0 : data.offset + 1;
  const shownTo = data === null ? 0 : data.offset + data.items.length;

  async function handleDeleteOffer() {
    if (selectedId === null || deleting) return;
    const label = detail?.title ? `${detail.title} (${selectedId})` : selectedId;
    if (
      !window.confirm(
        `Delete offer ${label}? Its requirement units, vectors and skill links are deleted with it.`,
      )
    ) {
      return;
    }
    setDeleting(true);
    setDeleteError(null);
    try {
      await apiFetch<null>(`/offers/${selectedId}`, { method: "DELETE" });
      setSelectedId(null);
      setDetail(null);
      setMatches(null);
      setMatchesError(null);
      setRefreshKey((value) => value + 1);
    } catch (error) {
      setDeleteError(error);
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div className="space-y-4">
      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">Upload offer (.txt)</h2>
        <input
          type="file"
          multiple
          accept=".txt,text/plain"
          onChange={(event) => {
            void handleFiles(event);
          }}
          className="text-sm"
        />
        <p className="mt-2 text-xs text-gray-700">
          Each <code>.txt</code> file is read in the browser (UTF-8) and sent as
          its own <code>POST /offers</code> with body{" "}
          <code>{"{\"text\": ...}"}</code>. The backend parses it with the
          configured offer parser (deterministic regex, or the hybrid
          LLM extraction plus deterministic validation) and stores it in the
          <code>offers</code> table; reposting the same ad returns the
          existing row with{" "}
          <code>duplicate: true</code>. Sample ads live in the repo at{" "}
          <code>embedding/data/ads/synthetic/synth_*.txt</code>.
        </p>

        <label className="mt-3 flex flex-col gap-1 text-sm">
          <span className="text-xs text-gray-600">or paste ad text</span>
          <textarea
            value={pasteText}
            onChange={(event) => setPasteText(event.target.value)}
            rows={6}
            className="border border-gray-400 px-1 py-0.5 font-mono text-xs"
            placeholder="Paste a job ad here…"
          />
        </label>
        <button
          type="button"
          onClick={() => {
            void handlePaste();
          }}
          disabled={pasteText.trim() === "" || sendingPaste}
          className="mt-2 border border-gray-600 bg-gray-100 px-2 py-0.5 text-sm hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
        >
          {sendingPaste ? "sending…" : "Send pasted text"}
        </button>
      </section>

      {items.length === 0 ? (
        <p className="text-sm text-gray-600">No offers sent in this session yet.</p>
      ) : (
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr className="bg-gray-100 text-left">
              <th className="border border-gray-300 px-2 py-1">File / text</th>
              <th className="border border-gray-300 px-2 py-1">State</th>
              <th className="border border-gray-300 px-2 py-1">Offer</th>
              <th className="border border-gray-300 px-2 py-1">Title</th>
            </tr>
          </thead>
          <tbody>
            {items.map((item) => (
              <tr key={item.key} className="align-top">
                <td className="border border-gray-300 px-2 py-1 break-all">
                  {item.label}
                </td>
                <td className="border border-gray-300 px-2 py-1">
                  {item.state === "queued" ? (
                    <span>queued</span>
                  ) : item.state === "sending" ? (
                    <span className="flex items-center gap-2">
                      <Spinner label="POST /offers" />
                      <Elapsed since={item.startedAt} until={item.endedAt} />
                    </span>
                  ) : item.state === "done" ? (
                    <span className="text-green-800">done</span>
                  ) : (
                    <span className="text-red-800">request failed</span>
                  )}
                  {item.offer?.duplicate === true ? (
                    <div className="mt-1 border border-amber-600 bg-amber-100 px-1 text-xs">
                      duplicate of an existing offer
                    </div>
                  ) : null}
                  <ErrorBox error={item.error} title="send" />
                </td>
                <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                  {item.offer === null ? (
                    "—"
                  ) : (
                    <>
                      <div className="break-all">{item.offer.id}</div>
                      <div className="break-all text-gray-600">
                        {item.offer.stable_id}
                      </div>
                      <button
                        type="button"
                        onClick={() => setSelectedId(item.offer?.id ?? null)}
                        className="mt-1 border border-gray-500 bg-gray-100 px-1 hover:bg-white"
                      >
                        open
                      </button>
                    </>
                  )}
                </td>
                <td className="border border-gray-300 px-2 py-1">
                  {text(item.offer?.title)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <section className="space-y-3">
        <h2 className="text-base font-bold">Stored offers</h2>
        <section className="flex flex-wrap items-end gap-3 border border-gray-400 p-3 text-sm">
          <label className="flex flex-col gap-1">
            <span className="text-xs text-gray-600">limit</span>
            <select
              value={limit}
              onChange={(event) => {
                setLimit(Number(event.target.value));
                setOffset(0);
              }}
              className="border border-gray-400 px-1 py-0.5"
            >
              {[10, 25, 50, 100].map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={offset === 0 || loadingList}
              onClick={() => setOffset(Math.max(0, offset - limit))}
              className="border border-gray-500 bg-gray-100 px-2 py-0.5 disabled:cursor-not-allowed disabled:opacity-50"
            >
              prev
            </button>
            <span className="font-mono text-xs">
              offset {offset} · showing {shownFrom}–{shownTo} of {total}
            </span>
            <button
              type="button"
              disabled={loadingList || offset + limit >= total}
              onClick={() => setOffset(offset + limit)}
              className="border border-gray-500 bg-gray-100 px-2 py-0.5 disabled:cursor-not-allowed disabled:opacity-50"
            >
              next
            </button>
          </div>
          {loadingList ? <Spinner label="GET /offers" /> : null}
        </section>

        <ErrorBox error={listError} />

        {data === null ? null : data.items.length === 0 ? (
          <p className="text-sm text-gray-600">No offers stored yet.</p>
        ) : (
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="bg-gray-100 text-left">
                <th className="border border-gray-300 px-2 py-1">title</th>
                <th className="border border-gray-300 px-2 py-1">company</th>
                <th className="border border-gray-300 px-2 py-1">contract</th>
                <th className="border border-gray-300 px-2 py-1">years</th>
                <th className="border border-gray-300 px-2 py-1">created_at</th>
                <th className="border border-gray-300 px-2 py-1">id</th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((offer) => (
                <tr
                  key={offer.id}
                  onClick={() => setSelectedId(offer.id)}
                  className={`cursor-pointer align-top hover:bg-yellow-50 ${
                    offer.id === selectedId ? "bg-yellow-100" : ""
                  }`}
                >
                  <td className="border border-gray-300 px-2 py-1 break-all">
                    {text(offer.title)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 break-all">
                    {text(offer.company)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1">
                    {text(offer.contract)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(offer.min_years)}–{text(offer.max_years)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(offer.created_at)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    <span title={offer.id}>{offer.id.slice(0, 8)}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {selectedId === null ? (
        <p className="text-sm text-gray-600">
          No offer selected. Send one above or click a row in Stored offers.
        </p>
      ) : (
        <section className="space-y-4">
          <div className="border border-gray-400 p-3">
            <div className="mb-2 flex flex-wrap items-center gap-3">
              <h2 className="text-base font-bold">Offer detail (from database)</h2>
              <span className="font-mono text-xs">{selectedId}</span>
              {loadingDetail ? <Spinner label="GET /offers/{id}" /> : null}
              <button
                type="button"
                onClick={() => {
                  void handleDeleteOffer();
                }}
                disabled={deleting}
                title="DELETE /offers/{id}: removes the offer, its requirement units and vectors, and its skill links."
                className="ml-auto border border-red-700 bg-red-50 px-2 py-0.5 text-xs text-red-800 hover:bg-red-100 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {deleting ? "deleting…" : "delete offer"}
              </button>
            </div>
            <ErrorBox error={detailError} title="GET /offers/{id}" />
            <ErrorBox error={deleteError} title="DELETE /offers/{id}" />
            {detail === null ? null : (
              <>
                <Field label="id" value={text(detail.id)} />
                <Field label="stable_id" value={text(detail.stable_id)} />
                <Field label="text_hash" value={text(detail.text_hash)} />
                <Field label="title" value={text(detail.title)} />
                <Field label="company" value={text(detail.company)} />
                <Field label="contract" value={text(detail.contract)} />
                <Field
                  label="contract_terms"
                  value={text(
                    detail.offer.contract_terms?.length
                      ? detail.offer.contract_terms.join(" / ")
                      : detail.contract,
                  )}
                />
                <Field label="location" value={text(detail.location)} />
                <Field label="remote" value={text(detail.offer.remote)} />
                <Field label="seniority" value={text(detail.offer.seniority)} />
                <Field
                  label="seniority_inferred"
                  value={text(detail.offer.seniority_inferred)}
                />
                <Field label="salary" value={text(detail.offer.salary)} />
                <Field label="min_years" value={text(detail.min_years)} />
                <Field label="max_years" value={text(detail.max_years)} />
                <Field
                  label="education_level_min"
                  value={text(detail.education_level_min)}
                />
                <Field
                  label="education_level_max"
                  value={text(detail.education_level_max)}
                />
                <Field label="parser_name" value={text(detail.parser_name)} />
                <Field label="parser_version" value={text(detail.parser_version)} />
                <Field label="created_at" value={text(detail.created_at)} />
                {detail.duplicate === undefined ? null : (
                  <Field label="duplicate (create)" value={String(detail.duplicate)} />
                )}

                <h3 className="mt-3 mb-1 text-sm font-bold">Skills</h3>
                <Field
                  label="required_skills"
                  value={<StringList items={detail.offer.required_skills} />}
                />
                <Field
                  label="preferred_skills"
                  value={<StringList items={detail.offer.preferred_skills} />}
                />
                <Field
                  label="other_skills"
                  value={<StringList items={detail.offer.other_skills} />}
                />
                <Field
                  label="unknown_skills"
                  value={<StringList items={detail.offer.unknown_skills} />}
                />
                <Field
                  label="languages"
                  value={
                    <StringList
                      items={detail.offer.languages.map(
                        (language) =>
                          `${language.language} — ${language.level || "—"} (${language.level_source || "—"}) · ${language.requirement}`,
                      )}
                    />
                  }
                />

                <h3 className="mt-3 mb-1 text-sm font-bold">Content</h3>
                <Field label="description" value={text(detail.offer.description)} />
                <Field
                  label="responsibilities"
                  value={<StringList items={detail.offer.responsibilities} />}
                />
                <Field
                  label="benefits"
                  value={<StringList items={detail.offer.benefits} />}
                />

                <h3 className="mt-3 mb-1 text-sm font-bold">Parse meta</h3>
                {detail.meta.model ? (
                  <Field label="model" value={detail.meta.model} />
                ) : null}
                {detail.meta.prompt_version ? (
                  <Field label="prompt_version" value={detail.meta.prompt_version} />
                ) : null}
                <Field
                  label="needs_review"
                  value={<StringList items={detail.meta.needs_review} />}
                />
                <Field
                  label="warnings"
                  value={<StringList items={detail.meta.warnings} />}
                />
                <Field
                  label="sections_found"
                  value={<StringList items={detail.meta.sections_found} />}
                />
                {detail.meta.source_by_field === undefined ? null : (
                  <Field
                    label="source_by_field"
                    value={<JsonTree value={detail.meta.source_by_field} />}
                  />
                )}
              </>
            )}
          </div>

          <div className="border border-gray-400 p-3">
            <div className="mb-2 flex flex-wrap items-center gap-3">
              <h2 className="text-base font-bold">Candidate matches</h2>
              {loadingMatches ? <Spinner label="GET /offers/{id}/matches" /> : null}
              {matches === null ? null : (
                <>
                  <span className="text-xs text-gray-600">
                    {matches.profiles_scored} profiles scored · scoring{" "}
                    {matches.scoring_version}
                  </span>
                  {matches.semantic_available ? null : (
                    <span
                      className="border border-amber-600 bg-amber-100 px-2 py-0.5 text-xs text-amber-900"
                      title="matching-2.0 needs current bge-m3 vectors on the offer and on every candidate in this response; the whole response falls back to matching-1.1 rather than mixing scores."
                    >
                      semantic off: {matches.semantic_status} ·{" "}
                      <code>python -m app.cli embed</code> (add{" "}
                      <code>--offers</code> for offer units)
                    </span>
                  )}
                </>
              )}
              <label className="flex items-center gap-1 text-xs text-gray-600">
                min score
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={minScoreText}
                  onChange={(event) => setMinScoreText(event.target.value)}
                  placeholder="any"
                  className="w-16 border border-gray-400 px-1 py-0.5 text-xs"
                />
              </label>
            </div>
            <ErrorBox error={matchesError} title="GET /offers/{id}/matches" />
            {matches?.offer_needs_review ? (
              <p className="mb-2 border border-amber-600 bg-amber-100 px-2 py-1 text-xs">
                This offer is flagged needs_review — scores are provisional
                until the parse is reviewed.
              </p>
            ) : null}
            {matches === null || matches.matches.length === 0 ? (
              <p className="text-sm text-gray-600">
                {loadingMatches ? "Scoring candidates…" : "No candidate profiles to score yet."}
              </p>
            ) : (
              <table className="w-full border-collapse text-sm">
                <thead>
                  <tr className="bg-gray-100 text-left">
                    <th className="border border-gray-300 px-2 py-1">#</th>
                    <th className="border border-gray-300 px-2 py-1">Candidate</th>
                    <th className="border border-gray-300 px-2 py-1">Score</th>
                    <th className="border border-gray-300 px-2 py-1">Required skills</th>
                    <th className="border border-gray-300 px-2 py-1">Languages / exp / edu</th>
                  </tr>
                </thead>
                <tbody>
                  {matches.matches.map((match, index) => {
                    const { breakdown } = match;
                    const languageSummary = breakdown.languages
                      .filter((item) => item.requirement === "required")
                      .map(
                        (item) =>
                          `${item.language}${item.candidate_level ? ` ${item.candidate_level}` : ""}${
                            item.level_required ? ` (needs ${item.level_required})` : ""
                          } ${item.met ? "✓" : "✗"}`,
                      )
                      .join(" · ");
                    return (
                      <tr key={match.parse_id} className="align-top">
                        <td className="border border-gray-300 px-2 py-1">{index + 1}</td>
                        <td className="border border-gray-300 px-2 py-1">
                          <div>{text(match.full_name)}</div>
                          <div className="text-xs text-gray-600">
                            {text(match.city)}
                            {match.country_iso ? ` (${match.country_iso})` : ""}
                          </div>
                        </td>
                        <td className="border border-gray-300 px-2 py-1 font-bold">
                          {match.score}
                          {match.score >= 75
                            ? " Strong"
                            : match.score >= 60
                              ? " Good"
                              : match.score >= 45
                                ? " Fair"
                                : ""}
                        </td>
                        <td className="border border-gray-300 px-2 py-1 text-xs">
                          <div>
                            matched:{" "}
                            {breakdown.required_matched.length === 0
                              ? "—"
                              : breakdown.required_matched.join(", ")}
                          </div>
                          {breakdown.required_missing.length === 0 ? null : (
                            <div className="text-red-800">
                              missing: {breakdown.required_missing.join(", ")}
                            </div>
                          )}
                          {breakdown.preferred_matched.length === 0 ? null : (
                            <div className="text-gray-600">
                              preferred: {breakdown.preferred_matched.join(", ")}
                            </div>
                          )}
                          {breakdown.required_matched_via_text.length === 0 &&
                          breakdown.preferred_matched_via_text.length === 0
                            ? null
                            : (
                              <div className="text-gray-600">
                                via CV text:{" "}
                                {[
                                  ...breakdown.required_matched_via_text,
                                  ...breakdown.preferred_matched_via_text,
                                ].join(", ")}
                              </div>
                            )}
                          {breakdown.unknown_hints.length === 0 ? null : (
                            <div className="text-gray-600">
                              possible:{" "}
                              {breakdown.unknown_hints
                                .map(
                                  (hint) =>
                                    `${hint.candidate_raw} (? ${hint.unknown})`,
                                )
                                .join("; ")}
                            </div>
                          )}
                        </td>
                        <td className="border border-gray-300 px-2 py-1 text-xs">
                          <div>{languageSummary || "—"}</div>
                          <div>
                            {breakdown.experience.candidate_years}y experience
                            {breakdown.experience.offer_min_years
                              ? ` (min ${breakdown.experience.offer_min_years}y)`
                              : ""}{" "}
                            {breakdown.experience.met === null
                              ? ""
                              : breakdown.experience.met
                                ? "✓"
                                : "✗"}
                          </div>
                          <div>
                            {text(breakdown.education.candidate_level) || "no degree recorded"}
                            {breakdown.education.offer_min
                              ? ` (min ${breakdown.education.offer_min})`
                              : ""}{" "}
                            {breakdown.education.met === null
                              ? ""
                              : breakdown.education.met
                                ? "✓"
                                : "✗"}
                          </div>
                          <div className="text-gray-600">
                            semantic{" "}
                            {breakdown.semantic_score === null
                              ? "off (matching-1.1 fallback)"
                              : `${Math.round(breakdown.semantic_score * 100)}% (${
                                  breakdown.semantic.filter(
                                    (item) => item.evidenced,
                                  ).length
                                }/${breakdown.semantic.length} evidenced)`}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
            {matches === null || matches.unscored_unknown_skills.length === 0 ? null : (
              <p className="mt-2 text-xs text-gray-600">
                Unscored (not in the skill dictionary):{" "}
                {matches.unscored_unknown_skills.join(", ")}
              </p>
            )}
          </div>

          {detail === null ? null : (
            <>
              <details open className="border border-gray-400 p-3">
                <summary className="cursor-pointer text-base font-bold">
                  Parsed offer (JSON, as stored)
                </summary>
                <div className="mt-2">
                  <JsonTree value={detail.offer} />
                </div>
              </details>

              <details className="border border-gray-400 p-3">
                <summary className="cursor-pointer text-base font-bold">
                  Meta (JSON)
                </summary>
                <div className="mt-2">
                  <JsonTree value={detail.meta} />
                </div>
              </details>

              <details className="border border-gray-400 p-3">
                <summary className="cursor-pointer text-base font-bold">
                  Raw stored text (normalized, PII-redacted)
                </summary>
                <pre className="mt-2 whitespace-pre-wrap break-words border border-gray-300 bg-gray-50 p-2 font-mono text-xs">
                  {detail.raw_text}
                </pre>
              </details>
            </>
          )}
        </section>
      )}
    </div>
  );
}
