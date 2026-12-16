import { Fragment, useEffect, useState } from "react";
import { apiFetch } from "../api";
import type {
  ProfileItem,
  ProfileListResponse,
  ProfileOfferMatchesResponse,
} from "../types";
import { CEFR_LEVELS, DEGREE_LEVELS, EXPERIENCE_KINDS } from "../types";
import { ErrorBox } from "../components/ErrorBox";
import { ProfileOfferMatches } from "../components/ProfileOfferMatches";
import { Spinner } from "../components/Spinner";
import { text } from "../components/Field";

interface DraftFilters {
  country: string;
  city: string;
  minExpMonths: string;
  kind: string;
  skills: string;
  skillsMode: "any" | "all";
  degreeLevel: string;
  language: string;
  minCefr: string;
  q: string;
}

const EMPTY_FILTERS: DraftFilters = {
  country: "",
  city: "",
  minExpMonths: "",
  kind: "",
  skills: "",
  skillsMode: "any",
  degreeLevel: "",
  language: "",
  minCefr: "",
  q: "",
};

function splitSkills(raw: string): string[] {
  return raw
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item !== "");
}

function languageSummary(list: ProfileItem["languages"]): string {
  if (list.length === 0) return "—";
  return list
    .map((item) => {
      const iso = item.lang_iso ?? "—";
      return item.cefr === null || item.cefr === "" ? iso : `${iso} ${item.cefr}`;
    })
    .join(" · ");
}

function months(profile: ProfileItem): string {
  const part = (value: number | null) => (value === null ? "—" : String(value));
  return `${part(profile.exp_months_total)} / ${part(
    profile.exp_months_internship,
  )} / ${part(profile.exp_months_fulltime)}`;
}

const FILTER_INPUT =
  "border border-gray-400 px-1 py-0.5 text-sm";
const FILTER_LABEL = "flex flex-col gap-1 text-xs text-gray-600";

export function ProfilesTab({
  onOpen,
}: {
  onOpen: (profile: ProfileItem) => void;
}) {
  const [draft, setDraft] = useState<DraftFilters>(EMPTY_FILTERS);
  const [applied, setApplied] = useState<DraftFilters>(EMPTY_FILTERS);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [data, setData] = useState<ProfileListResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);

  const [expandedParseId, setExpandedParseId] = useState<string | null>(null);
  const [recommendations, setRecommendations] =
    useState<ProfileOfferMatchesResponse | null>(null);
  const [recommendationsError, setRecommendationsError] = useState<unknown>(null);
  const [loadingRecommendations, setLoadingRecommendations] = useState(false);

  useEffect(() => {
    setExpandedParseId(null);
  }, [applied, page, pageSize]);

  useEffect(() => {
    if (expandedParseId === null) {
      setRecommendations(null);
      setRecommendationsError(null);
      return;
    }
    let cancelled = false;
    setLoadingRecommendations(true);
    setRecommendationsError(null);
    setRecommendations(null);
    apiFetch<ProfileOfferMatchesResponse>(
      `/profiles/${expandedParseId}/matches`,
      { query: { limit: 3, offset: 0 } },
    )
      .then((response) => {
        if (!cancelled) setRecommendations(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setRecommendationsError(cause);
      })
      .finally(() => {
        if (!cancelled) setLoadingRecommendations(false);
      });
    return () => {
      cancelled = true;
    };
  }, [expandedParseId]);

  useEffect(() => {
    let cancelled = false;
    const skills = splitSkills(applied.skills);
    const minExp =
      applied.minExpMonths.trim() === "" ? undefined : Number(applied.minExpMonths);

    setLoading(true);
    setError(null);
    apiFetch<ProfileListResponse>("/profiles", {
      query: {
        country: applied.country.trim() === "" ? undefined : applied.country.trim(),
        city: applied.city.trim() === "" ? undefined : applied.city.trim(),
        min_exp_months:
          minExp === undefined || !Number.isFinite(minExp) ? undefined : minExp,
        kind: applied.kind === "" ? undefined : applied.kind,
        skills: skills.length === 0 ? undefined : skills,
        skills_mode: skills.length === 0 ? undefined : applied.skillsMode,
        degree_level: applied.degreeLevel === "" ? undefined : applied.degreeLevel,
        language:
          applied.language.trim() === "" ? undefined : applied.language.trim(),
        min_cefr: applied.minCefr === "" ? undefined : applied.minCefr,
        q: applied.q.trim() === "" ? undefined : applied.q.trim(),
        page,
        page_size: pageSize,
      },
    })
      .then((response) => {
        if (!cancelled) setData(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) {
          setData(null);
          setError(cause);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [applied, page, pageSize]);

  function submit() {
    setPage(1);
    setApplied({ ...draft });
  }

  function reset() {
    setDraft(EMPTY_FILTERS);
    setPage(1);
    setApplied({ ...EMPTY_FILTERS });
  }

  const total = data?.total ?? 0;
  const rows = data?.items.length ?? 0;
  const lastPage = data === null ? 1 : Math.max(1, Math.ceil(total / data.page_size));

  return (
    <div className="space-y-3">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
        className="border border-gray-400 p-3"
      >
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <label className={FILTER_LABEL}>
            country
            <input
              value={draft.country}
              onChange={(event) => setDraft({ ...draft, country: event.target.value })}
              placeholder="Morocco or MA"
              className={FILTER_INPUT}
            />
          </label>
          <label className={FILTER_LABEL}>
            city
            <input
              value={draft.city}
              onChange={(event) => setDraft({ ...draft, city: event.target.value })}
              placeholder="casablanca"
              className={FILTER_INPUT}
            />
          </label>
          <label className={FILTER_LABEL}>
            min_exp_months
            <input
              value={draft.minExpMonths}
              onChange={(event) =>
                setDraft({ ...draft, minExpMonths: event.target.value })
              }
              inputMode="numeric"
              placeholder="12"
              className={FILTER_INPUT}
            />
          </label>
          <label className={FILTER_LABEL}>
            kind
            <select
              value={draft.kind}
              onChange={(event) => setDraft({ ...draft, kind: event.target.value })}
              className={FILTER_INPUT}
            >
              <option value="">(any)</option>
              {EXPERIENCE_KINDS.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
          <label className={FILTER_LABEL}>
            skills (comma separated, repeated param)
            <input
              value={draft.skills}
              onChange={(event) => setDraft({ ...draft, skills: event.target.value })}
              placeholder="Docker, Python"
              className={FILTER_INPUT}
            />
          </label>
          <label className={FILTER_LABEL}>
            skills_mode
            <select
              value={draft.skillsMode}
              onChange={(event) =>
                setDraft({
                  ...draft,
                  skillsMode: event.target.value === "all" ? "all" : "any",
                })
              }
              className={FILTER_INPUT}
            >
              <option value="any">any</option>
              <option value="all">all</option>
            </select>
          </label>
          <label className={FILTER_LABEL}>
            degree_level
            <select
              value={draft.degreeLevel}
              onChange={(event) =>
                setDraft({ ...draft, degreeLevel: event.target.value })
              }
              className={FILTER_INPUT}
            >
              <option value="">(any)</option>
              {DEGREE_LEVELS.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
          <label className={FILTER_LABEL}>
            language
            <input
              value={draft.language}
              onChange={(event) => setDraft({ ...draft, language: event.target.value })}
              placeholder="french"
              className={FILTER_INPUT}
            />
          </label>
          <label className={FILTER_LABEL}>
            min_cefr
            <select
              value={draft.minCefr}
              onChange={(event) => setDraft({ ...draft, minCefr: event.target.value })}
              className={FILTER_INPUT}
            >
              <option value="">(any)</option>
              {CEFR_LEVELS.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
          <label className={FILTER_LABEL}>
            q (free text, reorders only)
            <input
              value={draft.q}
              onChange={(event) => setDraft({ ...draft, q: event.target.value })}
              maxLength={500}
              className={FILTER_INPUT}
            />
          </label>
          <label className={FILTER_LABEL}>
            page_size
            <select
              value={pageSize}
              onChange={(event) => {
                setPageSize(Number(event.target.value));
                setPage(1);
              }}
              className={FILTER_INPUT}
            >
              {[10, 20, 50, 100].map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button
            type="submit"
            className="border border-gray-600 bg-gray-100 px-3 py-0.5 text-sm hover:bg-white"
          >
            search profiles
          </button>
          <button
            type="button"
            onClick={reset}
            className="border border-gray-500 bg-gray-100 px-2 py-0.5 text-sm hover:bg-white"
          >
            reset
          </button>
          <span className="font-mono text-xs">
            total {total} · page {data?.page ?? page} of {lastPage} · rows{" "}
            {rows} · page_size {data?.page_size ?? pageSize}
          </span>
          {loading ? <Spinner label="GET /profiles" /> : null}
        </div>
      </form>

      <p className="text-xs text-gray-700">
        Server behaviour, from <code>services/profiles.py</code>:{" "}
        <code>country</code> accepts a name or ISO code; <code>city</code> is
        compared against the normalized <code>city_norm</code>; skills must be
        canonical names or aliases (an unknown name returns 0 rows);{" "}
        <code>language</code> is mapped from a name in French/English, so{" "}
        <code>fr</code> also returns 0 rows. <code>q</code> is full-text
        search over the extracted CV text (OR-ed words, ranked by{" "}
        <code>ts_rank_cd</code>): it filters, so a profile with none of the
        words is not returned.
      </p>

      <ErrorBox error={error} />

      {data !== null && rows > total ? (
        <p className="text-xs text-red-800">
          The API returned {rows} rows for total {total}; they are shown
          unmodified (no client-side dedupe).
        </p>
      ) : null}

      {data === null ? null : data.items.length === 0 ? (
        <p className="text-sm text-gray-600">
          No profiles match these filters.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-sm">
          <thead>
            <tr className="bg-gray-100 text-left">
              <th className="border border-gray-300 px-2 py-1">full_name</th>
              <th className="border border-gray-300 px-2 py-1">city</th>
              <th className="border border-gray-300 px-2 py-1">country</th>
              <th className="border border-gray-300 px-2 py-1">
                exp_months (total / intern / full)
              </th>
              <th className="border border-gray-300 px-2 py-1">gap_max</th>
              <th className="border border-gray-300 px-2 py-1">employed</th>
              <th className="border border-gray-300 px-2 py-1">last_end</th>
              <th className="border border-gray-300 px-2 py-1">degrees</th>
              <th className="border border-gray-300 px-2 py-1">languages</th>
              <th className="border border-gray-300 px-2 py-1">skills</th>
              <th className="border border-gray-300 px-2 py-1">offers</th>
            </tr>
          </thead>
          <tbody>
            {data.items.map((profile) => {
              const expanded = expandedParseId === profile.parse_id;
              return (
                <Fragment key={profile.parse_id}>
                  <tr
                    onClick={() => onOpen(profile)}
                    className="cursor-pointer align-top hover:bg-yellow-50"
                  >
                    <td className="border border-gray-300 px-2 py-1 break-all">
                      {text(profile.full_name)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 break-all">
                      {text(profile.city)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1">
                      {text(profile.country_iso)}
                      {profile.country_inferred === true ? (
                        <span className="ml-1 border border-amber-600 bg-amber-100 px-1 text-xs">
                          inferred
                        </span>
                      ) : null}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {months(profile)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {text(profile.gap_months_max)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {text(profile.is_currently_employed)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {text(profile.last_end_date)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {profile.degree_levels.length === 0
                        ? "—"
                        : profile.degree_levels.join(", ")}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                      {languageSummary(profile.languages)}
                    </td>
                    <td className="border border-gray-300 px-2 py-1 text-xs">
                      {profile.skills.length === 0
                        ? "—"
                        : profile.skills.join(", ")}
                    </td>
                    <td className="border border-gray-300 px-2 py-1">
                      <button
                        type="button"
                        onClick={(event) => {
                          event.stopPropagation();
                          setExpandedParseId(
                            expanded ? null : profile.parse_id,
                          );
                        }}
                        className="border border-gray-500 bg-gray-100 px-1 text-xs hover:bg-white"
                      >
                        {expanded ? "hide offers" : "match offers"}
                      </button>
                    </td>
                  </tr>
                  {expanded ? (
                    <tr>
                      <td
                        colSpan={11}
                        className="border border-gray-300 bg-yellow-50 px-2 py-2"
                      >
                        <ProfileOfferMatches
                          data={recommendations}
                          loading={loadingRecommendations}
                          error={recommendationsError}
                        />
                      </td>
                    </tr>
                  ) : null}
                </Fragment>
              );
            })}
          </tbody>
        </table>
        </div>
      )}

      <div className="flex items-center gap-2">
        <button
          type="button"
          disabled={page <= 1 || loading}
          onClick={() => setPage(Math.max(1, page - 1))}
          className="border border-gray-500 bg-gray-100 px-2 py-0.5 text-sm disabled:cursor-not-allowed disabled:opacity-50"
        >
          prev
        </button>
        <button
          type="button"
          disabled={loading || page >= lastPage}
          onClick={() => setPage(page + 1)}
          className="border border-gray-500 bg-gray-100 px-2 py-0.5 text-sm disabled:cursor-not-allowed disabled:opacity-50"
        >
          next
        </button>
        <span className="text-xs text-gray-600">
          Click a row to open the profile detail. Paging uses the API's own{" "}
          <code>page</code>/<code>page_size</code>; nothing is sorted or scored in
          the browser.
        </span>
      </div>
    </div>
  );
}
