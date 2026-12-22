import { useEffect, useRef, useState } from "react";
import { apiFetch } from "../api";
import type { ProfileItem, ProfileListResponse } from "../types";
import { CEFR_LEVELS, DEGREE_LEVELS, EXPERIENCE_KINDS } from "../types";
import { DomainBadge } from "../components/DomainBadge";
import { ErrorBox } from "../components/ErrorBox";
import { text } from "../components/Field";
import { Spinner } from "../components/Spinner";
import { months } from "../format";
import { CandidateSheet } from "./CandidateSheet";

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
      const iso = item.lang_iso ?? "?";
      return item.cefr === null || item.cefr === "" ? iso : `${iso} ${item.cefr}`;
    })
    .join(", ");
}

function employmentLabel(profile: ProfileItem): string {
  if (profile.is_currently_employed === true) return "En poste";
  if (profile.is_currently_employed === false) return "Sans poste actuel";
  return "Statut inconnu";
}

interface CandidatesViewProps {
  selected: ProfileItem | null;
  onSelect: (profile: ProfileItem | null) => void;
  onOpenDocument: (documentId: string) => void;
}

export function CandidatesView({
  selected,
  onSelect,
  onOpenDocument,
}: CandidatesViewProps) {
  const [draft, setDraft] = useState<DraftFilters>(EMPTY_FILTERS);
  const [applied, setApplied] = useState<DraftFilters>(EMPTY_FILTERS);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [data, setData] = useState<ProfileListResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key !== "/" || event.metaKey || event.ctrlKey) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      event.preventDefault();
      searchRef.current?.focus();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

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
  const shownFrom =
    data === null || data.items.length === 0
      ? 0
      : (data.page - 1) * data.page_size + 1;
  const shownTo =
    data === null ? 0 : (data.page - 1) * data.page_size + data.items.length;

  return (
    <div className="stack">
      <header className="view-head">
        <h1>Candidats</h1>
        <p>
          Profils extraits des CV analysés. Les filtres sont appliqués par l'API ;
          rien n'est trié ni noté dans le navigateur.
        </p>
      </header>

      <form
        className="sheet"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <div className="sheet-body" style={{ gap: 12 }}>
          <div className="flex flex-wrap items-end gap-3">
            <label className="min-w-[220px] flex-1">
              <span className="label">
                Recherche libre <span className="mono">/</span>
              </span>
              <input
                ref={searchRef}
                className="input"
                value={draft.q}
                onChange={(event) => setDraft({ ...draft, q: event.target.value })}
                maxLength={500}
                placeholder="mots du CV, ex. python data"
              />
            </label>
            <label className="w-36">
              <span className="label">Ville</span>
              <input
                className="input"
                value={draft.city}
                onChange={(event) => setDraft({ ...draft, city: event.target.value })}
                placeholder="casablanca"
              />
            </label>
            <label className="w-52">
              <span className="label">Compétences</span>
              <input
                className="input"
                value={draft.skills}
                onChange={(event) => setDraft({ ...draft, skills: event.target.value })}
                placeholder="Docker, Python"
              />
            </label>
            <label className="w-32">
              <span className="label">Diplôme</span>
              <select
                className="select"
                value={draft.degreeLevel}
                onChange={(event) =>
                  setDraft({ ...draft, degreeLevel: event.target.value })
                }
              >
                <option value="">(tous)</option>
                {DEGREE_LEVELS.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
            <label className="w-32">
              <span className="label">Langue</span>
              <input
                className="input"
                value={draft.language}
                onChange={(event) => setDraft({ ...draft, language: event.target.value })}
                placeholder="français"
              />
            </label>
            <label className="w-32">
              <span className="label">Expérience min. (mois)</span>
              <input
                className="input"
                value={draft.minExpMonths}
                onChange={(event) =>
                  setDraft({ ...draft, minExpMonths: event.target.value })
                }
                inputMode="numeric"
                placeholder="12"
              />
            </label>
            <button type="submit" className="btn btn-primary">
              Rechercher
            </button>
            <button type="button" className="btn" onClick={reset}>
              Réinitialiser
            </button>
          </div>

          <details className="tech">
            <summary>Plus de filtres</summary>
            <div className="flex flex-wrap items-end gap-3">
              <label className="w-44">
                <span className="label">Pays</span>
                <input
                  className="input"
                  value={draft.country}
                  onChange={(event) =>
                    setDraft({ ...draft, country: event.target.value })
                  }
                  placeholder="Maroc ou MA"
                />
              </label>
              <label className="w-44">
                <span className="label">Type d'expérience</span>
                <select
                  className="select"
                  value={draft.kind}
                  onChange={(event) => setDraft({ ...draft, kind: event.target.value })}
                >
                  <option value="">(tous)</option>
                  {EXPERIENCE_KINDS.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
              <label className="w-36">
                <span className="label">Niveau minimal</span>
                <select
                  className="select"
                  value={draft.minCefr}
                  onChange={(event) =>
                    setDraft({ ...draft, minCefr: event.target.value })
                  }
                >
                  <option value="">(tous)</option>
                  {CEFR_LEVELS.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
              <label className="w-36">
                <span className="label">Compétences :</span>
                <select
                  className="select"
                  value={draft.skillsMode}
                  onChange={(event) =>
                    setDraft({
                      ...draft,
                      skillsMode: event.target.value === "all" ? "all" : "any",
                    })
                  }
                >
                  <option value="any">au moins une</option>
                  <option value="all">toutes</option>
                </select>
              </label>
            </div>
          </details>

          <p className="note">
            Pays : nom ou code ISO. Ville : comparée à la forme normalisée.
            Compétences : noms canoniques ou alias (un nom inconnu donne 0
            résultat). Langue : en toutes lettres (« français », pas « fr »).
            La recherche libre filtre sur le texte du CV.
          </p>
        </div>
      </form>

      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <span className="num">
          {total} profil{total > 1 ? "s" : ""}
        </span>
        <span className="num">
          page {data?.page ?? page} sur {lastPage}
        </span>
        {loading ? <Spinner label="Chargement…" /> : null}
      </div>

      <ErrorBox error={error} />

      {data !== null && rows > total ? (
        <p className="text-xs text-fail">
          L'API a renvoyé {rows} lignes pour un total de {total} ; elles sont
          affichées telles quelles.
        </p>
      ) : null}

      <div className={selected === null ? "stack" : "split"}>
        <div className="stack">
          {data === null ? null : data.items.length === 0 ? (
            <p className="text-sm text-muted">Aucun candidat ne correspond à ces filtres.</p>
          ) : (
            <div className="overflow-x-auto rounded border border-rule bg-sheet">
              <table className="ledger">
                <thead>
                  <tr>
                    <th>Candidat</th>
                    <th>Domaine</th>
                    <th>Ville</th>
                    <th>Expérience</th>
                    <th>Diplômes</th>
                    <th>Langues</th>
                    <th>Compétences</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((profile) => (
                    <tr
                      key={profile.parse_id}
                      data-clickable="true"
                      aria-selected={selected?.parse_id === profile.parse_id}
                      tabIndex={0}
                      onClick={() => onSelect(profile)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          onSelect(profile);
                        }
                      }}
                    >
                      <td>
                        <div className="name">{text(profile.full_name)}</div>
                        {profile.availability_date === null ? null : (
                          <div className="text-xs text-muted">
                            Disponible le {profile.availability_date}
                          </div>
                        )}
                      </td>
                      <td>
                        <DomainBadge
                          field={profile.field}
                          score={profile.field_score}
                        />
                      </td>
                      <td>
                        <div>{text(profile.city)}</div>
                        <div className="text-xs text-muted">
                          {text(profile.country_iso)}
                          {profile.country_inferred === true ? " (déduit)" : ""}
                        </div>
                      </td>
                      <td>
                        <div className="num">{months(profile.exp_months_total)}</div>
                        <div className="text-xs text-muted">
                          {employmentLabel(profile)}
                          {profile.exp_months_internship === null
                            ? ""
                            : `, ${months(profile.exp_months_internship)} en stage`}
                        </div>
                      </td>
                      <td className="text-xs">
                        {profile.degree_levels.length === 0
                          ? "—"
                          : profile.degree_levels.join(", ")}
                      </td>
                      <td className="text-xs">{languageSummary(profile.languages)}</td>
                      <td className="max-w-xs text-xs">
                        {profile.skills.length === 0 ? "—" : profile.skills.join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              className="btn btn-sm"
              disabled={page <= 1 || loading}
              onClick={() => setPage(Math.max(1, page - 1))}
            >
              Précédent
            </button>
            <span className="num text-xs text-muted">
              {shownFrom}–{shownTo} sur {total}
            </span>
            <button
              type="button"
              className="btn btn-sm"
              disabled={loading || page >= lastPage}
              onClick={() => setPage(page + 1)}
            >
              Suivant
            </button>
            <label className="flex items-center gap-2 text-xs text-muted">
              Par page
              <select
                className="select w-20"
                value={pageSize}
                onChange={(event) => {
                  setPageSize(Number(event.target.value));
                  setPage(1);
                }}
              >
                {[10, 20, 50, 100].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        {selected === null ? null : (
          <CandidateSheet
            profile={selected}
            onClose={() => onSelect(null)}
            onOpenDocument={onOpenDocument}
          />
        )}
      </div>
    </div>
  );
}
