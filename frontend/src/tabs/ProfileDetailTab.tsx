import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import type {
  ProfileItem,
  ProfileOfferMatchesResponse,
} from "../types";
import { Field, text } from "../components/Field";
import { JsonTree } from "../components/JsonTree";
import { ProfileOfferMatches } from "../components/ProfileOfferMatches";
import { StringList } from "../components/StringList";

export function ProfileDetailTab({
  profile,
  onOpenDocument,
}: {
  profile: ProfileItem | null;
  onOpenDocument: (documentId: string) => void;
}) {
  const parseId = profile?.parse_id ?? null;
  const [offerMatches, setOfferMatches] =
    useState<ProfileOfferMatchesResponse | null>(null);
  const [offerMatchesError, setOfferMatchesError] = useState<unknown>(null);
  const [offerMatchesLoading, setOfferMatchesLoading] = useState(false);

  useEffect(() => {
    if (parseId === null) {
      setOfferMatches(null);
      setOfferMatchesError(null);
      return;
    }
    let cancelled = false;
    setOfferMatchesLoading(true);
    setOfferMatchesError(null);
    setOfferMatches(null);
    apiFetch<ProfileOfferMatchesResponse>(`/profiles/${parseId}/matches`, {
      query: { limit: 5, offset: 0 },
    })
      .then((response) => {
        if (!cancelled) setOfferMatches(response);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setOfferMatchesError(cause);
      })
      .finally(() => {
        if (!cancelled) setOfferMatchesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [parseId]);

  if (profile === null) {
    return (
      <p className="text-sm text-gray-600">
        No profile selected. Open one from the Profiles table — there is no
        per-profile endpoint, so the detail view can only render a row that{" "}
        <code>GET /profiles</code> already returned.
      </p>
    );
  }

  const gaps = profile.gaps ?? [];

  return (
    <div className="space-y-4">
      <section className="border border-gray-400 p-3">
        <div className="mb-2 flex flex-wrap items-center gap-3">
          <h2 className="text-base font-bold">Profile</h2>
          <span className="font-mono text-xs">{profile.full_name ?? "—"}</span>
          <button
            type="button"
            onClick={() => onOpenDocument(profile.document_id)}
            className="border border-gray-500 bg-gray-100 px-2 py-0.5 text-sm hover:bg-white"
          >
            open source document
          </button>
        </div>
        <p className="mb-2 text-xs text-gray-700">
          Source: one item of <code>GET /profiles</code>.{" "}
          <code>GET /profiles/&#123;id&#125;</code> does not exist, so this view
          cannot re-fetch the profile by id; it shows the row exactly as the list
          returned it. <code>profile_experiences</code>/
          <code>profile_education</code> text (job title, company, institution)
          is not exposed by any endpoint — only the parsed CV on the document
          detail carries it.
        </p>

        <Field label="document_id" value={<code className="break-all">{profile.document_id}</code>} />
        <Field label="parse_id" value={<code className="break-all">{profile.parse_id}</code>} />
        <Field label="full_name" value={text(profile.full_name)} />
        <Field label="email" value={text(profile.email)} />
        <Field label="phone_e164" value={text(profile.phone_e164)} />
        <Field label="city (city_norm)" value={text(profile.city)} />
        <Field
          label="country_iso"
          value={
            <>
              {text(profile.country_iso)}
              {profile.country_inferred === true ? (
                <span className="ml-2 border border-amber-600 bg-amber-100 px-1 text-xs">
                  inferred from city, not printed on the CV
                </span>
              ) : null}
            </>
          }
        />
        <Field label="linkedin_url" value={text(profile.linkedin_url)} />
        <Field label="github_url" value={text(profile.github_url)} />
      </section>

      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">Recommended offers</h2>
        <p className="mb-2 text-xs text-gray-700">
          Ranked by <code>GET /profiles/&#123;parse_id&#125;/matches</code> using
          the same matching-2.0 scorer as offer {"\u2192"} candidates (same
          weights, breakdown and all-or-nothing semantic gate).
        </p>
        <ProfileOfferMatches
          data={offerMatches}
          loading={offerMatchesLoading}
          error={offerMatchesError}
        />
      </section>

      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">Experience months</h2>
        <Field label="exp_months_total" value={text(profile.exp_months_total)} />
        <Field
          label="exp_months_internship"
          value={text(profile.exp_months_internship)}
        />
        <Field
          label="exp_months_fulltime"
          value={text(profile.exp_months_fulltime)}
        />
        <Field label="last_end_date" value={text(profile.last_end_date)} />
        <Field label="availability_date" value={text(profile.availability_date)} />
        <Field
          label="is_currently_employed"
          value={text(profile.is_currently_employed)}
        />
        <Field label="gap_months_max" value={text(profile.gap_months_max)} />
      </section>

      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">Gaps</h2>
        {gaps.length === 0 ? (
          <p className="text-sm text-gray-600">— no gap above the threshold</p>
        ) : (
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="bg-gray-100 text-left">
                <th className="border border-gray-300 px-2 py-1">start</th>
                <th className="border border-gray-300 px-2 py-1">end</th>
                <th className="border border-gray-300 px-2 py-1">months</th>
              </tr>
            </thead>
            <tbody>
              {gaps.map((gap, index) => (
                <tr key={`${index}-${gap.start}`}>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(gap.start)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(gap.end)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(gap.months)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">quality</h2>
        {profile.quality === null ? (
          <span className="text-sm text-gray-500">—</span>
        ) : (
          <JsonTree value={profile.quality} />
        )}
      </section>

      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">Languages</h2>
        {profile.languages.length === 0 ? (
          <p className="text-sm text-gray-600">—</p>
        ) : (
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="bg-gray-100 text-left">
                <th className="border border-gray-300 px-2 py-1">lang_iso</th>
                <th className="border border-gray-300 px-2 py-1">cefr</th>
                <th className="border border-gray-300 px-2 py-1">level_raw</th>
              </tr>
            </thead>
            <tbody>
              {profile.languages.map((language, index) => (
                <tr key={`${index}-${language.lang_iso ?? "null"}`}>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(language.lang_iso)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(language.cefr)}
                  </td>
                  <td className="border border-gray-300 px-2 py-1 font-mono text-xs">
                    {text(language.level_raw)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">Skills</h2>
        <StringList items={profile.skills} />
      </section>

      <section className="border border-gray-400 p-3">
        <h2 className="mb-2 text-base font-bold">degree_levels</h2>
        <StringList items={profile.degree_levels} />
      </section>
    </div>
  );
}
