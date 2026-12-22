import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import type { ProfileItem, ProfileOfferMatchesResponse } from "../types";
import { Chips } from "../components/Chips";
import { DomainBadge } from "../components/DomainBadge";
import { ErrorBox } from "../components/ErrorBox";
import { Field, text } from "../components/Field";
import { JsonTree } from "../components/JsonTree";
import { ProfileOfferMatches } from "../components/ProfileOfferMatches";
import { TechnicalDetails } from "../components/TechnicalDetails";
import { months } from "../format";

function safeUrl(value: string | null): string | null {
  if (value === null || value === "") return null;
  return /^https?:\/\//i.test(value) ? value : null;
}

function LinkValue({ href, label }: { href: string | null; label: string }) {
  if (href === null) return <span className="text-muted">—</span>;
  if (!/^(https?:|mailto:|tel:)/i.test(href)) {
    return <span className="break-all">{href}</span>;
  }
  return (
    <a
      className="break-all text-petrol underline underline-offset-2"
      href={href}
      target="_blank"
      rel="noreferrer noopener"
    >
      {label}
    </a>
  );
}

export function CandidateSheet({
  profile,
  onClose,
  onOpenDocument,
}: {
  profile: ProfileItem;
  onClose: () => void;
  onOpenDocument: (documentId: string) => void;
}) {
  const [offerMatches, setOfferMatches] =
    useState<ProfileOfferMatchesResponse | null>(null);
  const [offerMatchesError, setOfferMatchesError] = useState<unknown>(null);
  const [offerMatchesLoading, setOfferMatchesLoading] = useState(false);

  const parseId = profile.parse_id;

  useEffect(() => {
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

  const gaps = profile.gaps ?? [];
  const place = [profile.city, profile.country_iso]
    .filter((value) => value !== null && value !== "")
    .join(", ");
  const subtitle = [
    place || null,
    `${months(profile.exp_months_total)} d'expérience`,
    profile.is_currently_employed === true ? "en poste" : null,
  ]
    .filter((value) => value !== null)
    .join(", ");

  return (
    <section className="sheet">
      <div className="sheet-head">
        <h2>{profile.full_name ?? "Nom non détecté"}</h2>
        <div className="actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onOpenDocument(profile.document_id)}
          >
            Voir le CV source
          </button>
          <button type="button" className="btn btn-sm" onClick={onClose}>
            Fermer
          </button>
        </div>
        <div className="sub">{subtitle}</div>
      </div>

      <div className="sheet-body">
        <section>
          <h3 className="section-title mb-2">Domaine</h3>
          <DomainBadge field={profile.field} score={profile.field_score} />
          <p className="note">
            Classement calculé par l'API au moment de l'analyse. « Non classé »
            signifie que le classifieur était indisponible ou désactivé. Le score
            est une probabilité du modèle ou une confiance par mots-clés, non
            calibrée.
          </p>
        </section>

        <section>
          <h3 className="section-title mb-2">Offres recommandées</h3>
          <ProfileOfferMatches
            data={offerMatches}
            loading={offerMatchesLoading}
            error={offerMatchesError}
          />
        </section>

        <section>
          <h3 className="section-title mb-2">Expérience</h3>
          <Field label="Total" value={months(profile.exp_months_total)} />
          <Field label="Dont stages" value={months(profile.exp_months_internship)} />
          <Field label="Dont temps plein" value={months(profile.exp_months_fulltime)} />
          <Field label="Dernier poste jusqu'à" value={text(profile.last_end_date)} />
          <Field label="Disponibilité" value={text(profile.availability_date)} />
          <Field
            label="En poste"
            value={
              profile.is_currently_employed === null
                ? "—"
                : profile.is_currently_employed
                  ? "Oui"
                  : "Non"
            }
          />
          <Field label="Trou le plus long" value={months(profile.gap_months_max)} />
        </section>

        <section>
          <h3 className="section-title mb-2">Trous</h3>
          {gaps.length === 0 ? (
            <p className="text-sm text-muted">Aucun trou au-dessus du seuil.</p>
          ) : (
            <ul className="text-[13px]">
              {gaps.map((gap, index) => (
                <li key={`${index}-${gap.start}`} className="num">
                  {text(gap.start)} – {text(gap.end)} ({months(gap.months)})
                </li>
              ))}
            </ul>
          )}
        </section>

        <section>
          <h3 className="section-title mb-2">Langues</h3>
          {profile.languages.length === 0 ? (
            <span className="text-muted">—</span>
          ) : (
            <span className="flex flex-wrap gap-1">
              {profile.languages.map((language, index) => (
                <span
                  key={`${index}-${language.lang_iso ?? "null"}`}
                  className="chip"
                  title={language.level_raw ?? "niveau non détecté"}
                >
                  {language.lang_iso ?? "?"}
                  {language.cefr === null ? "" : ` ${language.cefr}`}
                </span>
              ))}
            </span>
          )}
        </section>

        <section>
          <h3 className="section-title mb-2">Compétences</h3>
          <Chips items={profile.skills} />
        </section>

        <section>
          <h3 className="section-title mb-2">Diplômes</h3>
          <Chips items={profile.degree_levels} />
        </section>

        <section>
          <h3 className="section-title mb-2">Contact</h3>
          <Field
            label="E-mail"
            value={
              <LinkValue
                href={profile.email === null ? null : `mailto:${profile.email}`}
                label={text(profile.email)}
              />
            }
          />
          <Field
            label="Téléphone"
            value={
              <LinkValue
                href={profile.phone_e164 === null ? null : `tel:${profile.phone_e164}`}
                label={text(profile.phone_e164)}
              />
            }
          />
          <Field
            label="LinkedIn"
            value={
              <LinkValue href={safeUrl(profile.linkedin_url)} label={text(profile.linkedin_url)} />
            }
          />
          <Field
            label="GitHub"
            value={
              <LinkValue href={safeUrl(profile.github_url)} label={text(profile.github_url)} />
            }
          />
          <Field
            label="Pays"
            value={
              <>
                {text(profile.country_iso)}
                {profile.country_inferred === true ? ", déduit de la ville" : ""}
              </>
            }
          />
        </section>

        <TechnicalDetails>
          <Field label="document_id" value={<span className="mono">{profile.document_id}</span>} />
          <Field label="parse_id" value={<span className="mono">{profile.parse_id}</span>} />
          <Field label="field" value={text(profile.field)} />
          <Field label="field_score" value={text(profile.field_score)} />
          <Field label="country_inferred" value={text(profile.country_inferred)} />
          <p className="note">
            Ce profil vient d'une ligne de GET /profiles : il n'existe pas de
            GET /profiles/&#123;id&#125;, donc le détail ne fait pas de
            rechargement. Le poste, l'entreprise et l'établissement sont visibles
            dans le CV analysé sur la fiche du document.
          </p>
          {profile.quality === null ? null : <JsonTree value={profile.quality} name="quality" />}
          <ErrorBox error={offerMatchesError} title="GET /profiles/{id}/matches" />
        </TechnicalDetails>
      </div>
    </section>
  );
}
