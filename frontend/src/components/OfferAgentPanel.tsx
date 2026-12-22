import { useState, type ReactNode } from "react";
import { apiFetch } from "../api";
import type {
  OfferAgentReview,
  OfferAgentSession,
  OfferFieldsInput,
} from "../types";
import { Chips } from "./Chips";
import { ErrorBox } from "./ErrorBox";
import { text } from "./Field";

const FIELD_ROWS: readonly { key: keyof OfferFieldsInput; label: string }[] = [
  { key: "title", label: "Intitulé *" },
  { key: "company", label: "Entreprise" },
  { key: "location", label: "Lieu" },
  { key: "contract", label: "Contrat" },
  { key: "remote", label: "Télétravail" },
  { key: "salary", label: "Salaire" },
  { key: "seniority", label: "Séniorité" },
  { key: "description", label: "Description" },
  { key: "responsibilities", label: "Missions" },
  { key: "benefits", label: "Avantages" },
  { key: "required_skills", label: "Compétences requises" },
  { key: "preferred_skills", label: "Compétences appréciées" },
  { key: "other_skills", label: "Autres compétences" },
  { key: "unknown_skills", label: "Compétences non résolues" },
  { key: "experience", label: "Expérience" },
  { key: "education", label: "Formation" },
  { key: "education_level", label: "Niveau de diplôme" },
  { key: "languages", label: "Langues" },
  { key: "raw_text", label: "Texte brut" },
];

const LIST_KEYS = new Set<keyof OfferFieldsInput>([
  "responsibilities",
  "benefits",
  "required_skills",
  "preferred_skills",
  "other_skills",
  "unknown_skills",
  "education",
]);

function renderList(items: readonly string[]): ReactNode {
  return <Chips items={items} />;
}

function renderFieldValue(
  key: keyof OfferFieldsInput,
  fields: OfferFieldsInput,
): ReactNode {
  if (LIST_KEYS.has(key)) {
    return renderList(fields[key] as string[]);
  }
  if (key === "experience") {
    const { min_years, max_years } = fields.experience;
    if (min_years === null && max_years === null) {
      return <span className="text-muted">—</span>;
    }
    return `${text(min_years)} à ${text(max_years)} ans`;
  }
  if (key === "education_level") {
    const { min, max } = fields.education_level;
    if (min === "" && max === "") {
      return <span className="text-muted">—</span>;
    }
    return `${text(min)} à ${text(max)}`;
  }
  if (key === "languages") {
    if (fields.languages.length === 0) {
      return <span className="text-muted">—</span>;
    }
    return (
      <ul className="text-[13px]">
        {fields.languages.map((language, index) => (
          <li key={`${index}-${language.language}`}>
            {language.language} {text(language.level)} ({language.requirement || "non précisée"})
          </li>
        ))}
      </ul>
    );
  }
  return <span className="break-words">{text(fields[key] as string)}</span>;
}

function sourceBadge(source: string, generated: boolean): ReactNode {
  if (generated || source === "generated") {
    return (
      <span
        className="badge border-review bg-review-wash text-review"
        title="Généré par le modèle ; à vérifier avant d'approuver."
      >
        généré, à vérifier
      </span>
    );
  }
  if (source === "hr") {
    return <span className="badge border-ok bg-ok-wash text-ok">saisi par RH</span>;
  }
  return <span className="badge border-rule bg-paper text-muted">vide</span>;
}

function SaveStatus({ session }: { session: OfferAgentSession }) {
  if (session.status === "saved") {
    return (
      <div className="rounded border border-ok bg-ok-wash p-2 text-sm text-ok">
        <div className="font-semibold">Offre enregistrée</div>
        <div className="mono break-all">offer_id : {text(session.offer_id)}</div>
        {session.duplicate ? (
          <div className="mt-1 text-xs">
            Une offre identique existait déjà ; la ligne existante a été
            réutilisée (aucun doublon créé).
          </div>
        ) : null}
      </div>
    );
  }
  if (session.status === "unknown") {
    return (
      <div className="rounded border border-fail bg-fail-wash p-2 text-sm text-fail">
        <div className="font-semibold">Statut d'enregistrement inconnu</div>
        <div className="text-xs">
          Vérifiez la liste des offres avant de réessayer. Ne créez pas cette
          offre une seconde fois.
        </div>
      </div>
    );
  }
  return (
    <div className="rounded border border-rule bg-paper px-2 py-1 text-xs text-muted">
      enregistrement : <span className="mono">{session.status}</span>, phase :{" "}
      <span className="mono">{session.phase}</span>, version du brouillon :{" "}
      <span className="mono">{session.draft_version}</span>
    </div>
  );
}

function ReviewTable({ review }: { review: OfferAgentReview }) {
  return (
    <div className="rounded border border-rule p-2">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h3 className="text-sm font-semibold">Relecture du brouillon v{review.draft_version}</h3>
        <span className="text-xs text-muted">
          statut à l'enregistrement : <span className="mono">{review.status}</span>
        </span>
      </div>
      <p className="note mb-2">
        Tous les champs de l'offre sont listés. L'approbation est liée à cette
        version du brouillon : toute modification crée une nouvelle version qui
        doit être approuvée à nouveau. Approuver enregistre exactement ces champs
        via POST /offers.
      </p>
      {review.generated_fields.length === 0 ? null : (
        <p className="mb-2 rounded border border-review bg-review-wash px-2 py-1 text-xs text-review">
          Texte généré (à vérifier avant d'approuver) :{" "}
          <span className="mono">{review.generated_fields.join(", ")}</span>
        </p>
      )}
      <div className="overflow-x-auto">
        <table className="ledger">
          <thead>
            <tr>
              <th>Champ</th>
              <th>Valeur</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {FIELD_ROWS.map(({ key, label }) => {
              const source = review.field_sources[key] ?? "empty";
              const generated = review.generated_fields.includes(key);
              return (
                <tr key={key}>
                  <td className="text-xs">{label}</td>
                  <td className="text-xs">{renderFieldValue(key, review.fields)}</td>
                  <td>{sourceBadge(source, generated)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function OfferAgentPanel({ onSaved }: { onSaved?: () => void }) {
  const [session, setSession] = useState<OfferAgentSession | null>(null);
  const [message, setMessage] = useState("");
  const [starting, setStarting] = useState(false);
  const [sending, setSending] = useState(false);
  const [approving, setApproving] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [approveError, setApproveError] = useState<unknown>(null);

  const finished =
    session !== null &&
    (session.status === "saved" || session.status === "unknown");

  async function startSession() {
    setStarting(true);
    setError(null);
    setApproveError(null);
    try {
      const created = await apiFetch<OfferAgentSession>(
        "/offers/agent/sessions",
        { method: "POST" },
      );
      setSession(created);
    } catch (cause) {
      setError(cause);
    } finally {
      setStarting(false);
    }
  }

  async function sendMessage() {
    if (message.trim() === "" || sending) return;
    setSending(true);
    setError(null);
    setApproveError(null);
    try {
      let threadId = session?.thread_id ?? null;
      if (threadId === null) {
        const created = await apiFetch<OfferAgentSession>(
          "/offers/agent/sessions",
          { method: "POST" },
        );
        threadId = created.thread_id;
        setSession(created);
      }
      const updated = await apiFetch<OfferAgentSession>(
        `/offers/agent/sessions/${threadId}/messages`,
        { method: "POST", json: { message } },
      );
      setSession(updated);
      setMessage("");
    } catch (cause) {
      setError(cause);
    } finally {
      setSending(false);
    }
  }

  async function approveDraft() {
    if (session === null || session.review === null || approving) return;
    setApproving(true);
    setApproveError(null);
    try {
      const updated = await apiFetch<OfferAgentSession>(
        `/offers/agent/sessions/${session.thread_id}/approve`,
        {
          method: "POST",
          json: { draft_version: session.review.draft_version },
        },
      );
      setSession(updated);
      if (updated.status === "saved" && onSaved !== undefined) {
        onSaved();
      }
    } catch (cause) {
      setApproveError(cause);
      // Refresh state so a stale version shows the latest pending review.
      try {
        const latest = await apiFetch<OfferAgentSession>(
          `/offers/agent/sessions/${session.thread_id}`,
        );
        setSession(latest);
      } catch {
        // Keep the local session; the explicit error is already shown.
      }
    } finally {
      setApproving(false);
    }
  }

  return (
    <div className="stack">
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            void startSession();
          }}
          disabled={starting || sending || approving}
        >
          {starting ? "Ouverture…" : "Nouvelle session"}
        </button>
        {session === null ? (
          <span className="text-xs text-muted">
            Décrivez le poste avec vos mots : l'agent rédige les champs, demande
            les informations manquantes et attend votre approbation avant
            d'enregistrer.
          </span>
        ) : (
          <span className="mono break-all text-muted">
            thread_id : {session.thread_id}
          </span>
        )}
      </div>

      <ErrorBox error={error} title="agent" />

      {session !== null && session.messages.length > 0 ? (
        <div className="max-h-72 overflow-y-auto rounded border border-rule bg-paper p-2">
          <div className="stack" style={{ gap: 6 }}>
            {session.messages.map((entry, index) => (
              <div key={`${index}-${entry.role}`} className="text-sm">
                <span
                  className={`mr-1 text-xs font-semibold ${
                    entry.role === "user" ? "text-petrol" : "text-muted"
                  }`}
                >
                  {entry.role === "user" ? "RH" : "agent"}
                </span>
                <span className="whitespace-pre-wrap break-words">{entry.content}</span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {session === null ? null : <SaveStatus session={session} />}

      {session?.missing_fields.length ? (
        <p className="rounded border border-review bg-review-wash px-2 py-1 text-xs text-review">
          Champs obligatoires manquants (l'agent doit demander à RH, aucun
          placeholder) : <span className="mono">{session.missing_fields.join(", ")}</span>
        </p>
      ) : null}

      {session?.error ? (
        <div className="rounded border border-fail bg-fail-wash p-2 text-sm text-fail">
          <div className="font-semibold">Erreur de l'agent</div>
          <div className="whitespace-pre-wrap break-words text-xs">{session.error}</div>
          {session.error_fields.length > 0 ? (
            <div className="mt-1 text-xs">
              Champs en cause : <span className="mono">{session.error_fields.join(", ")}</span>
            </div>
          ) : null}
        </div>
      ) : null}

      {session?.review ? <ReviewTable review={session.review} /> : null}

      {session?.review ? (
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => {
              void approveDraft();
            }}
            disabled={approving || sending}
          >
            {approving
              ? "Enregistrement…"
              : `Approuver et enregistrer le brouillon v${session.review.draft_version}`}
          </button>
          <span className="text-xs text-muted">
            Seul RH peut approuver. Toute modification ci-dessous crée une
            nouvelle version à approuver.
          </span>
        </div>
      ) : null}
      {finished ? (
        <p className="text-xs text-muted">
          Cette session est terminée. Ouvrez une nouvelle session pour rédiger
          une autre offre.
        </p>
      ) : null}

      <ErrorBox error={approveError} title="approbation" />

      <label className="block">
        <span className="label">
          {session?.review
            ? "Demander une modification sur ce brouillon"
            : "Décrire l'offre, ou répondre à la question de l'agent"}
        </span>
        <textarea
          value={message}
          onChange={(event) => setMessage(event.target.value)}
          rows={4}
          disabled={finished || sending || approving}
          className="textarea"
          placeholder="ex. Développeur Python senior chez Acme, Casablanca, CDI, 3 ans d'expérience…"
        />
      </label>
      <div>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            void sendMessage();
          }}
          disabled={finished || sending || approving || message.trim() === ""}
        >
          {sending
            ? "L'agent rédige…"
            : session?.review
              ? "Envoyer la modification"
              : "Envoyer à l'agent"}
        </button>
      </div>
    </div>
  );
}
