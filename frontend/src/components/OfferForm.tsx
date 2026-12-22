import { useState, type FormEvent } from "react";
import type {
  OfferDetail,
  OfferFieldsInput,
  OfferLanguageInput,
  OfferLanguageRequirement,
  OfferStatus,
} from "../types";
import { ErrorBox } from "./ErrorBox";

const REQUIREMENTS: readonly OfferLanguageRequirement[] = [
  "required",
  "preferred",
  "excluded",
  "unspecified",
];

const REQUIREMENT_LABELS: Record<OfferLanguageRequirement, string> = {
  required: "requise",
  preferred: "appréciée",
  excluded: "exclue",
  unspecified: "non précisée",
};

interface FormValues {
  title: string;
  company: string;
  location: string;
  contract: string;
  remote: string;
  salary: string;
  seniority: string;
  description: string;
  responsibilities: string;
  benefits: string;
  required_skills: string;
  preferred_skills: string;
  other_skills: string;
  unknown_skills: string;
  minYears: string;
  maxYears: string;
  education: string;
  educationLevelMin: string;
  educationLevelMax: string;
  languages: OfferLanguageInput[];
  raw_text: string;
}

function linesToText(items: string[] | null | undefined): string {
  return (items ?? []).join("\n");
}

function textToLines(value: string): string[] {
  return value
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line !== "");
}

function yearsToText(value: number | null | undefined): string {
  return value === null || value === undefined ? "" : String(value);
}

function requirementOf(value: string): OfferLanguageRequirement {
  return REQUIREMENTS.includes(value as OfferLanguageRequirement)
    ? (value as OfferLanguageRequirement)
    : "unspecified";
}

function valuesFromDetail(initial?: OfferDetail | null): FormValues {
  const offer = initial?.offer;
  return {
    title: offer?.title ?? "",
    company: offer?.company ?? "",
    location: offer?.location ?? "",
    contract: offer?.contract ?? "",
    remote: offer?.remote ?? "",
    salary: offer?.salary ?? "",
    seniority: offer?.seniority ?? "",
    description: offer?.description ?? "",
    responsibilities: linesToText(offer?.responsibilities),
    benefits: linesToText(offer?.benefits),
    required_skills: linesToText(offer?.required_skills),
    preferred_skills: linesToText(offer?.preferred_skills),
    other_skills: linesToText(offer?.other_skills),
    unknown_skills: linesToText(offer?.unknown_skills),
    minYears: yearsToText(initial?.min_years ?? offer?.experience.min_years),
    maxYears: yearsToText(initial?.max_years ?? offer?.experience.max_years),
    education: linesToText(offer?.education),
    educationLevelMin: initial?.education_level_min ?? offer?.education_level.min ?? "",
    educationLevelMax: initial?.education_level_max ?? offer?.education_level.max ?? "",
    languages: (offer?.languages ?? []).map((language) => ({
      language: language.language,
      level: language.level,
      requirement: requirementOf(language.requirement),
    })),
    raw_text: initial?.raw_text ?? offer?.raw_text ?? "",
  };
}

function parseYears(value: string): number | null {
  const trimmed = value.trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  if (!Number.isInteger(parsed) || parsed < 0 || parsed > 60) {
    throw new Error(
      "Les années d'expérience doivent être un entier entre 0 et 60.",
    );
  }
  return parsed;
}

function toFields(values: FormValues): OfferFieldsInput {
  return {
    title: values.title.trim(),
    company: values.company.trim(),
    location: values.location.trim(),
    contract: values.contract.trim(),
    remote: values.remote.trim(),
    salary: values.salary.trim(),
    seniority: values.seniority.trim(),
    description: values.description.trim(),
    responsibilities: textToLines(values.responsibilities),
    benefits: textToLines(values.benefits),
    required_skills: textToLines(values.required_skills),
    preferred_skills: textToLines(values.preferred_skills),
    other_skills: textToLines(values.other_skills),
    unknown_skills: textToLines(values.unknown_skills),
    experience: {
      min_years: parseYears(values.minYears),
      max_years: parseYears(values.maxYears),
    },
    education: textToLines(values.education),
    education_level: {
      min: values.educationLevelMin.trim(),
      max: values.educationLevelMax.trim(),
    },
    languages: values.languages
      .map((language) => ({
        language: language.language.trim(),
        level: language.level.trim(),
        requirement: language.requirement,
      }))
      .filter((language) => language.language !== ""),
    raw_text: values.raw_text.trim(),
  };
}

export interface OfferFormSubmit {
  fields: OfferFieldsInput;
  status?: OfferStatus;
}

interface OfferFormProps {
  mode: "create" | "edit";
  initial?: OfferDetail | null;
  submitting: boolean;
  error: unknown;
  onSubmit: (payload: OfferFormSubmit) => void | Promise<void>;
  onCancel?: () => void;
}

function TextField({
  label,
  value,
  onChange,
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
}) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      <input
        type="text"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        className="input"
      />
    </label>
  );
}

function ListField({
  label,
  hint,
  value,
  onChange,
  rows = 3,
}: {
  label: string;
  hint?: string;
  value: string;
  onChange: (value: string) => void;
  rows?: number;
}) {
  return (
    <label className="block">
      <span className="label">
        {label}
        {hint ? ` (${hint})` : ""}
      </span>
      <textarea
        value={value}
        onChange={(event) => onChange(event.target.value)}
        rows={rows}
        className="textarea"
      />
    </label>
  );
}

export function OfferForm({
  mode,
  initial,
  submitting,
  error,
  onSubmit,
  onCancel,
}: OfferFormProps) {
  const [values, setValues] = useState<FormValues>(() => valuesFromDetail(initial));
  const [localError, setLocalError] = useState<string | null>(null);

  function update<K extends keyof FormValues>(key: K, value: FormValues[K]) {
    setValues((previous) => ({ ...previous, [key]: value }));
  }

  function updateLanguage(index: number, changes: Partial<OfferLanguageInput>) {
    setValues((previous) => ({
      ...previous,
      languages: previous.languages.map((item, itemIndex) =>
        itemIndex === index ? { ...item, ...changes } : item,
      ),
    }));
  }

  function addLanguage() {
    setValues((previous) => ({
      ...previous,
      languages: [
        ...previous.languages,
        { language: "", level: "", requirement: "unspecified" },
      ],
    }));
  }

  function removeLanguage(index: number) {
    setValues((previous) => ({
      ...previous,
      languages: previous.languages.filter((_, itemIndex) => itemIndex !== index),
    }));
  }

  async function submitWith(status?: OfferStatus) {
    setLocalError(null);
    if (values.title.trim() === "") {
      setLocalError("L'intitulé est obligatoire.");
      return;
    }
    let fields: OfferFieldsInput;
    try {
      fields = toFields(values);
    } catch (cause) {
      setLocalError(cause instanceof Error ? cause.message : String(cause));
      return;
    }
    await onSubmit(status === undefined ? { fields } : { fields, status });
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitWith(mode === "create" ? "published" : undefined);
  }

  return (
    <form onSubmit={handleSubmit} className="stack">
      <div className="grid gap-3 md:grid-cols-2">
        <TextField
          label="Intitulé *"
          value={values.title}
          onChange={(value) => update("title", value)}
        />
        <TextField
          label="Entreprise"
          value={values.company}
          onChange={(value) => update("company", value)}
        />
        <TextField
          label="Lieu"
          value={values.location}
          onChange={(value) => update("location", value)}
        />
        <TextField
          label="Contrat"
          value={values.contract}
          onChange={(value) => update("contract", value)}
          placeholder="CDI, CDD, stage…"
        />
        <TextField
          label="Télétravail"
          value={values.remote}
          onChange={(value) => update("remote", value)}
          placeholder="sur site, hybride, télétravail…"
        />
        <TextField
          label="Séniorité"
          value={values.seniority}
          onChange={(value) => update("seniority", value)}
          placeholder="junior, confirmé, senior, lead…"
        />
        <TextField
          label="Salaire"
          value={values.salary}
          onChange={(value) => update("salary", value)}
        />
        <div className="grid grid-cols-2 gap-3">
          <TextField
            label="Expérience min. (ans)"
            value={values.minYears}
            onChange={(value) => update("minYears", value)}
          />
          <TextField
            label="Expérience max. (ans)"
            value={values.maxYears}
            onChange={(value) => update("maxYears", value)}
          />
        </div>
        <TextField
          label="Diplôme min."
          value={values.educationLevelMin}
          onChange={(value) => update("educationLevelMin", value)}
          placeholder="bac+5"
        />
        <TextField
          label="Diplôme max."
          value={values.educationLevelMax}
          onChange={(value) => update("educationLevelMax", value)}
        />
      </div>

      <label className="block">
        <span className="label">Description</span>
        <textarea
          value={values.description}
          onChange={(event) => update("description", event.target.value)}
          rows={4}
          className="textarea"
        />
      </label>

      <div className="grid gap-3 md:grid-cols-2">
        <ListField
          label="Compétences requises"
          hint="une par ligne, normalisées via le dictionnaire"
          value={values.required_skills}
          onChange={(value) => update("required_skills", value)}
        />
        <ListField
          label="Compétences appréciées"
          hint="une par ligne"
          value={values.preferred_skills}
          onChange={(value) => update("preferred_skills", value)}
        />
        <ListField
          label="Autres compétences"
          hint="une par ligne"
          value={values.other_skills}
          onChange={(value) => update("other_skills", value)}
        />
        <ListField
          label="Compétences non résolues"
          hint="une par ligne"
          value={values.unknown_skills}
          onChange={(value) => update("unknown_skills", value)}
        />
        <ListField
          label="Missions"
          hint="une par ligne"
          value={values.responsibilities}
          onChange={(value) => update("responsibilities", value)}
        />
        <ListField
          label="Avantages"
          hint="une par ligne"
          value={values.benefits}
          onChange={(value) => update("benefits", value)}
        />
        <ListField
          label="Formation"
          hint="une par ligne"
          value={values.education}
          onChange={(value) => update("education", value)}
        />
      </div>

      <div>
        <div className="mb-1 flex items-center gap-2">
          <span className="label" style={{ marginBottom: 0 }}>
            Langues
          </span>
          <button type="button" className="btn btn-sm" onClick={addLanguage}>
            + langue
          </button>
        </div>
        {values.languages.length === 0 ? (
          <p className="text-xs text-muted">Aucune exigence de langue.</p>
        ) : (
          <table className="ledger">
            <thead>
              <tr>
                <th>Langue</th>
                <th>Niveau</th>
                <th>Exigence</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {values.languages.map((language, index) => (
                <tr key={index}>
                  <td>
                    <input
                      type="text"
                      value={language.language}
                      onChange={(event) =>
                        updateLanguage(index, { language: event.target.value })
                      }
                      placeholder="Français"
                      className="input"
                    />
                  </td>
                  <td>
                    <input
                      type="text"
                      value={language.level}
                      onChange={(event) =>
                        updateLanguage(index, { level: event.target.value })
                      }
                      placeholder="B2"
                      className="input"
                    />
                  </td>
                  <td>
                    <select
                      value={language.requirement}
                      onChange={(event) =>
                        updateLanguage(index, {
                          requirement: requirementOf(event.target.value),
                        })
                      }
                      className="select"
                    >
                      {REQUIREMENTS.map((requirement) => (
                        <option key={requirement} value={requirement}>
                          {REQUIREMENT_LABELS[requirement]}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td>
                    <button
                      type="button"
                      onClick={() => removeLanguage(index)}
                      className="btn btn-danger btn-sm"
                    >
                      Retirer
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <label className="block">
        <span className="label">Texte brut (annonce d'origine, facultatif)</span>
        <textarea
          value={values.raw_text}
          onChange={(event) => update("raw_text", event.target.value)}
          rows={4}
          className="textarea"
        />
      </label>

      <ErrorBox error={localError} title="formulaire" />
      <ErrorBox error={error} title="enregistrement" />

      <div className="flex flex-wrap items-center gap-2">
        {mode === "create" ? (
          <>
            <button
              type="button"
              disabled={submitting}
              onClick={() => {
                void submitWith("draft");
              }}
              className="btn"
            >
              {submitting ? "Enregistrement…" : "Enregistrer en brouillon"}
            </button>
            <button type="submit" disabled={submitting} className="btn btn-primary">
              {submitting ? "Enregistrement…" : "Publier l'offre"}
            </button>
          </>
        ) : (
          <>
            <button type="submit" disabled={submitting} className="btn btn-primary">
              {submitting ? "Enregistrement…" : "Enregistrer"}
            </button>
            {initial?.status === "draft" ? (
              <button
                type="button"
                disabled={submitting}
                onClick={() => {
                  void submitWith("published");
                }}
                className="btn"
              >
                {submitting ? "Enregistrement…" : "Enregistrer et publier"}
              </button>
            ) : null}
          </>
        )}
        {onCancel === undefined ? null : (
          <button
            type="button"
            disabled={submitting}
            onClick={onCancel}
            className="btn"
          >
            Annuler
          </button>
        )}
      </div>
    </form>
  );
}
