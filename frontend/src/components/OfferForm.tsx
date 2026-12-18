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
    throw new Error("Experience years must be whole numbers between 0 and 60.");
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

const inputClass = "w-full border border-gray-400 px-1 py-0.5 text-sm";
const labelClass = "flex flex-col gap-1 text-sm";
const captionClass = "text-xs text-gray-600";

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
    <label className={labelClass}>
      <span className={captionClass}>{label}</span>
      <input
        type="text"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        className={inputClass}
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
    <label className={labelClass}>
      <span className={captionClass}>
        {label}
        {hint ? ` (${hint})` : ""}
      </span>
      <textarea
        value={value}
        onChange={(event) => onChange(event.target.value)}
        rows={rows}
        className={`${inputClass} font-mono text-xs`}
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
      setLocalError("Title is required.");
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
    <form onSubmit={handleSubmit} className="space-y-3">
      <div className="grid gap-3 md:grid-cols-2">
        <TextField
          label="title *"
          value={values.title}
          onChange={(value) => update("title", value)}
        />
        <TextField
          label="company"
          value={values.company}
          onChange={(value) => update("company", value)}
        />
        <TextField
          label="location"
          value={values.location}
          onChange={(value) => update("location", value)}
        />
        <TextField
          label="contract"
          value={values.contract}
          onChange={(value) => update("contract", value)}
          placeholder="CDI, CDD, stage…"
        />
        <TextField
          label="remote"
          value={values.remote}
          onChange={(value) => update("remote", value)}
          placeholder="onsite, hybrid, remote…"
        />
        <TextField
          label="seniority"
          value={values.seniority}
          onChange={(value) => update("seniority", value)}
          placeholder="junior, mid, senior, lead…"
        />
        <TextField
          label="salary"
          value={values.salary}
          onChange={(value) => update("salary", value)}
        />
        <div className="grid grid-cols-2 gap-3">
          <TextField
            label="min years"
            value={values.minYears}
            onChange={(value) => update("minYears", value)}
          />
          <TextField
            label="max years"
            value={values.maxYears}
            onChange={(value) => update("maxYears", value)}
          />
        </div>
        <TextField
          label="education level min"
          value={values.educationLevelMin}
          onChange={(value) => update("educationLevelMin", value)}
          placeholder="bac+5"
        />
        <TextField
          label="education level max"
          value={values.educationLevelMax}
          onChange={(value) => update("educationLevelMax", value)}
        />
      </div>

      <label className={labelClass}>
        <span className={captionClass}>description</span>
        <textarea
          value={values.description}
          onChange={(event) => update("description", event.target.value)}
          rows={4}
          className={inputClass}
        />
      </label>

      <div className="grid gap-3 md:grid-cols-2">
        <ListField
          label="required skills"
          hint="one per line, canonicalized from the dictionary"
          value={values.required_skills}
          onChange={(value) => update("required_skills", value)}
        />
        <ListField
          label="preferred skills"
          hint="one per line"
          value={values.preferred_skills}
          onChange={(value) => update("preferred_skills", value)}
        />
        <ListField
          label="other skills"
          hint="one per line"
          value={values.other_skills}
          onChange={(value) => update("other_skills", value)}
        />
        <ListField
          label="unknown skills"
          hint="one per line"
          value={values.unknown_skills}
          onChange={(value) => update("unknown_skills", value)}
        />
        <ListField
          label="responsibilities"
          hint="one per line"
          value={values.responsibilities}
          onChange={(value) => update("responsibilities", value)}
        />
        <ListField
          label="benefits"
          hint="one per line"
          value={values.benefits}
          onChange={(value) => update("benefits", value)}
        />
        <ListField
          label="education"
          hint="one per line"
          value={values.education}
          onChange={(value) => update("education", value)}
        />
      </div>

      <div>
        <div className="mb-1 flex items-center gap-2">
          <span className={captionClass}>languages</span>
          <button
            type="button"
            onClick={addLanguage}
            className="border border-gray-500 bg-gray-100 px-2 py-0.5 text-xs hover:bg-white"
          >
            + language
          </button>
        </div>
        {values.languages.length === 0 ? (
          <p className="text-xs text-gray-500">No language requirements.</p>
        ) : (
          <table className="w-full border-collapse text-xs">
            <thead>
              <tr className="bg-gray-100 text-left">
                <th className="border border-gray-300 px-1 py-0.5">language</th>
                <th className="border border-gray-300 px-1 py-0.5">level</th>
                <th className="border border-gray-300 px-1 py-0.5">requirement</th>
                <th className="border border-gray-300 px-1 py-0.5" />
              </tr>
            </thead>
            <tbody>
              {values.languages.map((language, index) => (
                <tr key={index}>
                  <td className="border border-gray-300 p-1">
                    <input
                      type="text"
                      value={language.language}
                      onChange={(event) =>
                        updateLanguage(index, { language: event.target.value })
                      }
                      placeholder="Français"
                      className={inputClass}
                    />
                  </td>
                  <td className="border border-gray-300 p-1">
                    <input
                      type="text"
                      value={language.level}
                      onChange={(event) =>
                        updateLanguage(index, { level: event.target.value })
                      }
                      placeholder="B2"
                      className={inputClass}
                    />
                  </td>
                  <td className="border border-gray-300 p-1">
                    <select
                      value={language.requirement}
                      onChange={(event) =>
                        updateLanguage(index, {
                          requirement: requirementOf(event.target.value),
                        })
                      }
                      className={inputClass}
                    >
                      {REQUIREMENTS.map((requirement) => (
                        <option key={requirement} value={requirement}>
                          {requirement}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="border border-gray-300 p-1">
                    <button
                      type="button"
                      onClick={() => removeLanguage(index)}
                      className="border border-red-700 bg-red-50 px-1 text-red-800 hover:bg-red-100"
                    >
                      remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <label className={labelClass}>
        <span className={captionClass}>raw text (optional original ad)</span>
        <textarea
          value={values.raw_text}
          onChange={(event) => update("raw_text", event.target.value)}
          rows={4}
          className={`${inputClass} font-mono text-xs`}
        />
      </label>

      <ErrorBox error={localError} title="form" />
      <ErrorBox error={error} title="save offer" />

      <div className="flex flex-wrap items-center gap-2">
        {mode === "create" ? (
          <>
            <button
              type="button"
              disabled={submitting}
              onClick={() => {
                void submitWith("draft");
              }}
              className="border border-amber-700 bg-amber-100 px-2 py-0.5 text-sm hover:bg-amber-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? "saving…" : "Save draft"}
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="border border-gray-700 bg-gray-100 px-2 py-0.5 text-sm hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? "saving…" : "Publish offer"}
            </button>
          </>
        ) : (
          <>
            <button
              type="submit"
              disabled={submitting}
              className="border border-gray-700 bg-gray-100 px-2 py-0.5 text-sm hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? "saving…" : "Save changes"}
            </button>
            {initial?.status === "draft" ? (
              <button
                type="button"
                disabled={submitting}
                onClick={() => {
                  void submitWith("published");
                }}
                className="border border-green-700 bg-green-100 px-2 py-0.5 text-sm text-green-900 hover:bg-green-50 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting ? "saving…" : "Save & publish"}
              </button>
            ) : null}
          </>
        )}
        {onCancel === undefined ? null : (
          <button
            type="button"
            disabled={submitting}
            onClick={onCancel}
            className="border border-gray-500 bg-white px-2 py-0.5 text-sm hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            cancel
          </button>
        )}
      </div>
    </form>
  );
}
