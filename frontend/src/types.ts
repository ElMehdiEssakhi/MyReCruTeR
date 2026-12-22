/**
 * Hand-written types.
 *
 * `/openapi.json` declares every response as `type: object` because the routes
 * return plain dicts (no response_model). These types therefore come from the
 * serializers and contracts:
 *   backend/app/services/serialization.py
 *   backend/app/services/search.py
 *   backend/app/schemas/cv.py
 *   backend/app/schemas/meta.py
 *   backend/app/api/routes.py
 */

export type DocumentStatus =
  | "new"
  | "text_extracted"
  | "parsed"
  | "needs_review"
  | "failed";

export const DOCUMENT_STATUSES: readonly DocumentStatus[] = [
  "new",
  "text_extracted",
  "parsed",
  "needs_review",
  "failed",
];

export const TERMINAL_STATUSES: readonly DocumentStatus[] = [
  "parsed",
  "needs_review",
  "failed",
];

export function isTerminalStatus(status: string | null | undefined): boolean {
  return status !== null && status !== undefined && TERMINAL_STATUSES.includes(status as DocumentStatus);
}

export type LinkKind = "linkedin" | "github" | "portfolio" | "other";

export interface Link {
  kind: LinkKind;
  url: string;
}

export interface Identity {
  full_name: string;
  email: string;
  emails: string[];
  phone_raw: string;
  phone_e164: string | null;
  city: string;
  country: string;
  links: Link[];
}

export interface Experience {
  title: string;
  company: string;
  type: string | null;
  location: string;
  start: string;
  end: string;
  start_iso: string | null;
  end_iso: string | null;
  is_current: boolean;
  bullets: string[];
}

export interface Project {
  name: string;
  description: string;
  role: string;
  start: string;
  end: string;
  start_iso: string | null;
  end_iso: string | null;
  technologies: string[];
  url: string;
  bullets: string[];
}

export interface Education {
  degree: string;
  field: string;
  institution: string;
  location: string;
  start_year: string;
  end_year: string;
}

export interface Language {
  name: string;
  level: string;
  level_cefr: string | null;
}

export interface Certification {
  name: string;
  issuer: string;
  year: string;
}

export interface CV {
  identity: Identity;
  summary: string;
  experiences: Experience[];
  projects: Project[];
  education: Education[];
  skills: string[];
  languages: Language[];
  certifications: Certification[];
}

export type FieldSource = "regex" | "llm" | "unknown";

export interface ParseMeta {
  sections_found: string[];
  llm_calls: number;
  llm_model: string;
  fallback_used: boolean;
  needs_review: string[];
  source_by_field: Record<string, FieldSource>;
  warnings: string[];
  parser_name: string;
  parser_version: string;
}

export interface Parse {
  id: string;
  document_id: string;
  extraction_id: string;
  parser_name: string;
  parser_version: string;
  schema_version: string;
  cv: CV;
  meta: ParseMeta;
  is_current: boolean;
  created_at: string | null;
}

export interface Extraction {
  id: string;
  extractor_name: string;
  extractor_version: string;
  method: string;
  warnings: string[];
  char_count: number;
  created_at: string | null;
}

export interface DocumentSummary {
  id: string;
  sha256: string;
  original_filename: string;
  status: DocumentStatus;
  received_at: string | null;
  error_code: string | null;
}

export interface EmbeddingResult {
  status: "ok" | "failed" | "skipped";
  selected?: number;
  embedded?: number;
  skipped?: number;
  error?: string;
}

export interface DocumentDetail extends DocumentSummary {
  source_path: string;
  error_detail: string | null;
  extraction: Extraction | null;
  current_parse: Parse | null;
  /** CV domain classifier output; null when the classifier was unavailable/off. */
  field: string | null;
  field_score: number | null;
  /** Only present on POST /documents: true when sha256 matched an existing row. */
  duplicate?: boolean;
  /** Only present on POST /documents/{id}/reparse: what the embed step did. */
  embedding?: EmbeddingResult;
}

export interface DocumentListResponse {
  items: DocumentSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface OfferLanguage {
  language: string;
  level: string;
  level_source: string;
  requirement: string;
  raw: string;
}

export interface JobOffer {
  id: string;
  title: string;
  company: string;
  description: string;
  location: string;
  contract: string;
  /** Added by parser 0.4; absent on older stored offers. */
  contract_terms?: string[];
  seniority: string;
  /** Inferred from experience range (parser 0.4+); absent on older offers. */
  seniority_inferred?: string;
  remote: string;
  salary: string;
  responsibilities: string[];
  /** Added by parser 0.3; absent on older stored offers. */
  benefits?: string[];
  required_skills: string[];
  preferred_skills: string[];
  other_skills: string[];
  unknown_skills: string[];
  experience: { min_years: number | null; max_years: number | null };
  education: string[];
  education_level: { min: string; max: string };
  languages: OfferLanguage[];
  raw_text: string;
  source: string;
  schema_version: string;
  parser_version: string;
  warnings: string[];
  evidence: Record<string, unknown>;
}

export interface OfferMeta {
  parser_name: string;
  parser_version: string;
  schema_version: string;
  /** LLM identity, set only by the hybrid parser. */
  model?: string;
  prompt_version?: string;
  /** Raw model answer; only stored when debug capture was enabled. */
  llm_raw?: string;
  warnings: string[];
  needs_review: string[];
  sections_found: string[];
  /** Hybrid parser only: per-field provenance regex | llm | both | unknown. */
  source_by_field?: Record<string, string>;
}

export type OfferStatus = "draft" | "published";

export interface OfferSummary {
  id: string;
  stable_id: string;
  text_hash: string;
  title: string;
  company: string;
  contract: string;
  location: string;
  min_years: number | null;
  max_years: number | null;
  education_level_min: string;
  education_level_max: string;
  parser_name: string;
  parser_version: string;
  schema_version: string;
  status: OfferStatus;
  created_at: string | null;
}

export type OfferLanguageRequirement =
  | "required"
  | "preferred"
  | "excluded"
  | "unspecified";

export interface OfferLanguageInput {
  language: string;
  level: string;
  requirement: OfferLanguageRequirement;
}

/** Structured body accepted by POST /offers (`fields`) and PATCH /offers/{id}. */
export interface OfferFieldsInput {
  title: string;
  company: string;
  location: string;
  contract: string;
  remote: string;
  salary: string;
  seniority: string;
  description: string;
  responsibilities: string[];
  benefits: string[];
  required_skills: string[];
  preferred_skills: string[];
  other_skills: string[];
  unknown_skills: string[];
  experience: { min_years: number | null; max_years: number | null };
  education: string[];
  education_level: { min: string; max: string };
  languages: OfferLanguageInput[];
  raw_text: string;
}

export type OfferAgentSaveStatus = "not_saved" | "saved" | "unknown";

export interface OfferAgentMessage {
  role: "user" | "assistant";
  content: string;
}

export interface OfferAgentReview {
  draft_version: number;
  status: OfferStatus;
  fields: OfferFieldsInput;
  field_sources: Record<string, string>;
  generated_fields: string[];
}

/** Shape returned by the /offers/agent/sessions routes. */
export interface OfferAgentSession {
  thread_id: string;
  initialized: boolean;
  status: OfferAgentSaveStatus;
  phase: string;
  draft_version: number;
  fields: OfferFieldsInput | null;
  field_sources: Record<string, string>;
  generated_fields: string[];
  review: OfferAgentReview | null;
  offer_id: string | null;
  duplicate: boolean;
  error: string | null;
  error_fields: string[];
  missing_fields: string[];
  messages: OfferAgentMessage[];
}

export interface OfferDetail extends OfferSummary {
  raw_text: string;
  offer: JobOffer;
  meta: OfferMeta;
  /** Only present on POST /offers: true when the same ad was already stored. */
  duplicate?: boolean;
}

export interface OfferListResponse {
  items: OfferSummary[];
  total: number;
  limit: number;
  offset: number;
}

/**
 * GET /offers/{id}/matches (backend/app/services/matching.py).
 * Deterministic scoring: required 60 / preferred 15 / languages 15 /
 * experience 5 / education 5, renormalised over present components.
 */
export interface OfferMatchLanguage {
  language: string;
  lang_iso: string | null;
  requirement: string;
  level_required: string | null;
  candidate_present: boolean;
  candidate_level: string | null;
  /** Null for non-required languages (informational only). */
  credit: number | null;
  met: boolean | null;
}

export interface OfferMatchUnknownHint {
  unknown: string;
  candidate_raw: string;
}

/** One offer requirement and the winning piece of candidate evidence. */
export interface OfferMatchEvidence {
  requirement: string;
  kind: string;
  source_ref: string;
  /** mean of the top-k cosines, before calibration */
  score: number;
  /** calibrated to [0, 1] with the frozen per-kind lo/hi */
  coverage: number;
  evidenced: boolean;
  evidence: string;
  evidence_ref: string;
}

export interface OfferMatchBreakdown {
  required_matched: string[];
  required_matched_via_text: string[];
  required_missing: string[];
  preferred_matched: string[];
  preferred_matched_via_text: string[];
  preferred_missing: string[];
  other_matched: string[];
  unknown_hints: OfferMatchUnknownHint[];
  languages: OfferMatchLanguage[];
  experience: {
    offer_min_years: number | null;
    candidate_years: number;
    basis: string;
    met: boolean | null;
  };
  education: {
    offer_min: string | null;
    candidate_level: string | null;
    credit: number | null;
    met: boolean | null;
  };
  /** empty when the response fell back to matching-1.1 */
  semantic: OfferMatchEvidence[];
  semantic_score: number | null;
}

export interface OfferMatch {
  document_id: string;
  parse_id: string;
  full_name: string;
  city: string | null;
  country_iso: string | null;
  score: number;
  breakdown: OfferMatchBreakdown;
}

/** One ranked offer from GET /profiles/{parse_id}/matches. */
export interface ProfileOfferMatch {
  offer_id: string;
  title: string | null;
  company: string | null;
  contract: string | null;
  location: string | null;
  needs_review: boolean;
  score: number;
  breakdown: OfferMatchBreakdown;
}

export interface ProfileOfferMatchesResponse {
  parse_id: string;
  scoring_version: string;
  /** false when the profile or any scored offer is missing current embeddings */
  semantic_available: boolean;
  /** ready | no_offers | offer_has_no_requirements | ... */
  semantic_status: string;
  /** Set when an offer blocked the 2.0 gate; null for profile-side reasons. */
  semantic_blocker_offer_id: string | null;
  offers_scored: number;
  total: number;
  limit: number;
  offset: number;
  min_score: number | null;
  matches: ProfileOfferMatch[];
}

export interface OfferMatchesResponse {
  offer_id: string;
  scoring_version: string;
  /** false when any candidate or the offer is missing current embeddings */
  semantic_available: boolean;
  /** ready | offer_has_no_requirements | offer_chunks_not_synced | ... */
  semantic_status: string;
  offer_needs_review: boolean;
  profiles_scored: number;
  unscored_unknown_skills: string[];
  required_skills: string[];
  preferred_skills: string[];
  other_skills: string[];
  total: number;
  limit: number;
  offset: number;
  min_score: number | null;
  matches: OfferMatch[];
}

export interface Registries {
  extractors: string[];
  parsers: string[];
  repositories: string[];
  document_statuses: string[];
}

/**
 * GET /profiles (backend/app/services/profiles.py::search_profiles).
 * The route has no response_model, so these are read from the dict it builds.
 */

export type ExperienceKind = "internship" | "fulltime" | "alternance" | "unknown";

export const EXPERIENCE_KINDS: readonly ExperienceKind[] = [
  "internship",
  "fulltime",
  "alternance",
  "unknown",
];

export type DegreeLevel = "bac" | "bac+2" | "bac+3" | "bac+5" | "phd" | "unknown";

export const DEGREE_LEVELS: readonly DegreeLevel[] = [
  "bac",
  "bac+2",
  "bac+3",
  "bac+5",
  "phd",
  "unknown",
];

export type CefrLevel = "A1" | "A2" | "B1" | "B2" | "C1" | "C2";

export const CEFR_LEVELS: readonly CefrLevel[] = ["A1", "A2", "B1", "B2", "C1", "C2"];

export type SkillsMode = "any" | "all";

export interface ProfileLanguageItem {
  lang_iso: string | null;
  cefr: string | null;
  level_raw: string | null;
}

/** One row of the ``gaps`` jsonb column (normalize.compute_gaps). */
export interface ProfileGap {
  start: string;
  end: string;
  months: number;
}

export interface ProfileItem {
  document_id: string;
  parse_id: string;
  full_name: string | null;
  email: string | null;
  phone_e164: string | null;
  /** stored as ``profiles.city_norm``: normalized, usually lower case */
  city: string | null;
  country_iso: string | null;
  /** true when the country was derived from the city, not read from the CV */
  country_inferred: boolean | null;
  linkedin_url: string | null;
  github_url: string | null;
  exp_months_total: number | null;
  exp_months_internship: number | null;
  exp_months_fulltime: number | null;
  last_end_date: string | null;
  availability_date: string | null;
  is_currently_employed: boolean | null;
  gap_months_max: number | null;
  /** jsonb array; the shape above is what compute_gaps emits today */
  gaps: ProfileGap[] | null;
  /** jsonb blob: education_missing, dates_parsed_ratio, year_only_rule_used today */
  quality: Record<string, unknown> | null;
  skills: string[];
  languages: ProfileLanguageItem[];
  degree_levels: string[];
  /** CV domain classifier output; null when the classifier was unavailable/off. */
  field: string | null;
  field_score: number | null;
}

export interface ProfileListResponse {
  items: ProfileItem[];
  total: number;
  page: number;
  page_size: number;
}

/** GET /documents/{document_id}/duplicates (services/profiles.py::find_duplicates). */
export type DuplicateMatch = "email" | "phone";

export interface DuplicateItem {
  document_id: string;
  original_filename: string;
  status: DocumentStatus;
  received_at: string | null;
  matched_on: DuplicateMatch[];
}

export interface DuplicatesResponse {
  items: DuplicateItem[];
}
