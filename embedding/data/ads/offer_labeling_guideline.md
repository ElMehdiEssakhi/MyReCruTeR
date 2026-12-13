# Offer labeling guideline (draft)

Rules for hand-labeling a raw job ad into the Offer JSON shape. The point is
that two people labeling the same ad make the same choices, not that the label
matches any parser output. **Never use parser output as gold.**

Status: draft. The synthetic ads in `synthetic/` exist only to smoke-test the
rules; replace them with real ads before trusting any absolute score.

## 1. Required vs preferred

- A section header wins: `Compétences requises`, `Profil`, `Prérequis`,
  `Requirements`, `Ce que nous attendons`, `Must have` → required.
  `Compétences appréciées`, `Nice to have`, `Un plus`, `Bonus`, `Atouts`,
  `Preferred` → preferred.
- Markers are a fallback, and they apply to their **clause**, not the whole ad:
  `un plus`, `serait un plus`, `apprécié(e)`, `souhaité(e)`, `atout`,
  `optionnel`, `idéalement`, `de préférence`, `bonus`, `nice to have`,
  `preferred`, `desirable`, `advantageous`, `ideally`, `a plus`.
- A required marker wins over a preferred marker in the same clause
  (`obligatoire`, `requis`, `exigé`, `indispensable`, `required`, `must have`).
- Negation matters: `n'est pas nécessaire`, `non requis`, `not required`,
  `no experience needed` cancels a requirement instead of creating one.

## 2. Years of experience

- `2 à 5 ans`, `2-5 ans`, `2 to 5 years` → `min=2, max=5`.
- `3+ years`, `3 ans minimum`, `minimum 3 ans` → `min=3, max=null`.
- `moins de 3 ans`, `less than 3 years` → `min=null, max=3`.
- `2/3 ans` and `3/5 ans` are **ambiguous**. Keep the raw text, set
  `ambiguous=true`, leave min/max empty. Do not guess.
- `6 mois`, `6 months` is a contract duration, not experience. Do not put it in
  `min_years`/`max_years`.
- A negated sentence (`3/5 ans n'est pas nécessaire`) sets `negated=true` and
  no range.

## 3. Education

- Keep the ad's own string in `education` (verbatim, minus the bullet).
- Normalize a level only when explicit: `Bac+5`, `Master`, `MSc`, `diplôme
  d'ingénieur` → `bac+5`; `Bac+3`, `Licence`, `Bachelor` → `bac+3`;
  `Bac+2`, `BTS`, `DUT` → `bac+2`; `Doctorat`, `PhD` → `phd`; `Bac` → `bac`.
- A range (`Bac+3 à Bac+5`, `Bac+4/Bac+5`) sets `level_min` and `level_max`;
  a `/` range is also `ambiguous=true`.
- `en cours`, `in progress`, `ongoing` sets `in_progress=true`.

## 4. Languages

- Explicit CEFR (`A1`…`C2`) → `level`, `level_source="explicit"`.
- `courant` / `fluent` → `B2`/`C1`, `level_source="inferred"`.
- `professionnel` / `professional` → `B2`, inferred.
- `intermédiaire` / `intermediate` → `B1`, inferred.
- `notions` / `basic` / `débutant` → `A2`, inferred.
- `bilingue` / `natif` / `native` / `maternelle` → `C2`, inferred.
- `obligatoire` / `required` / `exigé` → `requirement="required"`.
- `un plus` / `atout` / `apprécié` / `serait` / `preferred` → `preferred`.
- Inferred levels are kept and flagged; they are not errors.

## 5. Skills

- Match against `embedding/data/skills.json` (canonical + aliases).
- An alias match is valid evidence (`js` → `JavaScript`).
- A skill the dictionary does not know stays in `unknown_skills` as a normalized
  string with `dictionary_status="unknown"`. It is **not** dropped.
- Do not invent a canonical skill from a soft skill (`rigueur`, `autonomie`,
  `sens du service`) or from a responsibility (`gérer une équipe`).

## 6. Responsibilities

- One entry per bullet, verbatim minus the bullet glyph.
- Do not merge across sections.
- Do not include the `À propos` / `About us` paragraph.
- A prose ad with no bullets may leave `responsibilities` empty; do not invent
  bullets by splitting on every comma.

## 7. Evidence and provenance

- Every non-empty field gets an evidence tier: `verbatim`, `alias`, or
  `inferred`.
- `inferred` is kept, not rejected.
- Store the matched snippet (not character offsets in v0.1; offsets are a later
  improvement).

## 8. PII

- Redact emails and phone numbers from the stored ad text before it leaves the
  machine (`[EMAIL]`, `[PHONE]`). Keep the count in `warnings`.
- Recruiter names are personal data too; redact them when a contact line is
  detected, or leave the ad local.

## 9. Do not repair the ad

- Typos, broken bullets, missing sections and mixed languages are data.
- If a field is absent, leave it empty and add a warning. Do not fill it from
  the job title or from another section.

## 10. Evaluation

- Field-level precision/recall/F1, not one global exact match.
- Skill metrics on canonical skills; report the unknown-skill rate separately.
- Coverage is computed over **all** required skills, including unknowns matched
  by text. Dropping unknowns from the denominator inflates the score.
- Keep parser accuracy separate from retrieval quality. Do not tune matching
  weights on parser output that has not been validated.
