"""Hybrid offer parser: LLM extraction first, deterministic validation.

The LLM reads the ad and returns every field verbatim; code then verifies
each value against the normalised, PII-redacted text, normalises money,
contracts, degrees and languages, and maps raw skills through the
``skills`` dictionary. The deterministic parser still runs on the same
text: it fills fields the model missed and provides a second opinion, but
a *verified* LLM value wins, because the model understands the ad layout
(labels, Markdown, prose sections) without per-format regexes.

Every LLM value must be grounded in the ad. A value that cannot be found
is dropped with ``llm_evidence_failed:<field>``; an unverified model can
never invent a title, salary or skill. When Ollama is unreachable or the
answer is invalid/truncated, the parser degrades to the deterministic
result exactly like the CV hybrid parser.

NuExtract 3 is prompted with its native template (``templates/offer.json``)
because that is what the model is trained on; other models get the same
shape through an explicit JSON schema and system prompt.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from ._hybrid.config import DEFAULT_MODEL, OLLAMA_BASE_URL
from ._hybrid.llm_sections import build_nuextract3_messages, load_template
from ._hybrid.ollama import (
    OllamaChatClient,
    OllamaError,
    extract_json,
    prompt_style_for,
)
from ._offer_norm import (
    SkillDictionary,
    _degree_rank,
    canonical_language,
    classify_remote,
    fold,
    language_level,
    parse_degree,
    parse_salary_details,
    seniority_from_years,
)
from .offer_parser import (
    DeterministicOfferParser,
    _STOPWORDS,
    extract_contract,
    extract_contract_terms,
    refresh_presence,
    split_sections,
)
from .offer_skills import bucket_verdicts, classify_section_skills

_OFFER_TEMPLATE = "offer"
PROMPT_VERSION = "offer-v2"

# Flat shape shared by the NuExtract template and the generic JSON schema.
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "company": {"type": "string"},
        "location": {"type": "string"},
        "remote": {"type": "string"},
        "seniority": {"type": "string"},
        "contract": {"type": "string"},
        "salary": {"type": "string"},
        "experience_min_years": {"type": "string"},
        "experience_max_years": {"type": "string"},
        "education_level": {"type": "string"},
        "description": {"type": "string"},
        "responsibilities": {"type": "array", "items": {"type": "string"}},
        "benefits": {"type": "array", "items": {"type": "string"}},
        "languages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "language": {"type": "string"},
                    "level": {"type": "string"},
                    "requirement": {"type": "string"},
                },
                "required": ["language", "level", "requirement"],
            },
        },
        "required_skills": {"type": "array", "items": {"type": "string"}},
        "preferred_skills": {"type": "array", "items": {"type": "string"}},
        "other_skills": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "title",
        "company",
        "location",
        "remote",
        "seniority",
        "contract",
        "salary",
        "experience_min_years",
        "experience_max_years",
        "education_level",
        "description",
        "responsibilities",
        "benefits",
        "languages",
        "required_skills",
        "preferred_skills",
        "other_skills",
    ],
}

SYSTEM_PROMPT = (
    "You extract structured fields from one job advertisement and answer "
    "with one JSON object only — no prose, no markdown.\n"
    "Rules:\n"
    "- Copy every value verbatim from the ad. Never invent, translate or "
    "rephrase.\n"
    "- Missing scalar -> \"\"; missing list -> [].\n"
    "- title/company/location: the clean value only, without labels such as "
    "\"Poste :\" or \"Société :\".\n"
    "- remote: exactly \"onsite\", \"hybrid\" or \"remote\" from the ad's "
    "wording. \"hybrid\" when work mixes office and remote (e.g. \"2 days "
    "remote per week\", \"télétravail partiel\"); \"remote\" when fully / "
    "100% remote or remote-first with no regular office presence; "
    "\"onsite\" when on-site / in office only.\n"
    "- seniority: only an explicit seniority word (junior, senior, lead...). "
    "Never infer it from years of experience; \"\" when not stated.\n"
    "- contract: the contract wording exactly as written (e.g. \"CDD 12 mois\").\n"
    "- salary: the full salary wording exactly as written, including "
    "currency and period.\n"
    "- experience_min_years/experience_max_years: digits only, \"\" when not "
    "stated.\n"
    "- education_level: the degree wording exactly as written, keeping "
    "alternatives together (\"Bachelor's or Master's\", \"Bac+3 à Bac+5\").\n"
    "- description: the main prose description, verbatim.\n"
    "- responsibilities: one item per mission bullet or mission sentence.\n"
    "- benefits: one item per perk (mutuelle, prime, formation, remote...).\n"
    "- languages: one object per language. requirement is exactly "
    "\"required\", \"preferred\", \"excluded\" or \"unspecified\". A language "
    "only mentioned as not requested is \"excluded\".\n"
    "- skills: raw names exactly as written, classified as required, "
    "preferred or other. Do not canonicalise or translate them.\n"
    "- Skill buckets: \"required\" = must-have skills (requirements/profile/"
    "must-have sections or marked required); \"preferred\" = nice-to-have/"
    "bonus/atout/preferred sections or marked preferred; \"other\" = skills "
    "only mentioned elsewhere (e.g. tools used in responsibilities). A "
    "heading governs its whole list unless a sentence says otherwise. "
    "Every skill belongs to exactly one bucket — never repeat a skill.\n"
    "- Keep multi-word technical names as one item (\"data warehousing\", "
    "\"dimensional modeling\", \"Apache Kafka\"); never split them and "
    "never return generic words alone (programming, experience, knowledge).\n"
    "- A marker applies only to the skill next to it: in \"SQL (PostgreSQL "
    "de préférence)\" only PostgreSQL is preferred.\n"
)

_SCALAR_FIELDS = ("title", "company", "location", "remote", "seniority")

_SENIORITY_TOKENS = frozenset(
    {
        "stagiaire", "intern", "junior", "senior", "lead", "principal",
        "manager", "debutant", "confirme", "entry",
    }
)

_LANGUAGE_REQUIREMENTS = {"required", "preferred", "excluded", "unspecified"}
# Models sometimes answer with the ad's own wording instead of the enum.
_REQUIREMENT_ALIASES = {
    "required": "required",
    "obligatoire": "required",
    "requis": "required",
    "exige": "required",
    "indispensable": "required",
    "must have": "required",
    "preferred": "preferred",
    "souhaite": "preferred",
    "apprecie": "preferred",
    "un plus": "preferred",
    "atout": "preferred",
    "nice to have": "preferred",
    "excluded": "excluded",
    "non demande": "excluded",
    "pas demande": "excluded",
    "not required": "excluded",
    "unspecified": "unspecified",
}
_HF = re.compile(r"\s*\((?:h/f|f/h|m/f|f/m)\)\s*", re.IGNORECASE)
_LABEL_LINE = re.compile(r"^\s*([^:]{2,40}):\s*(.+)$")
# Generic metadata labels used only to clean a copied header line. This is
# not an extraction rule: the model still reads the ad; the cleaner just
# removes a leading key when the model returned "Label : value".
_LABEL_WORDS = {
    "poste", "titre", "intitule", "intitule du poste", "titre du poste",
    "societe", "entreprise", "employeur", "lieu", "localisation",
    "salaire", "remuneration", "contrat", "offre d emploi", "offre",
    "job title", "title", "company", "location", "salary", "contract",
}
_MAX_UNKNOWN_WORDS = 6


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", fold(text or "")))


def _digits(text: str) -> list[str]:
    return re.findall(r"\d+", text or "")


def _as_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _value_of(item: Any) -> str:
    """Value from a plain string or a ``{value/raw/text, quote}`` object."""
    if isinstance(item, dict):
        for key in ("value", "text", "raw", "display"):
            text = _as_str(item.get(key))
            if text:
                return text
        return ""
    return _as_str(item)


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        return int(match.group(0)) if match else None
    return None


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, (list, tuple)):
        return []
    items: list[str] = []
    for item in value:
        text = _value_of(item)
        if text and text not in items:
            items.append(text)
    return items


def _skill_raws(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, (list, tuple)):
        return []
    raws: list[str] = []
    for item in value:
        if isinstance(item, dict):
            text = _as_str(item.get("raw")) or _value_of(item)
        else:
            text = _as_str(item)
        if text and text not in raws:
            raws.append(text)
    return raws


def _agree(first: str, second: str) -> bool:
    a, b = fold(first), fold(second)
    return bool(a and b and (a == b or a in b or b in a))


def _digits_agree(first: str, second: str) -> bool:
    a, b = _digits(first), _digits(second)
    return bool(a) and (
        a == b or a[: len(b)] == b or b[: len(a)] == a
    )


def _clean_label(value: str) -> str:
    """Drop a leading metadata key ("Société : ...") when one was copied."""
    text = (value or "").strip()
    match = _LABEL_LINE.match(text)
    if match and fold(match.group(1)).strip() in _LABEL_WORDS:
        return match.group(2).strip()
    return text


class OfferHybridParser:
    """LLM-first offer parser with deterministic verification."""

    name = "offer_hybrid"
    version = "0.4"

    def __init__(
        self,
        *,
        model: str = "",
        base_url: str = OLLAMA_BASE_URL,
        client: Any | None = None,
        prompt_style: str | None = None,
        capture_raw: bool = False,
    ) -> None:
        # Debug: keep the model's raw answer in meta.llm_raw so a bad
        # parse can be diagnosed without re-running the model.
        self.capture_raw = capture_raw
        self.last_raw = ""
        self.model = model or DEFAULT_MODEL
        if prompt_style is not None:
            self.style = prompt_style
        elif client is not None:
            # A supplied client is a chat client driven by the JSON schema;
            # template-style fakes can opt in explicitly.
            self.style = "default"
        else:
            self.style = prompt_style_for(self.model)
        self.client = client or OllamaChatClient(
            model=self.model,
            base_url=base_url,
            num_predict=2048,
            think=False,
        )

    # -- LLM call ----------------------------------------------------------

    def _extract(self, clean_text: str) -> tuple[dict[str, Any] | None, str | None]:
        """Return (llm_dict, None) or (None, warning_code). One retry."""
        if self.style == "nuextract3":
            messages = build_nuextract3_messages(
                load_template(_OFFER_TEMPLATE), clean_text
            )
            call = lambda: self.client.chat(  # noqa: E731
                messages, format_json=True
            )
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": clean_text},
            ]
            call = lambda: self.client.chat(  # noqa: E731
                messages, format_schema=SCHEMA
            )

        warning: str | None = "llm_unavailable"
        for attempt in range(2):
            try:
                response = call()
            except OllamaError:
                warning = "llm_unavailable"
                continue
            except Exception:  # noqa: BLE001 - a bad client must not crash ingestion
                warning = "llm_unavailable"
                continue
            if getattr(response, "done_reason", "") == "length":
                warning = "llm_truncated"
                # One retry with a doubled budget, then give up: a cut-off
                # answer would otherwise parse as confident nonsense.
                try:
                    self.client.num_predict = int(self.client.num_predict) * 2  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001
                    pass
                continue
            content = getattr(response, "content", "") or ""
            self.last_raw = content
            data, error = extract_json(content)
            if isinstance(data, dict):
                return data, None
            warning = "llm_invalid_json"
        return None, warning

    # -- normalisation -----------------------------------------------------

    @staticmethod
    def _normalise(data: dict[str, Any]) -> dict[str, Any]:
        """Map template output (and legacy schema output) to one shape."""
        experience = data.get("experience")
        if not isinstance(experience, dict):
            experience = {}
        min_years = _int_or_none(
            data.get("experience_min_years", experience.get("min_years"))
        )
        max_years = _int_or_none(
            data.get("experience_max_years", experience.get("max_years"))
        )

        languages: list[dict[str, str]] = []
        raw_languages = data.get("languages")
        if isinstance(raw_languages, (list, tuple)):
            for item in raw_languages:
                if isinstance(item, dict):
                    languages.append(
                        {
                            "language": _as_str(item.get("language")),
                            "level": _as_str(item.get("level")),
                            "requirement": _as_str(item.get("requirement")),
                        }
                    )
                elif isinstance(item, str) and item.strip():
                    languages.append(
                        {"language": item.strip(), "level": "", "requirement": ""}
                    )

        return {
            "title": _value_of(data.get("title")),
            "company": _value_of(data.get("company")),
            "location": _value_of(data.get("location")),
            "remote": _value_of(data.get("remote")),
            "seniority": _value_of(data.get("seniority")),
            "contract": _value_of(data.get("contract")),
            "salary": _value_of(data.get("salary")),
            "experience": {"min_years": min_years, "max_years": max_years},
            "education_level": _value_of(data.get("education_level")),
            "description": _value_of(data.get("description")),
            "responsibilities": _strings(data.get("responsibilities")),
            "benefits": _strings(data.get("benefits")),
            "languages": languages,
            "skills": {
                "required": _skill_raws(data.get("required_skills")),
                "preferred": _skill_raws(data.get("preferred_skills")),
                "other": _skill_raws(data.get("other_skills")),
            },
        }

    # -- evidence verification --------------------------------------------

    @staticmethod
    def _verified_text(value: str, clean_folded: str) -> bool:
        """True only when the value itself occurs in the ad."""
        folded = fold(value)
        return bool(folded) and folded in clean_folded

    @staticmethod
    def _verified(value: str, clean_folded: str) -> bool:
        """True when the value (or every digit group) is in the ad."""
        if not value:
            return False
        folded = fold(value)
        if folded and folded in clean_folded:
            return True
        digits = _digits(value)
        return bool(digits) and all(d in clean_folded for d in digits)

    @staticmethod
    def _canonicalise_skills(
        raws: list[str], dictionary: SkillDictionary, clean: str
    ) -> tuple[list[str], list[str], int]:
        """Map raw skills; return (canonicals, unknowns, dropped).

        A raw skill must be grounded in the ad: either its own wording occurs
        there, or it names a canonical that the ad spells through an alias
        (``PostgreSQL`` for ``Postgres``). Anything else is an invention and
        is dropped, counted in ``dropped`` so the caller can warn.
        """
        clean_folded = fold(clean)
        ad_matches = dictionary.find(clean)
        ad_canonicals = {match.canonical for match in ad_matches}
        ad_canonical_keys = {fold(name): name for name in ad_canonicals}
        canonicals: list[str] = []
        unknowns: list[str] = []
        dropped = 0
        for raw in raws:
            folded = fold(raw)
            if not folded or folded in _STOPWORDS:
                continue
            matches = dictionary.find(raw)
            matched = list(dict.fromkeys(match.canonical for match in matches))
            if matched:
                grounded = [
                    canonical
                    for canonical in matched
                    if canonical in ad_canonicals or folded in clean_folded
                ]
                if not grounded:
                    dropped += 1
                    continue
                for canonical in grounded:
                    if canonical not in canonicals:
                        canonicals.append(canonical)
                continue
            if folded in ad_canonical_keys:
                canonical = ad_canonical_keys[folded]
                if canonical not in canonicals:
                    canonicals.append(canonical)
                continue
            if folded not in clean_folded or len(folded.split()) > _MAX_UNKNOWN_WORDS:
                dropped += 1
                continue
            if folded not in unknowns:
                unknowns.append(folded)
        return canonicals, unknowns, dropped

    @staticmethod
    def _languages(
        llm_items: list[dict[str, str]],
        regex_languages: list[dict[str, Any]],
        clean: str,
    ) -> list[dict[str, str]] | None:
        """Verified language requirements, with regex as level fallback."""
        if not llm_items:
            return None
        folded = fold(clean)
        regex_by_name = {
            fold(str(item.get("language") or "")): item for item in regex_languages
        }
        result: dict[str, dict[str, str]] = {}
        for item in llm_items:
            language = canonical_language(item.get("language", ""))
            if not language or fold(language) not in folded:
                continue
            fallback = regex_by_name.get(fold(language), {})
            raw_level = item.get("level", "")
            level, level_source = language_level(raw_level)
            if not level:
                level = str(fallback.get("level") or "")
                level_source = str(fallback.get("level_source") or "")
            requirement = _REQUIREMENT_ALIASES.get(
                fold(item.get("requirement", "")), ""
            )
            if not requirement:
                requirement = str(
                    fallback.get("requirement") or "unspecified"
                ).lower()
            if requirement not in _LANGUAGE_REQUIREMENTS:
                requirement = "unspecified"
            result[language] = {
                "language": language,
                "level": level,
                "level_source": level_source,
                "requirement": requirement,
                "raw": str(fallback.get("raw") or language),
            }
        return list(result.values()) or None

    # -- merge -------------------------------------------------------------

    def parse(
        self,
        text: str,
        *,
        dictionary: SkillDictionary,
        degree_rows: Iterable[tuple[str, str, int]] = (),
    ) -> dict[str, Any]:
        regex_result = DeterministicOfferParser().parse(
            text, dictionary=dictionary, degree_rows=degree_rows
        )
        regex_offer: dict[str, Any] = regex_result["offer"]
        regex_meta: dict[str, Any] = regex_result["meta"]
        # Stored raw_text is the normalised, PII-redacted text — exactly
        # what the LLM (and quote verification) must see. Nothing else.
        clean = str(regex_offer.get("raw_text") or "")
        clean_folded = fold(clean)

        llm_data, llm_warning = self._extract(clean)
        if llm_data is None:
            meta = dict(regex_meta)
            meta["parser_name"] = self.name
            meta["parser_version"] = self.version
            meta["model"] = self.model
            meta["prompt_version"] = PROMPT_VERSION
            if self.capture_raw:
                meta["llm_raw"] = self.last_raw
            extra = [llm_warning or "llm_unavailable"]
            meta["warnings"] = list(dict.fromkeys([*meta["warnings"], *extra]))
            if "llm" not in meta["needs_review"]:
                meta["needs_review"] = [*meta["needs_review"], "llm"]
            meta["source_by_field"] = self._regex_sources(regex_offer)
            offer = dict(regex_offer)
            offer["warnings"] = list(meta["warnings"])
            offer["parser_version"] = self.version
            return {"offer": offer, "meta": meta}

        llm = self._normalise(llm_data)
        offer, sources, review, warnings = self._merge(
            regex_offer, llm, clean_folded, dictionary, degree_rows
        )

        meta = dict(regex_meta)
        meta["parser_name"] = self.name
        meta["parser_version"] = self.version
        meta["model"] = self.model
        meta["prompt_version"] = PROMPT_VERSION
        if self.capture_raw:
            meta["llm_raw"] = self.last_raw
        # The LLM may have filled fields the regex pass reported as missing;
        # recompute those flags against the merged values instead of copying
        # the regex verdict (it would flag correct fields for review).
        merged_warnings, base_review = refresh_presence(
            [*regex_meta["warnings"], *warnings], offer
        )
        meta["warnings"] = merged_warnings
        # Confidence gating: any rejected LLM value, disagreement, bucket
        # override or leftover unknown skill goes to human review instead
        # of silently entering matching.
        gated_review = list(review)
        for warning in merged_warnings:
            if warning.startswith("llm_evidence_failed:"):
                field = warning.split(":", 1)[1].split(".")[0]
                gated_review.append("skills" if field.startswith("skills") else field)
            elif warning.startswith("regex_disagreement:"):
                field = warning.split(":")[1]
                gated_review.append("skills" if field == "skill" else field)
            elif warning.startswith("skill_bucket_overridden:"):
                gated_review.append("skills")
        if offer.get("unknown_skills"):
            gated_review.append("unknown_skills")
        meta["needs_review"] = list(
            dict.fromkeys([*base_review, *gated_review])
        )
        meta["source_by_field"] = sources
        offer["warnings"] = list(meta["warnings"])
        offer["parser_version"] = self.version
        return {"offer": offer, "meta": meta}

    def _merge(
        self,
        regex_offer: dict[str, Any],
        llm: dict[str, Any],
        clean_folded: str,
        dictionary: SkillDictionary,
        degree_rows: Iterable[tuple[str, str, int]],
    ) -> tuple[dict[str, Any], dict[str, str], list[str], list[str]]:
        offer = dict(regex_offer)
        sources: dict[str, str] = {}
        review: list[str] = []
        warnings: list[str] = []

        # Scalars: a verified LLM value wins; regex fills gaps.
        # ``remote`` is handled separately below as an enum.
        for field in _SCALAR_FIELDS:
            if field == "remote":
                continue
            rv = _as_str(regex_offer.get(field))
            lv = _as_str(llm.get(field))
            if field in ("title", "company"):
                lv = _clean_label(lv)
            if field == "title":
                lv = _HF.sub(" ", lv).strip()
            verified = bool(lv) and self._verified_text(lv, clean_folded)
            if field == "seniority" and verified:
                verified = bool(_tokens(lv) & _SENIORITY_TOKENS)
            if verified:
                offer[field] = lv
                agrees = bool(rv) and _agree(rv, lv)
                sources[field] = "both" if agrees else "llm"
                if rv and not agrees:
                    warnings.append(f"regex_disagreement:{field}")
                    review.append(field)
            else:
                if lv:
                    warnings.append(f"llm_evidence_failed:{field}")
                offer[field] = rv
                sources[field] = "regex" if rv else "unknown"

        # Remote: an enum decided deterministically (hybrid before
        # remote); the model's wording is classified into the same enum
        # and only used when the ad gives the detector nothing.
        raw_remote_llm = _as_str(llm.get("remote"))
        remote_raw_for_evidence = ""
        det_remote, det_remote_raw = classify_remote(offer.get("raw_text") or "")
        llm_remote_mode, _ = (
            classify_remote(raw_remote_llm) if raw_remote_llm else ("", "")
        )
        if det_remote:
            offer["remote"] = det_remote
            remote_raw_for_evidence = det_remote_raw or raw_remote_llm
            if llm_remote_mode and llm_remote_mode != det_remote:
                warnings.append("regex_disagreement:remote")
                review.append("remote")
            elif raw_remote_llm and not llm_remote_mode:
                if not self._verified_text(raw_remote_llm, clean_folded):
                    warnings.append("llm_evidence_failed:remote")
                    review.append("remote")
            sources["remote"] = (
                "both" if llm_remote_mode == det_remote else "regex"
            )
        elif llm_remote_mode:
            remote_raw_for_evidence = raw_remote_llm
            if self._verified_text(raw_remote_llm, clean_folded) or (
                fold(llm_remote_mode) in clean_folded
                or fold(raw_remote_llm) in clean_folded
            ):
                offer["remote"] = llm_remote_mode
                sources["remote"] = "llm"
            else:
                warnings.append("llm_evidence_failed:remote")
                review.append("remote")
                offer["remote"] = ""
                sources["remote"] = "unknown"
        else:
            if raw_remote_llm:
                warnings.append("llm_evidence_failed:remote")
                review.append("remote")
            offer["remote"] = _as_str(regex_offer.get("remote"))
            sources["remote"] = "regex" if offer["remote"] else "unknown"

        # Contract: keep the type canonical (cdi/cdd/...), not a whole
        # conditions line; the model's raw wording stays in evidence.
        raw_contract = _as_str(llm.get("contract"))
        rv_contract = _as_str(regex_offer.get("contract"))
        if raw_contract and self._verified_text(raw_contract, clean_folded):
            contract_type = extract_contract(raw_contract)
            offer["contract"] = contract_type or raw_contract
            agrees = bool(rv_contract) and rv_contract == offer["contract"]
            sources["contract"] = "both" if agrees else "llm"
            if rv_contract and not agrees:
                warnings.append("regex_disagreement:contract")
                review.append("contract")
        else:
            if raw_contract:
                warnings.append("llm_evidence_failed:contract")
            offer["contract"] = rv_contract
            sources["contract"] = "regex" if rv_contract else "unknown"

        # Contract terms: every detected term, deterministic order first.
        det_terms = list(regex_offer.get("contract_terms") or [])
        if not det_terms:
            det_terms = extract_contract_terms(str(offer.get("raw_text") or ""))
        llm_terms = (
            extract_contract_terms(raw_contract)
            if raw_contract and self._verified_text(raw_contract, clean_folded)
            else []
        )
        offer["contract_terms"] = list(
            dict.fromkeys([*det_terms, *llm_terms])
        )

        # Salary: keep the display exactly as written, add numeric details.
        raw_salary = llm.get("salary", "")
        rv_salary = _as_str(regex_offer.get("salary"))
        if raw_salary and self._verified(raw_salary, clean_folded):
            offer["salary"] = raw_salary
            agrees = bool(rv_salary) and _digits_agree(rv_salary, raw_salary)
            sources["salary"] = "both" if agrees else "llm"
            if rv_salary and not agrees:
                warnings.append("regex_disagreement:salary")
                review.append("salary")
        else:
            if raw_salary:
                warnings.append("llm_evidence_failed:salary")
            offer["salary"] = rv_salary
            sources["salary"] = "regex" if rv_salary else "unknown"

        # Experience: combine both sides, LLM first.
        regex_exp = regex_offer.get("experience") or {}
        llm_exp = llm.get("experience") or {}
        rv_min = _int_or_none(regex_exp.get("min_years"))
        rv_max = _int_or_none(regex_exp.get("max_years"))
        lv_min = _int_or_none(llm_exp.get("min_years"))
        lv_max = _int_or_none(llm_exp.get("max_years"))
        merged_min = lv_min if lv_min is not None else rv_min
        merged_max = lv_max if lv_max is not None else rv_max
        offer["experience"] = {"min_years": merged_min, "max_years": merged_max}
        if lv_min is not None or lv_max is not None:
            sources["experience"] = (
                "both"
                if rv_min is not None or rv_max is not None
                else "llm"
            )
            if (
                (rv_min is not None or rv_max is not None)
                and (rv_min != lv_min or rv_max != lv_max)
            ):
                warnings.append("regex_disagreement:experience")
                review.append("experience")
        else:
            sources["experience"] = (
                "regex"
                if rv_min is not None or rv_max is not None
                else "unknown"
            )

        offer["seniority_inferred"] = seniority_from_years(merged_min, merged_max)

        # Education: map the model's wording through the degree table.
        regex_level = regex_offer.get("education_level") or {}
        llm_level_raw = llm.get("education_level", "")
        llm_degree = (
            parse_degree(llm_level_raw, degree_rows) if llm_level_raw else None
        )
        # A truncated LLM wording ("Master's") must not collapse a wider
        # deterministic range ("Bachelor's or Master's") to one level.
        det_range_wider = False
        if llm_degree is not None and regex_level.get("min") and regex_level.get("max"):
            det_min = _degree_rank(str(regex_level["min"]))
            det_max = _degree_rank(str(regex_level["max"]))
            llm_min = _degree_rank(llm_degree.level_min or llm_degree.level_max)
            llm_max = _degree_rank(llm_degree.level_max or llm_degree.level_min)
            regex_raw = str((regex_offer.get("education") or [""])[0])
            det_range_wider = (
                det_min <= llm_min
                and det_max >= llm_max
                and (det_min < llm_min or det_max > llm_max)
                and bool(llm_level_raw)
                and fold(llm_level_raw) in fold(regex_raw)
            )
        if det_range_wider:
            offer["education_level"] = {
                "min": regex_level.get("min", ""),
                "max": regex_level.get("max", ""),
            }
            sources["education_level"] = "regex"
            warnings.append("regex_disagreement:education_level")
            review.append("education_level")
        elif llm_degree is not None and (llm_degree.level_min or llm_degree.level_max):
            offer["education_level"] = {
                "min": llm_degree.level_min,
                "max": llm_degree.level_max,
            }
            if self._verified_text(llm_level_raw, clean_folded):
                offer["education"] = [llm_level_raw]
            agrees = (
                llm_degree.level_min == regex_level.get("min")
                and llm_degree.level_max == regex_level.get("max")
            )
            sources["education_level"] = "both" if agrees else "llm"
        else:
            if llm_level_raw:
                warnings.append("llm_education_unmapped")
            sources["education_level"] = (
                "regex" if regex_level.get("min") else "unknown"
            )

        # Description / responsibilities / benefits from the model.
        raw_description = llm.get("description", "")
        rv_description = _as_str(regex_offer.get("description"))
        if raw_description and self._verified_text(
            raw_description, clean_folded
        ):
            offer["description"] = raw_description
            sources["description"] = (
                "both"
                if rv_description and _agree(rv_description, raw_description)
                else "llm"
            )
        else:
            if raw_description:
                warnings.append("llm_evidence_failed:description")
            sources["description"] = (
                "regex" if rv_description else "unknown"
            )

        def verified_list(values: list[str], field: str) -> list[str]:
            kept = [
                value
                for value in values
                if value and self._verified_text(value, clean_folded)
            ]
            if len(kept) < len(values):
                warnings.append(f"llm_evidence_failed:{field}")
            return kept

        llm_responsibilities = verified_list(
            llm.get("responsibilities", []), "responsibilities"
        )
        regex_responsibilities = list(regex_offer.get("responsibilities") or [])
        if llm_responsibilities:
            offer["responsibilities"] = llm_responsibilities
            sources["responsibilities"] = (
                "both" if regex_responsibilities else "llm"
            )
        else:
            offer["responsibilities"] = regex_responsibilities
            sources["responsibilities"] = (
                "regex" if regex_responsibilities else "unknown"
            )

        llm_benefits = verified_list(llm.get("benefits", []), "benefits")
        offer["benefits"] = llm_benefits
        sources["benefits"] = "llm" if llm_benefits else "unknown"

        # Languages: the model understands negation ("l'anglais n'est pas
        # demandé"); regex supplies levels when the model omitted them.
        regex_languages = list(regex_offer.get("languages") or [])
        llm_languages = self._languages(
            llm.get("languages", []), regex_languages, offer.get("raw_text", "")
        )
        if llm_languages is not None:
            offer["languages"] = llm_languages
            sources["languages"] = (
                "both" if regex_languages else "llm"
            )
        else:
            offer["languages"] = regex_languages
            sources["languages"] = (
                "regex" if regex_languages else "unknown"
            )

        # Skills: the section structure decides buckets. The model's
        # bucket is only used when the ad gives no section/marker signal;
        # every deterministic override is warned and sent to review.
        clean_text_for_skills = str(offer.get("raw_text") or "")
        det_sections, _ = split_sections(clean_text_for_skills)
        det_classified = classify_section_skills(
            det_sections, dictionary, stopwords=_STOPWORDS
        )
        verdicts = bucket_verdicts(det_classified)

        llm_required: list[str] = []
        llm_preferred: list[str] = []
        llm_other: list[str] = []
        llm_unknowns: list[str] = []
        for bucket, target in (
            ("required", llm_required),
            ("preferred", llm_preferred),
            ("other", llm_other),
        ):
            canonicals, unknowns, dropped = self._canonicalise_skills(
                llm["skills"].get(bucket, []),
                dictionary,
                str(offer.get("raw_text") or ""),
            )
            if dropped:
                warnings.append(f"llm_evidence_failed:skills.{bucket}")
            target.extend(canonicals)
            llm_unknowns.extend(unknowns)

        def unique(values: Iterable[str]) -> list[str]:
            return list(dict.fromkeys(values))

        merged_required: list[str] = []
        merged_preferred: list[str] = []
        merged_other: list[str] = []
        bucket_targets = {
            "required": merged_required,
            "preferred": merged_preferred,
            "other": merged_other,
        }
        seen_skills: set[str] = set()
        for llm_bucket, llm_bucket_skills in (
            ("required", llm_required),
            ("preferred", llm_preferred),
            ("other", llm_other),
        ):
            for skill in unique(llm_bucket_skills):
                if skill in seen_skills:
                    continue
                seen_skills.add(skill)
                final_bucket = verdicts.get(skill, llm_bucket)
                if final_bucket != llm_bucket:
                    warnings.append(f"skill_bucket_overridden:{skill}")
                    review.append("skills")
                bucket_targets[final_bucket].append(skill)

        regex_required = list(regex_offer.get("required_skills") or [])
        regex_preferred = list(regex_offer.get("preferred_skills") or [])
        regex_other = list(regex_offer.get("other_skills") or [])

        def add_skill(skill: str, bucket: str) -> None:
            existing: str | None = None
            if skill in merged_required:
                existing = "required"
            elif skill in merged_preferred:
                existing = "preferred"
            elif skill in merged_other:
                existing = "other"
            if existing is None:
                bucket_targets[bucket].append(skill)
                return
            if existing == bucket:
                return
            # A section/marker verdict moves the skill even when the
            # model claimed it first — the old code silently discarded
            # the regex's "preferred" verdict in exactly this case.
            if verdicts.get(skill) == bucket:
                bucket_targets[existing].remove(skill)
                bucket_targets[bucket].append(skill)
                warnings.append(f"skill_bucket_overridden:{skill}")
                review.append("skills")
                return
            if existing == "other" and bucket in ("required", "preferred"):
                merged_other.remove(skill)
                bucket_targets[bucket].append(skill)
            warnings.append(f"regex_disagreement:skill:{skill}")
            review.append("skills")

        for skill in regex_required:
            add_skill(skill, "required")
        for skill in regex_preferred:
            add_skill(skill, "preferred")
        for skill in regex_other:
            add_skill(skill, "other")

        known = {
            fold(skill)
            for skill in (*merged_required, *merged_preferred, *merged_other)
        }
        merged_unknowns: list[str] = []
        for item in [
            *(regex_offer.get("unknown_skills") or []),
            *llm_unknowns,
        ]:
            folded = fold(str(item))
            if (
                folded
                and folded not in known
                and folded not in merged_unknowns
            ):
                merged_unknowns.append(folded)
        for skill in (*merged_required, *merged_preferred, *merged_other):
            folded = fold(skill)
            if folded in merged_unknowns:
                merged_unknowns.remove(folded)

        sources["skills.required"] = self._bucket_source(
            merged_required, regex_required, [s for s in llm_required]
        )
        sources["skills.preferred"] = self._bucket_source(
            merged_preferred, regex_preferred, [s for s in llm_preferred]
        )
        sources["skills.other"] = self._bucket_source(
            merged_other, regex_other, [s for s in llm_other]
        )

        offer["required_skills"] = merged_required
        offer["preferred_skills"] = merged_preferred
        offer["other_skills"] = merged_other
        offer["unknown_skills"] = merged_unknowns

        evidence = dict(regex_offer.get("evidence") or {})
        evidence["salary"] = {
            **parse_salary_details(offer.get("salary", "")),
            "value": offer.get("salary", ""),
        }
        if raw_contract:
            evidence["contract"] = {
                "value": offer.get("contract", ""),
                "raw": raw_contract,
            }
        evidence["languages"] = [
            {
                "language": item.get("language", ""),
                "level": item.get("level", ""),
                "level_source": item.get("level_source", ""),
                "requirement": item.get("requirement", "unspecified"),
            }
            for item in (offer.get("languages") or [])
        ]
        evidence["remote"] = {
            "value": offer.get("remote", ""),
            "raw": remote_raw_for_evidence,
            "tier": "verbatim" if remote_raw_for_evidence else "",
        }
        for bucket, merged_bucket in (
            ("required", merged_required),
            ("preferred", merged_preferred),
            ("other", merged_other),
        ):
            det_map = det_classified.get(bucket, {})  # type: ignore[assignment]
            entries: dict[str, Any] = {}
            for skill in merged_bucket:
                hit = det_map.get(skill) if isinstance(det_map, dict) else None
                if hit is not None:
                    entry = hit.to_dict()
                else:
                    entry = {
                        "canonical": skill,
                        "matched": skill,
                        "tier": "llm",
                    }
                entry["bucket"] = bucket
                entries[skill] = entry
            evidence[f"{bucket}_skills"] = entries
        offer["evidence"] = evidence
        return offer, sources, review, warnings

    @staticmethod
    def _bucket_source(
        merged: list[str], regex_bucket: list[str], llm_bucket: list[str]
    ) -> str:
        if not merged:
            return "unknown"
        if regex_bucket and llm_bucket:
            return "both"
        if llm_bucket:
            return "llm"
        return "regex"

    @staticmethod
    def _regex_sources(offer: dict[str, Any]) -> dict[str, str]:
        def present(key: str) -> str:
            value = offer.get(key)
            return "regex" if value else "unknown"

        sources = {field: present(field) for field in _SCALAR_FIELDS}
        sources["contract"] = present("contract")
        sources["salary"] = present("salary")
        sources["description"] = present("description")
        sources["responsibilities"] = (
            "regex" if offer.get("responsibilities") else "unknown"
        )
        sources["benefits"] = "unknown"
        exp = offer.get("experience") or {}
        sources["experience"] = (
            "regex" if exp.get("min_years") is not None or exp.get("max_years") is not None else "unknown"
        )
        level = offer.get("education_level") or {}
        sources["education_level"] = "regex" if level.get("min") else "unknown"
        sources["skills.required"] = "regex" if offer.get("required_skills") else "unknown"
        sources["skills.preferred"] = "regex" if offer.get("preferred_skills") else "unknown"
        sources["skills.other"] = "regex" if offer.get("other_skills") else "unknown"
        sources["languages"] = "regex" if offer.get("languages") else "unknown"
        return sources


def build_offer_parser(
    name: str,
    *,
    model: str = "",
    base_url: str = OLLAMA_BASE_URL,
    client: Any | None = None,
    capture_raw: bool = False,
) -> DeterministicOfferParser | OfferHybridParser:
    """Offer parser registry: ``offer_regex`` (default) or ``offer_hybrid``."""
    if name in ("", "offer_regex", "regex"):
        return DeterministicOfferParser()
    if name == "offer_hybrid":
        return OfferHybridParser(
            model=model, base_url=base_url, client=client, capture_raw=capture_raw
        )
    raise KeyError(name)
