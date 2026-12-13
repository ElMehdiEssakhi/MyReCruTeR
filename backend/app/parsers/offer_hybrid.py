"""Hybrid offer parser: deterministic regex plus an LLM, merged by agreement.

The regex parser (``offer_parser.DeterministicOfferParser``) and the LLM
run on the *same* PII-redacted text. Where they agree the value is
accepted with source ``both``; where only one found something it is taken
with that source; where they disagree the regex value is kept (it is
deterministic and quote-free by construction) and the field is flagged
in ``meta.needs_review`` with an ``llm_disagreement:<field>`` warning.
Sources are recorded per field in ``meta.source_by_field``.

The LLM never canonicalises: it returns raw skill strings with a short
verbatim quote each. Code verifies every quote against the ad text
(invented skills/contracts/salaries are dropped with an
``llm_evidence_failed:<field>`` warning), then maps raw skills through
the skill dictionary; unmapped raws stay as folded unknowns, exactly
like the regex parser's.

Failure handling mirrors the CV hybrid parser: Ollama unreachable,
invalid JSON or a truncated answer (``done_reason="length"``) degrades
to the regex result with an ``llm_*`` warning — never an exception into
the pipeline. One retry (with a doubled token budget after truncation).
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from ._hybrid.ollama import OllamaChatClient, OllamaError, extract_json
from ._offer_norm import SkillDictionary, fold, parse_degree
from .offer_parser import DeterministicOfferParser, _STOPWORDS

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "company": {"type": "string"},
        "location": {"type": "string"},
        "remote": {"type": "string"},
        "seniority": {"type": "string"},
        "contract": {
            "type": "object",
            "properties": {
                "value": {"type": "string"},
                "quote": {"type": "string"},
            },
            "required": ["value", "quote"],
        },
        "salary": {
            "type": "object",
            "properties": {
                "value": {"type": "string"},
                "quote": {"type": "string"},
            },
            "required": ["value", "quote"],
        },
        "experience": {
            "type": "object",
            "properties": {
                "min_years": {"type": ["integer", "null"]},
                "max_years": {"type": ["integer", "null"]},
            },
            "required": ["min_years", "max_years"],
        },
        "education_level": {"type": "string"},
        "required_skills": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "raw": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["raw", "quote"],
            },
        },
        "preferred_skills": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "raw": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["raw", "quote"],
            },
        },
    },
    "required": [
        "title",
        "company",
        "location",
        "remote",
        "seniority",
        "contract",
        "salary",
        "experience",
        "education_level",
        "required_skills",
        "preferred_skills",
    ],
}

SYSTEM_PROMPT = (
    "You extract structured fields from a job advertisement and answer with "
    "one JSON object only — no prose, no markdown.\n"
    "Rules:\n"
    "- Copy the contract exactly as written in the ad (e.g. \"CDD 12 mois\").\n"
    "- Give both ends of a salary range exactly as written.\n"
    "- For contract, salary and every skill, include \"quote\": a short "
    "verbatim substring copied from the ad that contains the value.\n"
    "- Skills: output each skill as written in the ad (raw wording). Do not "
    "translate, expand or canonicalise names; code maps them later.\n"
    "- Required vs preferred: indispensable, exigé, requis or obligatoire "
    "means required; un plus, atout, idéalement, de préférence or apprécié "
    "means preferred. A marker applies only to the skill next to it: in "
    "\"SQL (PostgreSQL de préférence)\" only PostgreSQL is preferred.\n"
    "- experience: numeric years only; null when not stated, and null when "
    "the ad says experience is not necessary.\n"
    "- education_level: copy the degree wording exactly (\"Bac+5\", "
    "\"Master\"), or \"\" when absent.\n"
    "- Unknown fields stay \"\" / null / []."
)

_SCALAR_FIELDS = ("title", "company", "location", "remote", "seniority")

_SENIORITY_TOKENS = frozenset(
    {
        "stagiaire", "intern", "junior", "senior", "lead", "principal",
        "manager", "debutant", "confirme", "entry",
    }
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", fold(text or "")))


def _digits(text: str) -> list[str]:
    return re.findall(r"\d+", text or "")


def _as_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _value_quote(item: Any) -> tuple[str, str]:
    if isinstance(item, dict):
        return _as_str(item.get("value")), _as_str(item.get("quote"))
    return _as_str(item), ""


class OfferHybridParser:
    """Regex + LLM offer parser merged by agreement (see module docstring)."""

    name = "offer_hybrid"
    version = "0.1"

    def __init__(
        self,
        *,
        model: str = "",
        base_url: str = "http://localhost:11434",
        client: Any | None = None,
    ) -> None:
        self.model = model or "qwen2.5:7b"
        self.client = client or OllamaChatClient(
            model=self.model, base_url=base_url, num_predict=2048
        )

    # -- LLM call ----------------------------------------------------------

    def _extract(self, clean_text: str) -> tuple[dict[str, Any] | None, str | None]:
        """Return (llm_dict, None) or (None, warning_code). One retry."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": clean_text},
        ]
        warning: str | None = "llm_unavailable"
        for attempt in range(2):
            try:
                response = self.client.chat(messages, format_schema=SCHEMA)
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
            data, error = extract_json(getattr(response, "content", "") or "")
            if isinstance(data, dict):
                return data, None
            warning = "llm_invalid_json"
        return None, warning

    # -- evidence verification + canonicalisation --------------------------

    @staticmethod
    def _verified(contract_or_salary: Any, clean_folded: str) -> tuple[str, str]:
        """(value, quote) if the quote is verbatim in the ad, else ("", "")."""
        value, quote = _value_quote(contract_or_salary)
        if not value or not quote:
            return "", ""
        if fold(quote) not in clean_folded:
            return "", ""
        if fold(value) in fold(quote) or fold(value) in clean_folded:
            return value, quote
        # Salary reformatting ("12 000-16 000 MAD" vs "12 000 - 16 000 MAD"):
        # accept when every digit group of the value appears in the quote.
        digits = _digits(value)
        if digits and all(d in fold(quote) for d in digits):
            return value, quote
        return "", ""

    @staticmethod
    def _verified_skills(
        items: Any, clean_folded: str, warnings: list[str], field: str
    ) -> list[str]:
        raws: list[str] = []
        if not isinstance(items, list):
            return raws
        for item in items:
            if not isinstance(item, dict):
                continue
            raw = _as_str(item.get("raw"))
            quote = _as_str(item.get("quote"))
            if not raw:
                continue
            if (
                not quote
                or fold(quote) not in clean_folded
                or fold(raw) not in clean_folded
            ):
                warnings.append(f"llm_evidence_failed:{field}")
                continue
            raws.append(raw)
        return raws

    @staticmethod
    def _canonicalise(
        raws: list[str], dictionary: SkillDictionary
    ) -> tuple[list[str], list[str]]:
        canonicals: list[str] = []
        unknowns: list[str] = []
        for raw in raws:
            matches = dictionary.find(raw)
            if matches:
                best = max(matches, key=lambda m: (len(m.matched), -m.start))
                if best.canonical not in canonicals:
                    canonicals.append(best.canonical)
                continue
            folded = fold(raw)
            if folded and folded not in _STOPWORDS and folded not in unknowns:
                unknowns.append(folded)
        return canonicals, unknowns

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
            extra = [llm_warning or "llm_unavailable"]
            meta["warnings"] = list(dict.fromkeys([*meta["warnings"], *extra]))
            if "llm" not in meta["needs_review"]:
                meta["needs_review"] = [*meta["needs_review"], "llm"]
            meta["source_by_field"] = self._regex_sources(regex_offer)
            offer = dict(regex_offer)
            offer["warnings"] = list(meta["warnings"])
            offer["parser_version"] = self.version
            return {"offer": offer, "meta": meta}

        offer, sources, review, warnings = self._merge(
            regex_offer, llm_data, clean_folded, dictionary, degree_rows
        )

        meta = dict(regex_meta)
        meta["parser_name"] = self.name
        meta["parser_version"] = self.version
        meta["warnings"] = list(dict.fromkeys([*regex_meta["warnings"], *warnings]))
        meta["needs_review"] = list(
            dict.fromkeys([*regex_meta["needs_review"], *review])
        )
        meta["source_by_field"] = sources
        offer["warnings"] = list(meta["warnings"])
        offer["parser_version"] = self.version
        return {"offer": offer, "meta": meta}

    @staticmethod
    def _regex_sources(offer: dict[str, Any]) -> dict[str, str]:
        def present(key: str) -> str:
            value = offer.get(key)
            return "regex" if value else "unknown"

        sources = {field: present(field) for field in _SCALAR_FIELDS}
        sources["contract"] = present("contract")
        sources["salary"] = present("salary")
        exp = offer.get("experience") or {}
        sources["experience"] = (
            "regex" if exp.get("min_years") is not None or exp.get("max_years") is not None else "unknown"
        )
        level = offer.get("education_level") or {}
        sources["education_level"] = "regex" if level.get("min") else "unknown"
        sources["skills.required"] = "regex" if offer.get("required_skills") else "unknown"
        sources["skills.preferred"] = "regex" if offer.get("preferred_skills") else "unknown"
        sources["languages"] = "regex" if offer.get("languages") else "unknown"
        return sources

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
        llm_quotes: dict[str, str] = {}

        def disagree(field: str) -> None:
            review.append(field)
            warnings.append(f"llm_disagreement:{field}")

        # Plain scalars: equal or containment -> both (longer wins);
        # disjoint -> keep regex, flag. Only one side -> take it.
        for field in _SCALAR_FIELDS:
            rv = _as_str(regex_offer.get(field))
            lv = _as_str(llm.get(field))
            if rv and lv:
                if fold(rv) == fold(lv) or fold(rv) in fold(lv) or fold(lv) in fold(rv):
                    sources[field] = "both"
                    # Title: keep the regex form (it strips "(H/F)" and
                    # contract chunks); elsewhere the fuller wording wins.
                    offer[field] = rv if field == "title" else (lv if len(lv) > len(rv) else rv)
                else:
                    disagree(field)
                    sources[field] = "regex"
                    offer[field] = rv
            elif rv:
                sources[field] = "regex"
                offer[field] = rv
            elif lv:
                # LLM-only scalar: accept only if it is verifiably in the
                # ad. Seniority additionally needs a seniority word — a
                # bare substring check lets "CDI" through as a level.
                seniority_ok = field != "seniority" or bool(
                    _tokens(lv) & _SENIORITY_TOKENS
                )
                if seniority_ok and fold(lv) in clean_folded:
                    sources[field] = "llm"
                    offer[field] = lv
                else:
                    warnings.append(f"llm_evidence_failed:{field}")
                    sources[field] = "unknown"
                    offer[field] = ""
            else:
                sources[field] = "unknown"
                offer[field] = ""

        # Contract: copy exactly when verified; agreement is token-based
        # because regex stores the canonical token ("cdi").
        raw_contract, contract_quote = self._verified(
            llm.get("contract"), clean_folded
        )
        if _as_str(llm.get("contract", {}).get("value") if isinstance(llm.get("contract"), dict) else llm.get("contract")) and not raw_contract:
            warnings.append("llm_evidence_failed:contract")
        rv_contract = _as_str(regex_offer.get("contract"))
        if raw_contract:
            llm_quotes["contract"] = contract_quote
            r_tokens = _tokens(rv_contract)
            l_tokens = _tokens(raw_contract)
            if rv_contract and (r_tokens <= l_tokens or l_tokens <= r_tokens):
                sources["contract"] = "both"
                offer["contract"] = raw_contract
            elif rv_contract:
                disagree("contract")
                sources["contract"] = "regex"
                offer["contract"] = rv_contract
            else:
                sources["contract"] = "llm"
                offer["contract"] = raw_contract
        elif rv_contract:
            sources["contract"] = "regex"
            offer["contract"] = rv_contract
        else:
            sources["contract"] = "unknown"
            offer["contract"] = ""

        # Salary: agreement when the digit groups match or the LLM found
        # the fuller range starting with the regex digits.
        raw_salary, salary_quote = self._verified(llm.get("salary"), clean_folded)
        if _as_str(llm.get("salary", {}).get("value") if isinstance(llm.get("salary"), dict) else llm.get("salary")) and not raw_salary:
            warnings.append("llm_evidence_failed:salary")
        rv_salary = _as_str(regex_offer.get("salary"))
        if raw_salary:
            llm_quotes["salary"] = salary_quote
            r_digits = _digits(rv_salary)
            l_digits = _digits(raw_salary)
            agrees = bool(r_digits) and (
                r_digits == l_digits
                or l_digits[: len(r_digits)] == r_digits
                or r_digits[: len(l_digits)] == l_digits
            )
            if rv_salary and agrees:
                sources["salary"] = "both"
                offer["salary"] = raw_salary
            elif rv_salary:
                disagree("salary")
                sources["salary"] = "regex"
                offer["salary"] = rv_salary
            else:
                sources["salary"] = "llm"
                offer["salary"] = raw_salary
        elif rv_salary:
            sources["salary"] = "regex"
            offer["salary"] = rv_salary
        else:
            sources["salary"] = "unknown"
            offer["salary"] = ""

        # Experience bounds.
        regex_exp = regex_offer.get("experience") or {}
        llm_exp = llm.get("experience") if isinstance(llm.get("experience"), dict) else {}
        merged_exp: dict[str, Any] = {}
        exp_disagreed = False
        for bound in ("min_years", "max_years"):
            rv = regex_exp.get(bound)
            lv = llm_exp.get(bound)
            if isinstance(lv, bool) or not isinstance(lv, int):
                lv = None
            if rv is not None and lv is not None and rv != lv:
                exp_disagreed = True
                merged_exp[bound] = rv
            elif rv is not None:
                merged_exp[bound] = rv
            else:
                merged_exp[bound] = lv
        if exp_disagreed:
            review.append("experience")
            warnings.append("llm_disagreement:experience")
            sources["experience"] = "regex"
        elif regex_exp.get("min_years") is not None or regex_exp.get("max_years") is not None:
            sources["experience"] = (
                "both"
                if llm_exp.get("min_years") is not None or llm_exp.get("max_years") is not None
                else "regex"
            )
        elif llm_exp.get("min_years") is not None or llm_exp.get("max_years") is not None:
            sources["experience"] = "llm"
        else:
            sources["experience"] = "unknown"
        offer["experience"] = merged_exp

        # Education level: map the LLM wording through the same degree
        # parser + DB rows before comparing.
        regex_level = regex_offer.get("education_level") or {}
        llm_level_raw = _as_str(llm.get("education_level"))
        llm_level = parse_degree(llm_level_raw, degree_rows) if llm_level_raw else None
        if llm_level is not None and (llm_level.level_min or llm_level.level_max):
            if regex_level.get("min"):
                if llm_level.level_min == regex_level.get("min") and (
                    not llm_level.level_max
                    or not regex_level.get("max")
                    or llm_level.level_max == regex_level.get("max")
                ):
                    sources["education_level"] = "both"
                else:
                    disagree("education_level")
                    sources["education_level"] = "regex"
            else:
                sources["education_level"] = "llm"
                offer["education_level"] = {
                    "min": llm_level.level_min,
                    "max": llm_level.level_max,
                }
        elif regex_level.get("min"):
            sources["education_level"] = "regex"
        else:
            sources["education_level"] = "unknown"

        # Skills: union with per-skill conflict detection. The regex
        # bucket wins a required<->preferred conflict (flagged); an
        # LLM required/preferred beats a regex "other" mention (flagged).
        merged_required = list(regex_offer.get("required_skills") or [])
        merged_preferred = list(regex_offer.get("preferred_skills") or [])
        merged_other = list(regex_offer.get("other_skills") or [])
        llm_unknowns: list[str] = []
        llm_canonicals: dict[str, set[str]] = {
            "required_skills": set(),
            "preferred_skills": set(),
        }

        for field, target, opposite in (
            ("required_skills", merged_required, merged_preferred),
            ("preferred_skills", merged_preferred, merged_required),
        ):
            verified = self._verified_skills(
                llm.get(field), clean_folded, warnings, f"skills.{field}"
            )
            canonicals, unknowns = self._canonicalise(verified, dictionary)
            llm_unknowns.extend(unknowns)
            llm_canonicals[field] = set(canonicals)
            for skill in canonicals:
                if skill in target:
                    continue  # both agree on this skill
                if skill in opposite:
                    # Regex put it in the other bucket: regex wins, flagged.
                    review.append(f"skills:{skill}")
                    warnings.append(f"llm_disagreement:skill:{skill}")
                elif skill in merged_other:
                    merged_other.remove(skill)
                    target.append(skill)
                    review.append(f"skills:{skill}")
                    warnings.append(f"llm_disagreement:skill:{skill}")
                else:
                    target.append(skill)

        known_folded = {
            fold(skill)
            for skill in (*merged_required, *merged_preferred, *merged_other)
        }
        merged_unknowns = [
            u
            for u in dict.fromkeys(
                [*(regex_offer.get("unknown_skills") or []), *llm_unknowns]
            )
            if fold(u) not in known_folded
        ]

        def bucket_source(
            merged: list[str], regex_bucket: list[str], llm_bucket: set[str]
        ) -> str:
            if not merged:
                return "unknown"
            regex_set = set(regex_bucket)
            if regex_set and llm_bucket:
                return "both"
            if llm_bucket:
                return "llm"
            return "regex"

        sources["skills.required"] = bucket_source(
            merged_required,
            list(regex_offer.get("required_skills") or []),
            llm_canonicals["required_skills"],
        )
        sources["skills.preferred"] = bucket_source(
            merged_preferred,
            list(regex_offer.get("preferred_skills") or []),
            llm_canonicals["preferred_skills"],
        )
        sources["languages"] = "regex" if regex_offer.get("languages") else "unknown"

        offer["required_skills"] = merged_required
        offer["preferred_skills"] = merged_preferred
        offer["other_skills"] = merged_other
        offer["unknown_skills"] = merged_unknowns
        if llm_quotes:
            evidence = dict(regex_offer.get("evidence") or {})
            evidence["llm_quotes"] = llm_quotes
            offer["evidence"] = evidence
        return offer, sources, review, warnings


def build_offer_parser(
    name: str,
    *,
    model: str = "",
    base_url: str = "http://localhost:11434",
    client: Any | None = None,
) -> DeterministicOfferParser | OfferHybridParser:
    """Offer parser registry: ``offer_regex`` (default) or ``offer_hybrid``."""
    if name in ("", "offer_regex", "regex"):
        return DeterministicOfferParser()
    if name == "offer_hybrid":
        return OfferHybridParser(model=model, base_url=base_url, client=client)
    raise KeyError(name)
