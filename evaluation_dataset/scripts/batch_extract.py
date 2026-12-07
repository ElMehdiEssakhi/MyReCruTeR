import os
import re
import json
import base64
import mimetypes
from pathlib import Path
from datetime import date

from openai import OpenAI
from dotenv import load_dotenv

# Optional OCR cross-check (pip install pytesseract pillow + tesseract binary).
# Used ONLY to flag suspicious values, never to overwrite the model output.
try:
    import pytesseract
    from PIL import Image

    # If tesseract isn't in PATH, uncomment and adjust:
    # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    pytesseract.get_tesseract_version()  # raises if the binary is missing
    HAVE_OCR = True
except Exception:
    # ImportError (package missing) or TesseractNotFoundError (binary missing)
    HAVE_OCR = False


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "real_cvs" / "images"
DRAFT_DIR = ROOT / "drafts" / "batch_run_3"   # new folder: keeps pilot outputs intact
DRAFT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "nvidia/nemotron-3.5-super-vl:free"
MAX_ATTEMPTS = 3
MAX_TOKENS = 8000

# Pilot mode: set to a set like {"cv_001", "cv_007"} to run only those CVs.
# None = process ALL CVs.
PILOT = None

# CVs to skip entirely, e.g. {"cv_012", "cv_015"} (duplicate / template CV).
EXCLUDE = set()

# If the run is interrupted, re-running skips CVs that already have a .json.
# Set to False to force re-extraction of everything.
SKIP_EXISTING = True

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


# --------------------------------------------------
# Extraction schema (model-facing: content only)
# Metadata (_evaluation) is added in code, NOT by the model.
# --------------------------------------------------

SCHEMA = {
    "identity": {
        "full_name": "",
        "emails": [],
        "phones": [],
        "city": "",
        "country": "",
    },
    "summary": "",
    "experiences": [
        {"title": "", "company": "", "start": "", "end": "", "bullets": []}
    ],
    "education": [
        {"degree": "", "institution": "", "start_year": "", "end_year": ""}
    ],
    "projects": [
        {"name": "", "description": "", "technologies": [], "date": ""}
    ],
    "skills": [],
    "languages": [{"name": "", "level": ""}],
    "certifications": [],
    "interests": [],
}

REQUIRED_FIELDS = list(SCHEMA.keys())

PROMPT = f"""
You are a professional CV information extraction system.

Extract ALL available information from the supplied CV images.

Return one valid JSON object following this exact structure:

{json.dumps(SCHEMA, ensure_ascii=False, indent=2)}

RULES:

1. Extract information only when it is visible in the CV.
2. Never invent missing information.
3. Use empty strings for missing scalar values and empty arrays for missing lists.
4. Preserve original names, dates, company names, institution names and wording.
5. Do not translate or normalize anything. Keep the CV's original language.
6. Do not merge separate experiences, projects or education entries.
7. Copy emails and phone numbers CHARACTER BY CHARACTER. Do not correct,
   complete or reformat them. If a character is unreadable, leave that
   email or phone out.
8. Copy proper nouns (companies, schools, tools) exactly as printed,
   even if you think they contain a typo.
9. "projects" = academic/personal/side projects (sections such as
   Projects, Projets, Travaux et Projets). Do not put them in experiences.
10. "skills" = one short skill per item (a tool, technology or competence),
    not full sentences. Put hobbies in "interests", not in skills.
11. "country" only if it is written on the CV. Do not infer it from the city.
12. If a date is unclear, leave it empty. Do not invent language levels.
13. For experience bullets, preserve the meaning and details.
14. Internships (stage, stagiaire, internship) and work simulations belong in
    "experiences", even when they have no bullets. Never put them in "education".
15. Certificates, certifications and attestations belong in "certifications",
    never in "skills".
16. A date range such as "2021-2022" must be split: start/start_year = "2021",
    end/end_year = "2022". For a single date, fill only the start field.

Return ONLY valid JSON. No Markdown, no explanations, no extra keys.
"""


# --------------------------------------------------
# Image handling
# --------------------------------------------------

def encode_image(image_path):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise ValueError(f"Unsupported image format: {image_path}")

    return f"data:{mime_type};base64,{b64}"


def collect_cvs():
    pattern = re.compile(r"^(cv_\d+)_page_(\d+)\.(jpg|jpeg|png|webp)$", re.I)
    cvs = {}

    for image in IMAGE_DIR.iterdir():
        match = pattern.match(image.name)
        if not match:
            continue
        cvs.setdefault(match.group(1), []).append((int(match.group(2)), image))

    for cv_id in cvs:
        cvs[cv_id].sort(key=lambda item: item[0])

    return dict(sorted(cvs.items()))


# --------------------------------------------------
# JSON parsing
# --------------------------------------------------

def parse_json(text):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: take the outermost {...} in case of stray text
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


def check_structure(data):
    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    if not isinstance(data["identity"], dict):
        raise ValueError("identity is not an object")
    for key in ("emails", "phones"):
        if not isinstance(data["identity"].get(key), list):
            raise ValueError(f"identity.{key} is not a list")


# --------------------------------------------------
# Validation + optional OCR cross-check (flags only)
# --------------------------------------------------

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
PHONE_RE = re.compile(r"^\+?[\d\s\-().]{8,20}$")


def squash(s):
    return re.sub(r"\s+", "", s).lower()


def ocr_pages(pages):
    texts = []
    for _, path in pages:
        img = Image.open(path)
        try:
            texts.append(pytesseract.image_to_string(img, lang="fra+eng"))
        except pytesseract.TesseractError:
            texts.append(pytesseract.image_to_string(img))
    return "\n".join(texts)


def validate(data, ocr_text=None):
    flags = []
    ident = data["identity"]

    if not ident.get("full_name"):
        flags.append("missing full_name")
    if not ident.get("emails"):
        flags.append("no email found")

    for e in ident.get("emails", []):
        if not EMAIL_RE.match(e):
            flags.append(f"invalid email format: {e}")
        elif ocr_text is not None and squash(e) not in squash(ocr_text):
            flags.append(f"email not found in OCR text: {e}")

    for p in ident.get("phones", []):
        if not PHONE_RE.match(p):
            flags.append(f"odd phone format: {p}")
        elif ocr_text is not None:
            digits = re.sub(r"\D", "", p)
            if digits and digits not in re.sub(r"\D", "", ocr_text):
                flags.append(f"phone not found in OCR text: {p}")

    if ocr_text is not None:
        for exp in data["experiences"]:
            company = exp.get("company", "")
            if company and squash(company) not in squash(ocr_text):
                flags.append(f"company not found in OCR text: {company}")
        for edu in data["education"]:
            inst = edu.get("institution", "")
            if inst and squash(inst) not in squash(ocr_text):
                flags.append(f"institution not found in OCR text: {inst}")

    if not data["experiences"] and not data["projects"]:
        flags.append("no experiences and no projects")
    if not data["education"]:
        flags.append("no education")

    return flags


# --------------------------------------------------
# Extract one CV
# --------------------------------------------------

def call_model(pages):
    content = [{"type": "text", "text": PROMPT}]
    for page_number, image_path in pages:
        content.append({"type": "text", "text": f"CV page {page_number}"})
        content.append({
            "type": "image_url",
            "image_url": {"url": encode_image(image_path)},
        })

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_tokens=MAX_TOKENS,
    )

    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    return choice.message.content or "", choice.finish_reason, usage


def extract_cv(cv_id, pages):
    print(f"\nProcessing {cv_id} ({len(pages)} pages)")

    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text, finish_reason, usage = call_model(pages)

            # Always keep the model's raw response for debugging
            (DRAFT_DIR / f"{cv_id}_raw_attempt{attempt}.txt").write_text(
                text, encoding="utf-8"
            )
            print(f"  attempt {attempt}: finish_reason={finish_reason}, "
                  f"chars={len(text)}")

            data = parse_json(text)
            check_structure(data)

            # OCR is optional: a failure here must NEVER trigger a model retry
            ocr_text = None
            if HAVE_OCR:
                try:
                    ocr_text = ocr_pages(pages)
                    (DRAFT_DIR / f"{cv_id}_ocr.txt").write_text(
                        ocr_text, encoding="utf-8"
                    )
                except Exception as ocr_error:
                    print(f"  OCR failed, continuing without it: {ocr_error}")
                    ocr_text = None

            flags = validate(data, ocr_text)

            data["_evaluation"] = {
                "model": MODEL,
                "extracted_on": date.today().isoformat(),
                "attempts": attempt,
                "finish_reason": finish_reason,
                "ocr_cross_check": ocr_text is not None,
                "flags": flags,
                "text_quality": "pending",
                "labeler": None,
                "review_date": None,
                "review_status": "draft",
            }

            json_path = DRAFT_DIR / f"{cv_id}.json"
            json_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"  saved {json_path.name}  flags={len(flags)}")
            return flags

        except Exception as error:
            last_error = error
            print(f"  attempt {attempt} failed: {error}")

    raise RuntimeError(f"{MAX_ATTEMPTS} attempts failed: {last_error}")


# --------------------------------------------------
# Batch execution
# --------------------------------------------------

def main():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("OPENROUTER_API_KEY is missing.")

    if not HAVE_OCR:
        print("NOTE: pytesseract/pillow not installed, "
              "OCR cross-check disabled (format checks only).")

    cvs = collect_cvs()
    if PILOT:
        cvs = {k: v for k, v in cvs.items() if k in PILOT}
        print(f"PILOT MODE: processing only {sorted(PILOT)}")
    if EXCLUDE:
        cvs = {k: v for k, v in cvs.items() if k not in EXCLUDE}
        print(f"Excluded: {sorted(EXCLUDE)}")
    print(f"Found {len(cvs)} CVs, {sum(len(p) for p in cvs.values())} pages")

    successful, failed, flagged, skipped = 0, [], {}, []

    for cv_id, pages in cvs.items():
        json_path = DRAFT_DIR / f"{cv_id}.json"
        if SKIP_EXISTING and json_path.exists():
            print(f"\nSkipping {cv_id} (already extracted)")
            skipped.append(cv_id)
            try:
                old_flags = json.loads(
                    json_path.read_text(encoding="utf-8")
                )["_evaluation"]["flags"]
                if old_flags:
                    flagged[cv_id] = old_flags
            except Exception:
                pass
            continue

        try:
            flags = extract_cv(cv_id, pages)
            successful += 1
            if flags:
                flagged[cv_id] = flags
        except Exception as error:
            print(f"ERROR: {cv_id}: {error}")
            failed.append({"cv_id": cv_id, "error": str(error)})

    report = {
        "total_cvs": len(cvs),
        "successful": successful,
        "skipped_existing": skipped,
        "failed": len(failed),
        "failures": failed,
        "needs_review_first": flagged,
    }

    report_path = DRAFT_DIR / "batch_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n========== BATCH SUMMARY ==========")
    print(f"Total:      {len(cvs)}")
    print(f"Successful: {successful}")
    print(f"Skipped:    {len(skipped)}")
    print(f"Failed:     {len(failed)}")
    print(f"Flagged:    {len(flagged)}")
    print(f"Report:     {report_path}")


if __name__ == "__main__":
    main()