
import json
import re
import unicodedata

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

SUSPICIOUS_PATTERNS = [
    r"[A-Za-z0-9!@#$%^&*]{12,}",
    r"(?:[A-Za-z][^A-Za-z\s]){4,}",
    r"[^\w\s.,;:!?()'\"/\-]{3,}",
]

REPLACEMENT_CHARACTER = "\ufffd"

MINIMUM_TEXT_CHARACTERS = 30

MINIMUM_PRINTABLE_RATIO = 0.90

LOW_TEXT_DENSITY_THRESHOLD = 0.01


# ---------------------------------------------------------
# TEXT EXTRACTION
# ---------------------------------------------------------

def get_page_text(page):
    """
    Read text from supported page-level structures.
    """

    if not isinstance(page, dict):
        return ""

    for key in (
        "text",
        "full_text",
        "extracted_text",
        "plain_text",
    ):

        value = page.get(key)

        if isinstance(value, str):
            return value

    blocks = page.get("blocks", [])

    if isinstance(blocks, list):

        parts = []

        for block in blocks:

            if isinstance(block, dict):

                text = block.get("text")

                if isinstance(text, str):
                    parts.append(text)

        return "\n".join(parts)

    return ""


# ---------------------------------------------------------
# CHARACTER ANALYSIS
# ---------------------------------------------------------

def analyze_characters(text):
    """
    Analyze character-level extraction quality.
    """

    total_characters = len(text)

    if total_characters == 0:

        return {
            "total_characters": 0,
            "printable_characters": 0,
            "printable_ratio": 0.0,
            "replacement_characters": 0,
            "control_characters": 0,
            "non_ascii_characters": 0,
            "suspicious_characters": 0,
        }

    printable = 0
    control = 0
    non_ascii = 0
    suspicious = 0

    for char in text:

        category = unicodedata.category(char)

        if char.isprintable() or char in "\n\r\t":
            printable += 1

        if category == "Cc" and char not in "\n\r\t":
            control += 1

        if ord(char) > 127:
            non_ascii += 1

        if category in ("Co", "Cs", "Cn"):
            suspicious += 1

    return {
        "total_characters": total_characters,

        "printable_characters": printable,

        "printable_ratio": round(
            printable / total_characters,
            4,
        ),

        "replacement_characters": text.count(
            REPLACEMENT_CHARACTER
        ),

        "control_characters": control,

        "non_ascii_characters": non_ascii,

        "suspicious_characters": suspicious,
    }


# ---------------------------------------------------------
# SUSPICIOUS TEXT DETECTION
# ---------------------------------------------------------

def detect_suspicious_text(text):
    """
    Identify suspicious text patterns.

    These are indicators for review, not proof of OCR error.
    """

    findings = []

    for pattern in SUSPICIOUS_PATTERNS:

        matches = re.findall(
            pattern,
            text,
        )

        if matches:

            findings.append({
                "pattern": pattern,
                "count": len(matches),
                "examples": matches[:5],
            })

    return findings


# ---------------------------------------------------------
# TEXT DENSITY
# ---------------------------------------------------------

def analyze_text_density(text):
    """
    Calculate text density using character and word counts.

    Without page dimensions or visual coverage, this is only
    a text-volume measurement, not physical page coverage.
    """

    stripped = text.strip()

    characters = len(stripped)

    words = re.findall(
        r"\b[\w'-]+\b",
        stripped,
        flags=re.UNICODE,
    )

    return {
        "character_count": characters,
        "word_count": len(words),
        "characters_per_word": round(
            characters / len(words),
            2,
        ) if words else 0.0,
    }


# ---------------------------------------------------------
# QUALITY SCORE
# ---------------------------------------------------------

def calculate_quality_score(
    character_metrics,
    suspicious_findings,
    density_metrics,
):
    """
    Calculate a heuristic quality score between 0 and 100.

    This score measures text-extraction warning indicators.
    It is not a guarantee of semantic correctness.
    """

    score = 100.0

    if density_metrics["character_count"] == 0:
        return 0.0

    printable_ratio = character_metrics["printable_ratio"]

    if printable_ratio < MINIMUM_PRINTABLE_RATIO:

        score -= (
            MINIMUM_PRINTABLE_RATIO - printable_ratio
        ) * 100

    replacement_count = (
        character_metrics["replacement_characters"]
    )

    score -= min(
        replacement_count * 5,
        30,
    )

    control_count = character_metrics["control_characters"]

    score -= min(
        control_count * 2,
        20,
    )

    suspicious_count = sum(
        item["count"]
        for item in suspicious_findings
    )

    score -= min(
        suspicious_count * 2,
        25,
    )

    return round(
        max(0.0, min(100.0, score)),
        2,
    )


# ---------------------------------------------------------
# PAGE-LEVEL QUALITY ANALYSIS
# ---------------------------------------------------------

def analyze_page_quality(page, index):
    """
    Analyze one physical PDF page.
    """

    text = get_page_text(page)

    character_metrics = analyze_characters(text)

    suspicious_findings = detect_suspicious_text(text)

    density_metrics = analyze_text_density(text)

    score = calculate_quality_score(
        character_metrics,
        suspicious_findings,
        density_metrics,
    )

    warnings = []
    recommendations = []

    if not text.strip():

        warnings.append("No extracted text found.")

        recommendations.append(
            "Review page image and consider OCR."
        )

    if (
        character_metrics["printable_ratio"]
        < MINIMUM_PRINTABLE_RATIO
    ):

        warnings.append(
            "Low printable-character ratio."
        )

        recommendations.append(
            "Inspect encoding and extraction output."
        )

    if character_metrics["replacement_characters"] > 0:

        warnings.append(
            "Unicode replacement characters detected."
        )

        recommendations.append(
            "Inspect original PDF encoding and consider OCR."
        )

    if character_metrics["control_characters"] > 0:

        warnings.append(
            "Unexpected control characters detected."
        )

    if suspicious_findings:

        warnings.append(
            "Potentially corrupted character sequences detected."
        )

        recommendations.append(
            "Review suspicious text against the rendered page."
        )

    if (
        density_metrics["character_count"]
        < MINIMUM_TEXT_CHARACTERS
    ):

        warnings.append(
            "Very little text extracted from this page."
        )

        recommendations.append(
            "Check whether the page contains image-only text."
        )

    page_number = page.get(
        "physical_page_number",
        page.get("page_number", index),
    ) if isinstance(page, dict) else index

    return {
        "physical_page_number": page_number,

        "quality_score": score,

        "quality_status": (
            "review_required"
            if warnings
            else "no_major_warning_detected"
        ),

        "character_metrics": character_metrics,

        "text_density": density_metrics,

        "suspicious_findings": suspicious_findings,

        "warnings": warnings,

        "recommendations": list(dict.fromkeys(recommendations)),
    }


# ---------------------------------------------------------
# DOCUMENT-LEVEL QUALITY ANALYSIS
# ---------------------------------------------------------

def analyze_document_quality(raw_data):
    """
    Analyze all pages and produce document-level results.
    """

    if not isinstance(raw_data, dict):
        raise ValueError(
            "Raw JSON must contain a dictionary."
        )

    pages = raw_data.get("pages")

    if not isinstance(pages, list):
        raise ValueError(
            "Raw JSON does not contain a valid pages list."
        )

    page_results = []

    for index, page in enumerate(pages, start=1):

        page_results.append(
            analyze_page_quality(
                page,
                index,
            )
        )

    total_pages = len(page_results)

    scores = [
        page["quality_score"]
        for page in page_results
    ]

    average_score = round(
        sum(scores) / total_pages,
        2,
    ) if total_pages else 0.0

    pages_requiring_review = [
        page["physical_page_number"]
        for page in page_results
        if page["quality_status"] == "review_required"
    ]

    pages_requiring_ocr_assessment = [
        page["physical_page_number"]
        for page in page_results
        if any(
            "OCR" in recommendation
            or "image-only" in recommendation
            for recommendation in page["recommendations"]
        )
    ]

    return {
        "document": raw_data.get(
            "filename",
            "unknown.pdf",
        ),

        "processing_stage": "extraction_quality_analysis",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_pages": total_pages,

        "average_quality_score": average_score,

        "pages_requiring_review": pages_requiring_review,

        "pages_requiring_ocr_assessment": (
            pages_requiring_ocr_assessment
        ),

        "pages": page_results,
    }


# ---------------------------------------------------------
# JSON FILE PROCESSING
# ---------------------------------------------------------

def analyze_extraction_quality(
    input_path,
    output_path=None,
):
    """
    Read raw extraction JSON and save quality analysis.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw JSON file not found: {input_path}"
        )

    if output_path is None:

        output_path = (
            Path("parsed_output")
            / "quality"
            / f"{input_path.stem}_quality.json"
        )

    output_path = Path(output_path)

    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "Input and output paths must be different."
        )

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        raw_data = json.load(file)

    quality_result = analyze_document_quality(
        raw_data
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            quality_result,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "total_pages": quality_result["total_pages"],
        "average_quality_score": (
            quality_result["average_quality_score"]
        ),
        "pages_requiring_review": (
            quality_result["pages_requiring_review"]
        ),
        "pages_requiring_ocr_assessment": (
            quality_result["pages_requiring_ocr_assessment"]
        ),
        "status": "completed",
    }
