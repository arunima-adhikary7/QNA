
import json

from pathlib import Path
from datetime import datetime, timezone

import fitz


# =========================================================
# CONFIGURATION
# =========================================================

MINIMUM_NATIVE_CHARACTERS = 30
MINIMUM_NATIVE_WORDS = 5

LOW_PRINTABLE_RATIO = 0.90

# Image coverage is an approximate visual indicator.
# It does not prove that an image contains text.
LARGE_IMAGE_COVERAGE = 0.50
MODERATE_IMAGE_COVERAGE = 0.15


# =========================================================
# SAFE CONVERSION
# =========================================================

def safe_float(value, default=0.0):

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value, default=0):

    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# =========================================================
# RECTANGLE UNION AREA
# =========================================================

def calculate_rectangle_union_area(rectangles):
    """
    Calculate the approximate combined area of image rectangles.

    Overlapping image placements are counted only once.

    Rectangles use:
        (x0, y0, x1, y1)
    """

    valid = []

    for rect in rectangles:

        if len(rect) != 4:
            continue

        x0, y0, x1, y1 = rect

        x0 = safe_float(x0)
        y0 = safe_float(y0)
        x1 = safe_float(x1)
        y1 = safe_float(y1)

        if x1 <= x0 or y1 <= y0:
            continue

        valid.append((x0, y0, x1, y1))

    if not valid:
        return 0.0

    x_coordinates = sorted(
        set(
            coordinate
            for rect in valid
            for coordinate in (rect[0], rect[2])
        )
    )

    total_area = 0.0

    for index in range(len(x_coordinates) - 1):

        left = x_coordinates[index]
        right = x_coordinates[index + 1]

        if right <= left:
            continue

        intervals = []

        for x0, y0, x1, y1 in valid:

            if x0 < right and x1 > left:
                intervals.append((y0, y1))

        if not intervals:
            continue

        intervals.sort()

        covered_height = 0.0

        current_start = intervals[0][0]
        current_end = intervals[0][1]

        for start, end in intervals[1:]:

            if start <= current_end:

                current_end = max(
                    current_end,
                    end,
                )

            else:

                covered_height += (
                    current_end - current_start
                )

                current_start = start
                current_end = end

        covered_height += (
            current_end - current_start
        )

        total_area += (
            (right - left) * covered_height
        )

    return total_area


# =========================================================
# IMAGE EVIDENCE FROM PDF PAGE
# =========================================================

def inspect_page_images(page):

    """
    Detect image placements from the rendered page structure.

    Uses image blocks and their bounding boxes.

    Note:
    A photograph, logo, chart, or background image may also
    be detected. Image presence does not automatically mean OCR.
    """

    image_rectangles = []

    try:

        page_dictionary = page.get_text("dict")

        blocks = page_dictionary.get("blocks", [])

        for block in blocks:

            # PyMuPDF block type 1 represents an image block.
            if block.get("type") != 1:
                continue

            bbox = block.get("bbox")

            if not bbox or len(bbox) != 4:
                continue

            image_rectangles.append(
                tuple(bbox)
            )

    except Exception as exc:

        return {
            "image_count": 0,
            "image_area": 0.0,
            "image_coverage": 0.0,
            "has_large_image": False,
            "inspection_error": str(exc),
        }

    page_area = (
        page.rect.width * page.rect.height
    )

    image_area = calculate_rectangle_union_area(
        image_rectangles
    )

    if page_area > 0:

        image_coverage = min(
            image_area / page_area,
            1.0,
        )

    else:

        image_coverage = 0.0

    return {
        "image_count": len(image_rectangles),

        "image_area": round(
            image_area,
            2,
        ),

        "image_coverage": round(
            image_coverage,
            4,
        ),

        "has_large_image": (
            image_coverage >= LARGE_IMAGE_COVERAGE
        ),

        "inspection_error": None,
    }


# =========================================================
# NATIVE TEXT EVIDENCE
# =========================================================

def inspect_native_text(page):

    """
    Collect text directly from the original PDF.

    This does not run OCR.
    """

    text = page.get_text("text") or ""

    words = page.get_text("words") or []

    characters = len(text.strip())

    word_count = len(words)

    printable_characters = sum(
        character.isprintable()
        or character in "\n\t\r"
        for character in text
    )

    printable_ratio = (
        printable_characters / len(text)
        if text
        else 0.0
    )

    replacement_characters = text.count("\ufffd")

    return {
        "native_text": text,

        "character_count": characters,

        "word_count": word_count,

        "printable_ratio": round(
            printable_ratio,
            4,
        ),

        "replacement_characters": (
            replacement_characters
        ),

        "has_meaningful_text": (
            characters >= MINIMUM_NATIVE_CHARACTERS
            and word_count >= MINIMUM_NATIVE_WORDS
        ),
    }


# =========================================================
# QUALITY JSON EVIDENCE
# =========================================================

def get_quality_evidence(quality_page):

    if not isinstance(quality_page, dict):
        quality_page = {}

    metrics = quality_page.get(
        "character_metrics",
        {},
    )

    if not isinstance(metrics, dict):
        metrics = {}

    return {
        "quality_score": safe_float(
            quality_page.get("quality_score")
        ),

        "quality_status": quality_page.get(
            "quality_status",
            "unknown",
        ),

        "printable_ratio": safe_float(
            metrics.get("printable_ratio"),
            1.0,
        ),

        "replacement_characters": safe_int(
            metrics.get("replacement_characters")
        ),

        "suspicious_findings": (
            quality_page.get(
                "suspicious_findings",
                [],
            )
        ),

        "warnings": quality_page.get(
            "warnings",
            [],
        ),
    }


# =========================================================
# PAGE DECISION
# =========================================================

def decide_page_processing(
    physical_page_number,
    native_evidence,
    image_evidence,
    quality_evidence,
):

    reasons = []
    warnings = []

    native_characters = native_evidence[
        "character_count"
    ]

    native_words = native_evidence[
        "word_count"
    ]

    has_native_text = native_evidence[
        "has_meaningful_text"
    ]

    image_count = image_evidence[
        "image_count"
    ]

    image_coverage = image_evidence[
        "image_coverage"
    ]

    has_images = image_count > 0

    has_large_image = (
        image_coverage >= LARGE_IMAGE_COVERAGE
    )

    has_moderate_image = (
        image_coverage >= MODERATE_IMAGE_COVERAGE
    )

    printable_ratio = min(
        native_evidence["printable_ratio"],
        quality_evidence["printable_ratio"],
    )

    replacement_characters = max(
        native_evidence["replacement_characters"],
        quality_evidence["replacement_characters"],
    )

    poor_encoding = (
        printable_ratio < LOW_PRINTABLE_RATIO
        or replacement_characters > 0
    )

    suspicious_findings = quality_evidence[
        "suspicious_findings"
    ]

    # -----------------------------------------------------
    # CASE 1: No meaningful native text
    # -----------------------------------------------------

    if not has_native_text:

        if has_images:

            decision = "ocr_candidate"

            reasons.append(
                "The page has insufficient native text "
                "and contains embedded image placements."
            )

            reasons.append(
                "Inspect image regions for text before OCR."
            )

        else:

            decision = "manual_review_required"

            reasons.append(
                "The page has insufficient native text "
                "and no detected image placements."
            )

    # -----------------------------------------------------
    # CASE 2: Native text has encoding warnings
    # -----------------------------------------------------

    elif poor_encoding:

        if has_images:

            decision = "ocr_comparison_candidate"

            reasons.append(
                "Native text has possible encoding problems."
            )

            reasons.append(
                "Image content is available for OCR comparison."
            )

        else:

            decision = "native_text_encoding_review"

            reasons.append(
                "Native text has possible encoding problems, "
                "but no image placements were detected."
            )

    # -----------------------------------------------------
    # CASE 3: Native text and substantial image content
    # -----------------------------------------------------

    elif has_native_text and has_large_image:

        decision = "image_region_review"

        reasons.append(
            "Native text is available, but image coverage "
            "is substantial."
        )

        reasons.append(
            "Check whether images contain additional text."
        )

    # -----------------------------------------------------
    # CASE 4: Native text and moderate image content
    # -----------------------------------------------------

    elif has_native_text and has_moderate_image:

        decision = "native_text_with_image_review"

        reasons.append(
            "Native text is available alongside image content."
        )

        reasons.append(
            "Review image regions for additional information."
        )

    # -----------------------------------------------------
    # CASE 5: Native text with no significant image evidence
    # -----------------------------------------------------

    else:

        decision = "native_text_acceptable"

        reasons.append(
            "Meaningful native text is available."
        )

        reasons.append(
            "No major image or encoding warning was detected."
        )

    # -----------------------------------------------------
    # ADDITIONAL WARNINGS
    # -----------------------------------------------------

    if suspicious_findings:

        warnings.append(
            "The previous quality analyzer detected "
            "suspicious text patterns. These may be false positives."
        )

    if image_evidence.get("inspection_error"):

        warnings.append(
            "Image inspection could not be completed."
        )

    if quality_evidence["warnings"]:

        warnings.append(
            "The quality analyzer reported page warnings."
        )

    return {
        "physical_page_number": physical_page_number,

        "decision": decision,

        "native_text_evidence": {
            "character_count": native_characters,
            "word_count": native_words,
            "printable_ratio": native_evidence[
                "printable_ratio"
            ],
            "replacement_characters": (
                native_evidence[
                    "replacement_characters"
                ]
            ),
        },

        "image_evidence": {
            "image_count": image_count,
            "image_area": image_evidence[
                "image_area"
            ],
            "image_coverage": image_coverage,
            "has_large_image": has_large_image,
        },

        "quality_evidence": quality_evidence,

        "reasons": reasons,

        "warnings": warnings,
    }


# =========================================================
# DOCUMENT DECISION ENGINE
# =========================================================

def build_ocr_decisions(
    pdf_path,
    raw_data,
    quality_data,
):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"Original PDF not found: {pdf_path}"
        )

    raw_pages = raw_data.get("pages", [])

    quality_pages = quality_data.get("pages", [])

    if not isinstance(raw_pages, list):

        raise ValueError(
            "Raw JSON pages must be a list."
        )

    if not isinstance(quality_pages, list):

        raise ValueError(
            "Quality JSON pages must be a list."
        )

    quality_by_page = {}

    for index, quality_page in enumerate(
        quality_pages,
        start=1,
    ):

        if not isinstance(quality_page, dict):
            continue

        page_number = quality_page.get(
            "physical_page_number",
            index,
        )

        quality_by_page[page_number] = quality_page

    decisions = []

    with fitz.open(str(pdf_path)) as document:

        pdf_page_count = len(document)

        for index, raw_page in enumerate(
            raw_pages,
            start=1,
        ):

            if not isinstance(raw_page, dict):
                continue

            physical_page_number = raw_page.get(
                "physical_page_number",
                raw_page.get("page_number", index),
            )

            if not isinstance(
                physical_page_number,
                int,
            ):

                physical_page_number = index

            if not (
                1 <= physical_page_number <= pdf_page_count
            ):

                decisions.append({
                    "physical_page_number": (
                        physical_page_number
                    ),
                    "decision": "manual_review_required",
                    "reasons": [
                        "Physical page number is outside "
                        "the original PDF page range."
                    ],
                    "warnings": [],
                })

                continue

            # PyMuPDF uses zero-based page indexing.
            page = document.load_page(
                physical_page_number - 1
            )

            native_evidence = inspect_native_text(
                page
            )

            image_evidence = inspect_page_images(
                page
            )

            quality_page = quality_by_page.get(
                physical_page_number,
                {},
            )

            quality_evidence = get_quality_evidence(
                quality_page
            )

            page_decision = decide_page_processing(
                physical_page_number,
                native_evidence,
                image_evidence,
                quality_evidence,
            )

            page_decision["page_dimensions"] = {
                "width": round(page.rect.width, 2),
                "height": round(page.rect.height, 2),
                "unit": "PDF points",
            }

            decisions.append(page_decision)

    decision_summary = {}

    for item in decisions:

        decision = item["decision"]

        decision_summary[decision] = (
            decision_summary.get(decision, 0) + 1
        )

    return {
        "document": raw_data.get(
            "filename",
            pdf_path.name,
        ),

        "processing_stage": "ocr_decision",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_physical_pages": pdf_page_count,

        "total_analyzed_pages": len(decisions),

        "decision_summary": decision_summary,

        "pages": decisions,
    }


# =========================================================
# FILE PROCESSING
# =========================================================

def analyze_ocr_decisions(
    raw_path,
    quality_path,
    pdf_path,
    output_path=None,
):

    raw_path = Path(raw_path)

    quality_path = Path(quality_path)

    pdf_path = Path(pdf_path)

    if not raw_path.exists():

        raise FileNotFoundError(
            f"Raw JSON not found: {raw_path}"
        )

    if not quality_path.exists():

        raise FileNotFoundError(
            f"Quality JSON not found: {quality_path}"
        )

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"Original PDF not found: {pdf_path}"
        )

    if output_path is None:

        output_path = (
            Path("parsed_output")
            / "ocr_decisions"
            / f"{pdf_path.stem}_ocr_decisions.json"
        )

    output_path = Path(output_path)

    protected_paths = [
        raw_path.resolve(),
        quality_path.resolve(),
        pdf_path.resolve(),
    ]

    if output_path.resolve() in protected_paths:

        raise ValueError(
            "Output path must not overwrite an input file."
        )

    with raw_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        raw_data = json.load(file)

    with quality_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        quality_data = json.load(file)

    result = build_ocr_decisions(
        pdf_path,
        raw_data,
        quality_data,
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
            result,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return {
        "input_pdf": str(pdf_path),

        "output_file": str(output_path),

        "total_physical_pages": (
            result["total_physical_pages"]
        ),

        "total_analyzed_pages": (
            result["total_analyzed_pages"]
        ),

        "decision_summary": (
            result["decision_summary"]
        ),

        "status": "completed",
    }
