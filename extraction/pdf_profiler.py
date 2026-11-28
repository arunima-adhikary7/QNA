
import logging
from pathlib import Path

import pymupdf


logger = logging.getLogger(__name__)


# ============================================================
# 1. BASIC GEOMETRY HELPERS
# ============================================================
def make_json_safe(value):

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    return value


def calculate_bbox_area(bbox):
    """
    Calculate the area of a bounding box.

    bbox format:
    [x0, y0, x1, y1]
    """

    x0, y0, x1, y1 = bbox

    width = max(0, x1 - x0)
    height = max(0, y1 - y0)

    return width * height


def calculate_page_coverage(bboxes, page_area):
    """
    Estimate how much of a page is occupied by regions.

    This is an approximate sum of bounding-box areas.
    Overlapping boxes can cause overestimation.
    """

    if page_area <= 0:
        return 0.0

    total_area = sum(
        calculate_bbox_area(bbox)
        for bbox in bboxes
    )

    return min(total_area / page_area, 1.0)


# ============================================================
# 2. EXTRACT PAGE CHARACTERISTICS
# ============================================================

def inspect_page(page):
    """
    Collect measurable characteristics of one physical PDF page.

    Does not perform OCR or layout segmentation.
    """

    page_width = page.rect.width
    page_height = page.rect.height

    page_area = page_width * page_height

    # Extract selectable words
    words = page.get_text("words")

    word_count = len(words)

    character_count = sum(
        len(str(word[4]))
        for word in words
    )

    # Extract text blocks
    page_data = page.get_text("dict")

    text_blocks = []
    image_blocks = []

    for block in page_data.get("blocks", []):

        bbox = block.get("bbox")

        if block.get("type") == 0:

            block_text = "".join(
                span.get("text", "")
                for line in block.get("lines", [])
                for span in line.get("spans", [])
            )

            if block_text.strip():

                text_blocks.append({
                    "bbox": bbox,
                    "text": block_text
                })

        elif block.get("type") == 1:

            image_blocks.append({
                "bbox": bbox,
                "width": block.get("width"),
                "height": block.get("height")
            })

    # Get displayed image placements.
    # These may overlap image blocks, so don't add their areas
    # to image_blocks when calculating coverage.
    try:
        image_info = page.get_image_info(xrefs=True)
    except Exception as error:
        logger.warning(
            "Could not inspect image placements: %s",
            error
        )
        image_info = []

    image_bboxes = [
        item["bbox"]
        for item in image_info
        if item.get("bbox")
    ]

    # Estimate image coverage
    image_coverage = calculate_page_coverage(
        image_bboxes,
        page_area
    )

    # Estimate text-block coverage
    text_bboxes = [
        block["bbox"]
        for block in text_blocks
        if block.get("bbox")
    ]

    text_coverage = calculate_page_coverage(
        text_bboxes,
        page_area
    )

    # Inspect vector drawings
    try:
        drawing_count = len(page.get_drawings())
    except Exception:
        drawing_count = 0

    # Page classification
    classification, reason = classify_page(
        word_count=word_count,
        character_count=character_count,
        image_coverage=image_coverage
    )

    return {
        "physical_page_number": page.number + 1,

        "page_geometry": {
            "width": round(page_width, 2),
            "height": round(page_height, 2),
            "area": round(page_area, 2),
            "rotation": page.rotation,
            "aspect_ratio": round(
                page_width / page_height, 3
            ) if page_height else None
        },

        "content_statistics": {
            "word_count": word_count,
            "character_count": character_count,
            "text_block_count": len(text_blocks),
            "image_block_count": len(image_blocks),
            "image_placement_count": len(image_info),
            "drawing_count": drawing_count
        },

        "coverage_estimates": {
            "text_block_coverage": round(
                text_coverage, 4
            ),
            "image_coverage": round(
                image_coverage, 4
            )
        },

        "classification": {
            "likely_type": classification,
            "reason": reason,
            "requires_layout_analysis": True
        },

        "text_blocks": text_blocks,
        "image_blocks": image_blocks,
        "image_placements": [
    {
        "bbox": list(item["bbox"]),
        "width": item.get("width"),
        "height": item.get("height"),
        "xref": item.get("xref"),
        "transform": (
            list(item["transform"])
            if item.get("transform") is not None
            else None
        )
    }
    for item in image_info
]
    }


# ============================================================
# 3. CLASSIFY PAGE USING MULTIPLE SIGNALS
# ============================================================

def classify_page(
    word_count,
    character_count,
    image_coverage
):
    """
    Initial heuristic classification.

    This is a profiling estimate, not a guaranteed PDF type.
    """

    has_selectable_text = (
        word_count >= 10
        and character_count >= 30
    )

    has_large_image_region = image_coverage >= 0.50

    if has_selectable_text and has_large_image_region:

        return (
            "hybrid_or_image_rich_digital",
            "Selectable text and substantial image coverage found."
        )

    if has_selectable_text:

        return (
            "likely_digital",
            "A meaningful amount of selectable text was found."
        )

    if has_large_image_region:

        return (
            "likely_scanned",
            "Little selectable text and substantial image coverage found."
        )

    if word_count > 0:

        return (
            "uncertain_or_sparse",
            "Some selectable text exists, but evidence is insufficient."
        )

    return (
        "uncertain_or_image_region_missing",
        "Little selectable text and no substantial image coverage detected."
    )


# ============================================================
# 4. PROFILE ENTIRE PDF
# ============================================================

def profile_pdf(pdf_path):
    """
    Analyse all physical pages of an unknown PDF.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError(
            "The supplied path is not a file."
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

    document = pymupdf.open(str(pdf_path))

    try:

        if document.is_encrypted:
            raise ValueError(
                "Encrypted PDF requires authentication."
            )

        page_profiles = []

        for page in document:

            try:
                profile = inspect_page(page)
                page_profiles.append(profile)

            except Exception as error:

                logger.exception(
                    "Failed to inspect physical page %s",
                    page.number + 1
                )

                page_profiles.append({
                    "physical_page_number": page.number + 1,
                    "classification": {
                        "likely_type": "inspection_failed",
                        "reason": str(error)
                    }
                })

        # Document-level summary
        classifications = [
            item["classification"]["likely_type"]
            for item in page_profiles
        ]

        summary = {
            "file_name": pdf_path.name,
            "total_physical_pages": len(document),
            "page_classification_counts": {
                name: classifications.count(name)
                for name in sorted(set(classifications))
            },
            "page_profiles": page_profiles
        }

        return summary

    finally:
        document.close()
