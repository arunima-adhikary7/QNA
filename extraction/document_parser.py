
import logging
import re
from pathlib import Path
from typing import Iterable

import pymupdf


logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================

MIN_GUTTER_WIDTH = 20.0
CENTRAL_GUTTER_MIN_RATIO = 0.35
CENTRAL_GUTTER_MAX_RATIO = 0.65
MIN_WORDS_PER_SIDE = 10


def reconstruct_region_text(page, clip=None):
    """
    Reconstruct text in geometric reading order.

    Intended for an already isolated logical page/region.
    Sorts blocks vertically, then lines vertically and horizontally.
    """
    data = page.get_text(
        "dict",
        clip=clip,
        sort=False
    )

    ordered_blocks = []

    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue

        block_bbox = block.get("bbox", (0, 0, 0, 0))
        block_lines = []

        for line in block.get("lines", []):
            spans = line.get("spans", [])

            # Preserve spaces contained in span text.
            line_text = "".join(
                span.get("text", "")
                for span in spans
            ).strip()

            if not line_text:
                continue

            bbox = line.get("bbox", (0, 0, 0, 0))

            block_lines.append({
                "text": line_text,
                "bbox": bbox
            })

        if block_lines:
            block_lines.sort(
                key=lambda item: (
                    round(item["bbox"][1], 1),
                    item["bbox"][0]
                )
            )

            ordered_blocks.append({
                "bbox": block_bbox,
                "lines": block_lines
            })

    ordered_blocks.sort(
        key=lambda item: (
            round(item["bbox"][1], 1),
            item["bbox"][0]
        )
    )

    output_lines = []

    for block in ordered_blocks:
        for line in block["lines"]:
            output_lines.append(line["text"])

    return "\n".join(output_lines)

# ============================================================
# GENERAL HELPERS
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
        return [make_json_safe(item) for item in value]

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def clean_bbox(bbox):
    if bbox is None:
        return None

    try:
        values = list(bbox)

        if len(values) < 4:
            return None

        return [round(float(value), 2) for value in values[:4]]

    except (TypeError, ValueError):
        return None


def bbox_area(bbox):
    bbox = clean_bbox(bbox)

    if bbox is None:
        return 0.0

    x0, y0, x1, y1 = bbox
    return max(0, x1 - x0) * max(0, y1 - y0)


def calculate_word_statistics(words):
    return {
        "total_words": len(words),
        "total_characters": sum(
            len(word["text"]) for word in words
        )
    }


# ============================================================
# WORD EXTRACTION
# ============================================================

def extract_words(page, clip=None):#if clip=None it extracts the whole pdf 
    #if clip contains a regtangle it extracts only the word inside the pdf
    extracted_words = []

    raw_words = page.get_text(
        "words",
        clip=clip,
        sort=True
    )
    #sort=True means that pumupdf sort the extracted text in left to right and top to bottom order

    for index, word in enumerate(raw_words):
        if len(word) < 8:
            continue

        x0, y0, x1, y1, text, block_no, line_no, word_no = word[:8]

        extracted_words.append({
            "word_id": index + 1,
            "text": str(text),
            "bbox": clean_bbox([x0, y0, x1, y1]),
            "block_number": block_no,
            "line_number": line_no,
            "word_number": word_no,
            "source": "native_pdf"
        })

    return extracted_words


# ============================================================
# TEXT BLOCK, LINE AND SPAN EXTRACTION
# ============================================================

def extract_blocks(page, clip=None):
    extracted_blocks = []

    page_data = page.get_text(
        "dict",
        clip=clip,
        sort=True
    )

    for block_index, block in enumerate(
        page_data.get("blocks", [])
    ):
        block_type = block.get("type", 0)

        if block_type == 0:
            extracted_lines = []

            for line_index, line in enumerate(
                block.get("lines", [])
            ):
                extracted_spans = []
                line_text_parts = []

                for span_index, span in enumerate(
                    line.get("spans", [])
                ):
                    span_text = span.get("text", "")

                    if not span_text:
                        continue

                    flags = span.get("flags", 0)

                    extracted_spans.append({
                        "span_number": span_index + 1,
                        "text": span_text,
                        "bbox": clean_bbox(span.get("bbox")),
                        "font": span.get("font"),
                        "font_size": span.get("size"),
                        "font_flags": flags,
                        "bold": bool(flags & 16),
                        "italic": bool(flags & 2),
                        "color": span.get("color"),
                        "ascender": span.get("ascender"),
                        "descender": span.get("descender")
                    })

                    line_text_parts.append(span_text)

                extracted_lines.append({
                    "line_number": line_index + 1,
                    "text": "".join(line_text_parts),
                    "bbox": clean_bbox(line.get("bbox")),
                    "spans": extracted_spans,
                    "writing_direction": line.get("dir"),
                    "wmode": line.get("wmode")
                })

            block_text = "\n".join(
                line["text"] for line in extracted_lines
            )

            extracted_blocks.append({
                "block_number": block_index + 1,
                "type": "text",
                "bbox": clean_bbox(block.get("bbox")),
                "text": block_text,
                "lines": extracted_lines,
                "paragraph_candidate": True,
                "source": "native_pdf"
            })

        elif block_type == 1:
            extracted_blocks.append({
                "block_number": block_index + 1,
                "type": "image",
                "bbox": clean_bbox(block.get("bbox")),
                "width": block.get("width"),
                "height": block.get("height"),
                "image_extension": block.get("ext"),
                "colorspace": block.get("colorspace"),
                "bits_per_component": block.get("bpc"),
                "source": "native_pdf"
            })

        else:
            extracted_blocks.append({
                "block_number": block_index + 1,
                "type": "unknown",
                "original_type": block_type,
                "bbox": clean_bbox(block.get("bbox")),
                "source": "native_pdf"
            })

    return extracted_blocks


# ============================================================
# TABLE EXTRACTION
# ============================================================

def extract_tables(page, clip=None):
    extracted_tables = []
    warnings = []

    if not hasattr(page, "find_tables"):
        return [], [
            "Current PyMuPDF version does not support find_tables()."
        ]

    try:
        table_finder = page.find_tables(clip=clip)

        for table_index, table in enumerate(table_finder.tables):
            raw_rows = table.extract()
            row_objects = getattr(table, "rows", [])

            extracted_rows = []

            for row_index, row_data in enumerate(raw_rows):
                row_object = (
                    row_objects[row_index]
                    if row_index < len(row_objects)
                    else None
                )

                cell_bboxes = (
                    getattr(row_object, "cells", [])
                    if row_object is not None
                    else []
                )

                cells = []

                for column_index, cell_text in enumerate(row_data):
                    cell_bbox = (
                        cell_bboxes[column_index]
                        if column_index < len(cell_bboxes)
                        else None
                    )

                    cells.append({
                        "column_number": column_index + 1,
                        "text": (
                            str(cell_text)
                            if cell_text is not None
                            else None
                        ),
                        "bbox": clean_bbox(cell_bbox),
                        "is_empty": (
                            cell_text is None
                            or not str(cell_text).strip()
                        )
                    })

                extracted_rows.append({
                    "row_number": row_index + 1,
                    "cells": cells,
                    "cell_count": len(cells)
                })

            extracted_tables.append({
                "table_number": table_index + 1,
                "bbox": clean_bbox(table.bbox),
                "row_count": table.row_count,
                "column_count": table.col_count,
                "rows": extracted_rows,
                "raw_extracted_rows": make_json_safe(raw_rows),
                "detection_method": "pymupdf_find_tables",
                "row_reconstruction_status": "not_performed"
            })

    except Exception as error:
        logger.exception(
            "Table extraction failed on physical page %s",
            page.number + 1
        )
        warnings.append(f"Native table extraction failed: {error}")

    return extracted_tables, warnings


# ============================================================
# IMAGE PLACEMENTS
# ============================================================

def extract_images(page, clip=None):
    extracted_images = []

    try:
        images = page.get_image_info(xrefs=True)

        for image_index, image in enumerate(images):
            bbox = clean_bbox(image.get("bbox"))

            if bbox is None:
                continue

            if clip is not None:
                image_rect = pymupdf.Rect(bbox)

                if not image_rect.intersects(clip):
                    continue

            extracted_images.append({
                "image_number": image_index + 1,
                "bbox": bbox,
                "width": image.get("width"),
                "height": image.get("height"),
                "xref": image.get("xref"),
                "colorspace": image.get("cs-name"),
                "bits_per_component": image.get("bpc"),
                "transform": make_json_safe(
                    image.get("transform")
                ),
                "source": "native_pdf"
            })

    except Exception:
        logger.exception(
            "Image extraction failed on physical page %s",
            page.number + 1
        )

    return extracted_images


# ============================================================
# CONTENT ASSESSMENT
# ============================================================

def assess_page_content(words, images, image_blocks):
    has_text = bool(words)
    has_images = bool(images or image_blocks)

    if not has_text and has_images:
        ocr_scope = "full_page_or_image_region_review"
        explanation = (
            "No selectable words were extracted, but image content exists."
        )

    elif has_text and has_images:
        ocr_scope = "image_region_review"
        explanation = (
            "Selectable text and image content coexist. "
            "Image regions may contain additional text."
        )

    elif has_text:
        ocr_scope = "not_indicated_by_native_extraction"
        explanation = (
            "Selectable text was extracted and no image placements "
            "were detected."
        )

    else:
        ocr_scope = "manual_content_review"
        explanation = (
            "No selectable text or image placements were detected."
        )

    return {
        "has_selectable_text": has_text,
        "has_image_content": has_images,
        "has_potential_hybrid_content": has_text and has_images,
        "ocr_scope": ocr_scope,
        "explanation": explanation,
        "needs_ocr": not has_text
    }


# ============================================================
# LAYOUT EVIDENCE
# ============================================================

def create_layout_information(blocks, images, split_status):
    text_blocks = [
        block for block in blocks if block["type"] == "text"
    ]

    image_blocks = [
        block for block in blocks if block["type"] == "image"
    ]

    return {
        "total_blocks": len(blocks),
        "total_text_blocks": len(text_blocks),
        "total_image_blocks": len(image_blocks),
        "total_image_placements": len(images),
        "block_positions": [
            {
                "block_number": block["block_number"],
                "type": block["type"],
                "bbox": block["bbox"]
            }
            for block in blocks
        ],
        "spread_detection_status": split_status,
        "column_detection_status": "not_performed",
        "reading_order_status": "region_based_native_pdf_order",
        "layout_classification_status": "geometric_region_extraction"
    }


# ============================================================
# DETECT CENTRAL GUTTER
# ============================================================

def detect_spread_gutter(page):
    """
    Detect a central vertical gutter using horizontal word coverage
    across multiple vertical bands.

    Returns:
        (gutter_left, gutter_right, split_x, evidence)
        or None when no reliable central gutter is found.
    """

    raw_words = page.get_text("words", sort=False)

    if len(raw_words) < MIN_WORDS_PER_SIDE * 2:
        return None

    page_rect = page.rect
    page_width = page_rect.width
    page_height = page_rect.height

    central_min = page_width * CENTRAL_GUTTER_MIN_RATIO
    central_max = page_width * CENTRAL_GUTTER_MAX_RATIO

    # Divide the page into vertical bands.
    band_count = 20
    band_height = page_height / band_count

    valid_words = []

    for word in raw_words:
        if len(word) < 5:
            continue

        x0, y0, x1, y1, text = word[:5]

        if not str(text).strip():
            continue

        valid_words.append({
            "x0": float(x0),
            "x1": float(x1),
            "y0": float(y0),
            "y1": float(y1),
            "text": str(text)
        })

    if len(valid_words) < MIN_WORDS_PER_SIDE * 2:
        return None

    # Build horizontal coverage for each vertical band.
    band_intervals = [[] for _ in range(band_count)]

    for word in valid_words:
        center_y = (word["y0"] + word["y1"]) / 2

        band_index = int(center_y / band_height)
        band_index = max(0, min(band_count - 1, band_index))

        band_intervals[band_index].append(
            (word["x0"], word["x1"])
        )

    # Merge horizontal intervals independently in each band.
    band_gaps = []

    for intervals in band_intervals:
        intervals.sort(key=lambda item: item[0])

        merged = []

        for x0, x1 in intervals:
            if not merged or x0 > merged[-1][1]:
                merged.append([x0, x1])
            else:
                merged[-1][1] = max(merged[-1][1], x1)

        gaps = []

        for index in range(len(merged) - 1):
            gap_left = merged[index][1]
            gap_right = merged[index + 1][0]

            if gap_right - gap_left >= MIN_GUTTER_WIDTH:
                gaps.append((gap_left, gap_right))

        band_gaps.append(gaps)

    # Generate candidate gaps from all vertical bands.
    candidates = []

    for gaps in band_gaps:
        for gap_left, gap_right in gaps:
            midpoint = (gap_left + gap_right) / 2

            if central_min <= midpoint <= central_max:
                candidates.append((gap_left, gap_right))

    if not candidates:
        return None

    # Evaluate how consistently each candidate is empty
    # across vertical bands.
    evaluated = []

    for gap_left, gap_right in candidates:
        midpoint = (gap_left + gap_right) / 2

        supporting_bands = 0

        for gaps in band_gaps:
            matched = any(
                left <= midpoint <= right
                and (right - left) >= MIN_GUTTER_WIDTH
                for left, right in gaps
            )

            if matched:
                supporting_bands += 1

        evaluated.append({
            "gutter_left": gap_left,
            "gutter_right": gap_right,
            "split_x": midpoint,
            "gap_width": gap_right - gap_left,
            "supporting_bands": supporting_bands
        })

    # Prefer wide gaps that persist across several bands.
    best = max(
        evaluated,
        key=lambda item: (
            item["supporting_bands"],
            item["gap_width"]
        )
    )

    if best["supporting_bands"] < 3:
        return None

    split_x = best["split_x"]

    left_words = [
        word for word in valid_words
        if (word["x0"] + word["x1"]) / 2 < split_x
    ]

    right_words = [
        word for word in valid_words
        if (word["x0"] + word["x1"]) / 2 >= split_x
    ]

    if (
        len(left_words) < MIN_WORDS_PER_SIDE
        or len(right_words) < MIN_WORDS_PER_SIDE
    ):
        return None

    evidence = {
        **best,
        "left_word_count": len(left_words),
        "right_word_count": len(right_words),
        "supporting_bands": best["supporting_bands"]
    }

    return (
        best["gutter_left"],
        best["gutter_right"],
        split_x,
        evidence
    )

# ============================================================
# LOGICAL PAGE NUMBER FROM FOOTER
# ============================================================

def detect_footer_page_number(words, side, page_height, page_width):
    """
    Read a numeric page label only from the outer footer margin.

    Returns None when no suitable numeric footer is found.
    """

    candidates = []

    for word in words:
        text = word["text"].strip()
        bbox = word["bbox"]

        if not bbox:
            continue

        x0, y0, x1, y1 = bbox

        # Only inspect the bottom 10% of the page.
        if y0 < page_height * 0.90:
            continue

        # Printed page labels are expected near the outer edge.
        if side == "left" and x1 > page_width * 0.15:
            continue

        if side == "right" and x0 < page_width * 0.85:
            continue

        if re.fullmatch(r"\d{1,4}", text):
            candidates.append({
                "number": int(text),
                "y": y0
            })

    if not candidates:
        return None

    # Prefer the lowest numeric footer candidate.
    return max(candidates, key=lambda item: item["y"])["number"]


# ============================================================
# EXTRACT ONE REGION
# ============================================================

def extract_region(
    page,
    physical_page_number,
    side,
    clip,
    split_status
):
    page_text = reconstruct_region_text(page, clip)
    words = extract_words(page, clip)
    blocks = extract_blocks(page, clip)
    tables, table_warnings = extract_tables(page, clip)
    images = extract_images(page, clip)

    image_blocks = [
        block for block in blocks
        if block["type"] == "image"
    ]

    assessment = assess_page_content(
        words,
        images,
        image_blocks
    )

    statistics = calculate_word_statistics(words)

    footer_number = detect_footer_page_number(
        words,
        side,
        page.rect.height,
        page.rect.width
    )

    warnings = list(table_warnings)

    if footer_number is None:
        warnings.append(
            "Printed logical page number was not confidently identified."
        )

    if not words and images:
        warnings.append(
            "No native selectable words found in this logical region. "
            "OCR assessment is recommended."
        )

    return {
        "logical_page_number": footer_number,
        "logical_page_side": side,
        "physical_page_number": physical_page_number,
        "region_bbox": clean_bbox(clip),
        "text": page_text,
        "words": words,
        "blocks": blocks,
        "tables": tables,
        "images": images,
        "layout": create_layout_information(
            blocks,
            images,
            split_status
        ),
        "content_assessment": assessment,
        "statistics": {
            "character_count": len(page_text),
            "word_count": statistics["total_words"],
            "block_count": len(blocks),
            "table_count": len(tables),
            "image_count": len(images),
            "image_block_count": len(image_blocks)
        },
        "has_text": bool(page_text.strip()),
        "needs_ocr": assessment["needs_ocr"],
        "warnings": warnings
    }


# ============================================================
# EXTRACT ONE PHYSICAL PAGE
# ============================================================

def extract_page(page):
    """
    Preserve the original complete physical-page extraction.
    """

    page_text = page.get_text("text", sort=True)
    words = extract_words(page)
    blocks = extract_blocks(page)
    tables, table_warnings = extract_tables(page)
    images = extract_images(page)

    image_blocks = [
        block for block in blocks
        if block["type"] == "image"
    ]

    assessment = assess_page_content(
        words,
        images,
        image_blocks
    )

    statistics = calculate_word_statistics(words)

    warnings = list(table_warnings)

    if not words and images:
        warnings.append(
            "No native selectable words found. "
            "Image OCR assessment is recommended."
        )

    elif words and images:
        warnings.append(
            "This page contains both selectable text and images. "
            "Check image regions for additional text."
        )

    return {
        "physical_page_number": page.number + 1,
        "page_information": {
            "width": round(page.rect.width, 2),
            "height": round(page.rect.height, 2),
            "rotation": page.rotation,
            "page_bbox": clean_bbox(page.rect),
            "page_area": round(
                page.rect.width * page.rect.height,
                2
            )
        },
        "text": page_text,
        "words": words,
        "blocks": blocks,
        "tables": tables,
        "images": images,
        "layout": create_layout_information(
            blocks,
            images,
            "physical_page_not_split"
        ),
        "content_assessment": assessment,
        "statistics": {
            "character_count": len(page_text),
            "word_count": statistics["total_words"],
            "block_count": len(blocks),
            "table_count": len(tables),
            "image_count": len(images),
            "image_block_count": len(image_blocks)
        },
        "has_text": bool(page_text.strip()),
        "needs_ocr": assessment["needs_ocr"],
        "warnings": warnings
    }


# ============================================================
# EXTRACT LOGICAL PAGES FROM A PHYSICAL PAGE
# ============================================================

def extract_logical_pages(page):
    """
    Extract a physical PDF page as separate logical regions
    when a central gutter is detected.
    """

    physical_page_number = page.number + 1

    gutter = detect_spread_gutter(page)

    if gutter is None:
        logger.warning(
            "No central gutter detected on physical page %s",
            physical_page_number
        )

        return [
            extract_region(
                page=page,
                physical_page_number=physical_page_number,
                side="single",
                clip=pymupdf.Rect(page.rect),
                split_status="not_split_no_confident_gutter"
            )
        ]

    gutter_left, gutter_right, split_x, evidence = gutter

    page_rect = page.rect

    left_clip = pymupdf.Rect(
        page_rect.x0,
        page_rect.y0,
        split_x,
        page_rect.y1
    )

    right_clip = pymupdf.Rect(
        split_x,
        page_rect.y0,
        page_rect.x1,
        page_rect.y1
    )

    split_status = "split_by_detected_central_gutter"

    left_page = extract_region(
        page=page,
        physical_page_number=physical_page_number,
        side="left",
        clip=left_clip,
        split_status=split_status
    )

    right_page = extract_region(
        page=page,
        physical_page_number=physical_page_number,
        side="right",
        clip=right_clip,
        split_status=split_status
    )

    gutter_information = {
        "gutter_left": round(gutter_left, 2),
        "gutter_right": round(gutter_right, 2),
        "split_x": round(split_x, 2),
        "gap_width": round(evidence["gap_width"], 2),
        "left_word_count": evidence["left_word_count"],
        "right_word_count": evidence["right_word_count"],
        "supporting_bands": evidence["supporting_bands"]
    }

    left_page["gutter_detection"] = gutter_information
    right_page["gutter_detection"] = gutter_information

    return [left_page, right_page]

# ============================================================
# PAGE NUMBER VALIDATION
# ============================================================

def validate_page_numbers(
    page_numbers: Iterable[int] | None,
    total_pages: int
):
    if page_numbers is None:
        return list(range(1, total_pages + 1))

    if isinstance(page_numbers, (str, bytes)):
        raise ValueError(
            "Page numbers must be an iterable of integers, not a string."
        )

    try:
        requested_pages = list(page_numbers)
    except TypeError:
        raise ValueError("Invalid page number collection.")

    if not requested_pages:
        raise ValueError(
            "At least one physical page number is required."
        )

    validated_pages = []

    for page_number in requested_pages:
        if isinstance(page_number, bool) or not isinstance(
            page_number, int
        ):
            raise ValueError(
                f"Invalid physical page number: {page_number}"
            )

        if page_number < 1 or page_number > total_pages:
            raise ValueError(
                f"Physical page {page_number} is outside "
                f"the valid range 1-{total_pages}."
            )

        if page_number in validated_pages:
            raise ValueError(
                f"Duplicate physical page number: {page_number}"
            )

        validated_pages.append(page_number)

    return validated_pages


# ============================================================
# MAIN PDF PARSER
# ============================================================

def parse_pdf(
    pdf_path: str | Path,
    page_numbers: Iterable[int] | None = None
) -> dict:
    """
    Extract physical pages and independently segmented logical pages.

    page_numbers always refers to 1-based physical PDF page numbers.

    Output:
        pages:
            Original complete physical-page extraction.

        logical_pages:
            Left/right logical regions in reading order.
            These are suitable for logical-page-based chunking.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise ValueError("Provided path is not a file.")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    document = None

    try:
        document = pymupdf.open(str(path))

        if not document.is_pdf:
            raise ValueError(
                "The provided file is not a valid PDF."
            )

        if document.needs_pass:
            raise PermissionError(
                "PDF is password-protected."
            )

        total_pages = document.page_count

        if total_pages == 0:
            raise ValueError("PDF contains no physical pages.")

        selected_pages = validate_page_numbers(
            page_numbers,
            total_pages
        )

        physical_pages = []
        logical_pages = []

        total_physical_words = 0
        total_logical_words = 0
        split_physical_pages = []
        unsplit_physical_pages = []

        for physical_page_number in selected_pages:
            page = document.load_page(
                physical_page_number - 1
            )

            physical_data = extract_page(page)
            physical_pages.append(physical_data)

            logical_data = extract_logical_pages(page)
            logical_pages.extend(logical_data)

            total_physical_words += (
                physical_data["statistics"]["word_count"]
            )

            for logical_page in logical_data:
                total_logical_words += (
                    logical_page["statistics"]["word_count"]
                )

            if len(logical_data) == 2:
                split_physical_pages.append(physical_page_number)
            else:
                unsplit_physical_pages.append(physical_page_number)

            logger.info(
                "Physical page %s processed | "
                "Logical regions: %s | Physical words: %s",
                physical_page_number,
                len(logical_data),
                physical_data["statistics"]["word_count"]
            )

        result = {
            "file_name": path.name,
            "page_count": total_pages,
            "processed_page_count": len(physical_pages),
            "selected_physical_pages": selected_pages,
            "metadata": make_json_safe(document.metadata),

            # Original physical-page output remains available.
            "pages": physical_pages,

            # New logical-page output.
            "logical_pages": logical_pages,

            "statistics": {
                "total_physical_pages": total_pages,
                "processed_physical_pages": len(physical_pages),
                "total_logical_pages_extracted": len(logical_pages),
                "total_physical_words": total_physical_words,
                "total_logical_words": total_logical_words,
                "physical_pages_split_into_two_regions": (
                    split_physical_pages
                ),
                "physical_pages_not_split": unsplit_physical_pages
            }
        }

        logger.info(
            "PDF extraction completed: %s | "
            "Physical pages: %s | Logical pages: %s",
            path.name,
            len(physical_pages),
            len(logical_pages)
        )

        return result

    except (
        FileNotFoundError,
        ValueError,
        PermissionError
    ):
        raise

    except Exception as error:
        logger.exception(
            "PDF extraction failed: %s",
            path.name
        )

        raise RuntimeError(
            f"Unable to extract PDF content: {error}"
        ) from error

    finally:
        if document is not None:
            document.close()
