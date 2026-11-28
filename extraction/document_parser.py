
import logging
from pathlib import Path
from typing import Any, Iterable

import pymupdf


logger = logging.getLogger(__name__)


# ============================================================
# 1. GENERAL HELPERS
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

    if value is None or isinstance(
        value, (str, int, float, bool)
    ):
        return value

    return str(value)


def clean_bbox(bbox):

    if bbox is None:
        return None

    try:
        values = list(bbox)

        if len(values) < 4:
            return None

        x0, y0, x1, y1 = map(float, values[:4])

        return [
            round(x0, 2),
            round(y0, 2),
            round(x1, 2),
            round(y1, 2)
        ]

    except (TypeError, ValueError):
        return None


def calculate_bbox_area(bbox):

    bbox = clean_bbox(bbox)

    if bbox is None:
        return 0.0

    x0, y0, x1, y1 = bbox

    return (
        max(0.0, x1 - x0)
        * max(0.0, y1 - y0)
    )


def calculate_rectangle_union_area(bboxes):
    """
    Calculate the combined area occupied by rectangles.

    Overlapping rectangles are counted only once.

    This is useful when image placements overlap.
    """

    rectangles = []

    for bbox in bboxes:

        bbox = clean_bbox(bbox)

        if bbox is None:
            continue

        x0, y0, x1, y1 = bbox

        if x1 <= x0 or y1 <= y0:
            continue

        rectangles.append((x0, y0, x1, y1))

    if not rectangles:
        return 0.0

    x_coordinates = sorted({
        coordinate
        for rectangle in rectangles
        for coordinate in (rectangle[0], rectangle[2])
    })

    total_area = 0.0

    for index in range(len(x_coordinates) - 1):

        left = x_coordinates[index]
        right = x_coordinates[index + 1]

        if right <= left:
            continue

        intervals = []

        for x0, y0, x1, y1 in rectangles:

            if x0 < right and x1 > left:
                intervals.append((y0, y1))

        intervals.sort()

        covered_height = 0.0

        if intervals:

            current_start, current_end = intervals[0]

            for start, end in intervals[1:]:

                if start <= current_end:
                    current_end = max(current_end, end)

                else:
                    covered_height += current_end - current_start
                    current_start, current_end = start, end

            covered_height += current_end - current_start

        total_area += (right - left) * covered_height

    return total_area


def calculate_page_coverage(bboxes, page_area):

    if page_area <= 0:
        return 0.0

    union_area = calculate_rectangle_union_area(bboxes)

    return min(union_area / page_area, 1.0)


def calculate_word_statistics(words):

    return {
        "total_words": len(words),
        "total_characters": sum(
            len(word["text"])
            for word in words
        )
    }


# ============================================================
# 2. EXTRACT WORDS
# ============================================================

def extract_words(page):
    """
    Extract selectable words with their PDF coordinates.

    Coordinates are retained in the page coordinate system.
    """

    extracted_words = []

    words = page.get_text("words", sort=True)

    for word_index, word in enumerate(words):

        if len(word) < 8:
            continue

        x0, y0, x1, y1, text, block_no, line_no, word_no = word[:8]

        extracted_words.append({
            "word_id": word_index + 1,
            "text": str(text),
            "bbox": clean_bbox([x0, y0, x1, y1]),
            "block_number": block_no,
            "line_number": line_no,
            "word_number": word_no,
            "source": "native_pdf"
        })

    return extracted_words


# ============================================================
# 3. EXTRACT TEXT BLOCKS, LINES AND SPANS
# ============================================================

def extract_blocks(page):
    """
    Extract native PDF text and image blocks.

    Text blocks contain lines and spans.

    Image blocks contain image placement information.

    A block is a geometric extraction unit, not necessarily
    a complete semantic paragraph.
    """

    extracted_blocks = []

    page_data = page.get_text("dict", sort=True)

    for block_index, block in enumerate(
        page_data.get("blocks", [])
    ):

        block_type = block.get("type", 0)

        # ----------------------------------------------------
        # TEXT BLOCK
        # ----------------------------------------------------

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
                        "descender": span.get("descender"),
                    })

                    line_text_parts.append(span_text)

                line_text = "".join(line_text_parts)

                extracted_lines.append({
                    "line_number": line_index + 1,
                    "text": line_text,
                    "bbox": clean_bbox(line.get("bbox")),
                    "spans": extracted_spans,
                    "writing_direction": line.get("dir"),
                    "wmode": line.get("wmode"),
                })

            block_text = "\n".join(
                line["text"]
                for line in extracted_lines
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

        # ----------------------------------------------------
        # IMAGE BLOCK
        # ----------------------------------------------------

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

            # Preserve unexpected block types as well.
            extracted_blocks.append({
                "block_number": block_index + 1,
                "type": "unknown",
                "original_type": block_type,
                "bbox": clean_bbox(block.get("bbox")),
                "source": "native_pdf"
            })

    return extracted_blocks


# ============================================================
# 4. EXTRACT NATIVE TABLES
# ============================================================

def extract_tables(page):
    """
    Detect native PDF tables.

    Preserves:
    - Table bounding box
    - Row and column numbers
    - Individual cell text
    - Individual cell bounding boxes
    - Original extracted row structure

    Important:
    PyMuPDF may combine multiple logical rows into one
    extracted row. This function preserves its evidence
    instead of guessing how to split those rows.
    """

    extracted_tables = []
    warnings = []

    if not hasattr(page, "find_tables"):

        warnings.append(
            "Current PyMuPDF version does not support find_tables()."
        )

        return extracted_tables, warnings

    try:

        table_finder = page.find_tables()

        for table_index, table in enumerate(
            table_finder.tables
        ):

            extracted_rows = []

            raw_rows = table.extract()

            table_row_objects = getattr(
                table,
                "rows",
                []
            )

            for row_index, row_data in enumerate(raw_rows):

                extracted_cells = []

                row_object = (
                    table_row_objects[row_index]
                    if row_index < len(table_row_objects)
                    else None
                )

                row_cell_bboxes = (
                    getattr(row_object, "cells", [])
                    if row_object is not None
                    else []
                )

                for column_index, cell_text in enumerate(row_data):

                    cell_bbox = (
                        row_cell_bboxes[column_index]
                        if column_index < len(row_cell_bboxes)
                        else None
                    )

                    extracted_cells.append({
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
                    "cells": extracted_cells,
                    "cell_count": len(extracted_cells)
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

        warnings.append(
            f"Native table extraction failed: {error}"
        )

    return extracted_tables, warnings


# ============================================================
# 5. EXTRACT IMAGE PLACEMENTS
# ============================================================

def extract_images(page):
    """
    Extract displayed image placements and metadata.

    Does not extract image binary data.

    A displayed image placement is not necessarily a
    complete independent image object.
    """

    extracted_images = []

    try:

        images = page.get_image_info(xrefs=True)

        for image_index, image in enumerate(images):

            extracted_images.append({
                "image_number": image_index + 1,
                "bbox": clean_bbox(image.get("bbox")),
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

    except Exception as error:

        logger.exception(
            "Image extraction failed on physical page %s",
            page.number + 1
        )

    return extracted_images


# ============================================================
# 6. PAGE CONTENT ASSESSMENT
# ============================================================

def assess_page_content(
    words,
    text_blocks,
    images,
    image_blocks
):
    """
    Assess the available native PDF extraction evidence.

    This is not a final scanned/digital classifier.

    Image placements may contain:
    - Scanned text
    - Photographs
    - Logos
    - Charts
    - Decorative graphics

    Therefore image presence alone does not prove OCR
    is required.
    """

    word_count = len(words)

    character_count = sum(
        len(word["text"])
        for word in words
    )

    has_selectable_text = (
        word_count > 0
        and character_count > 0
    )

    has_images = bool(images or image_blocks)

    if not has_selectable_text and has_images:

        ocr_scope = "full_page_or_image_region_review"

        explanation = (
            "No selectable words were extracted, but image "
            "content exists. OCR assessment is required."
        )

    elif has_selectable_text and has_images:

        ocr_scope = "image_region_review"

        explanation = (
            "Selectable text and image content coexist. "
            "Image regions may contain additional text."
        )

    elif has_selectable_text:

        ocr_scope = "not_indicated_by_native_extraction"

        explanation = (
            "Selectable text was extracted and no image "
            "placements were detected."
        )

    else:

        ocr_scope = "manual_content_review"

        explanation = (
            "No selectable text or image placements were detected. "
            "Other vector or unusual content may exist."
        )

    return {
        "has_selectable_text": has_selectable_text,
        "has_image_content": has_images,
        "has_potential_hybrid_content": (
            has_selectable_text and has_images
        ),
        "ocr_scope": ocr_scope,
        "explanation": explanation,

        # Backward-compatible field.
        # True only when no selectable text was found.
        "needs_ocr": not has_selectable_text
    }


# ============================================================
# 7. CREATE LAYOUT EVIDENCE
# ============================================================

def create_layout_information(blocks, images):

    text_blocks = [
        block
        for block in blocks
        if block["type"] == "text"
    ]

    image_blocks = [
        block
        for block in blocks
        if block["type"] == "image"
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

        "column_detection_status": "not_performed",
        "spread_detection_status": "not_performed",
        "reading_order_status": "native_pdf_basic_order",
        "layout_classification_status": "evidence_collection_only"
    }


# ============================================================
# 8. EXTRACT ONE PHYSICAL PAGE
# ============================================================

def extract_page(page):

    # --------------------------------------------------------
    # NATIVE TEXT
    # --------------------------------------------------------

    page_text = page.get_text(
        "text",
        sort=True
    )

    words = extract_words(page)

    blocks = extract_blocks(page)

    # --------------------------------------------------------
    # TABLES
    # --------------------------------------------------------

    tables, table_warnings = extract_tables(page)

    # --------------------------------------------------------
    # IMAGES
    # --------------------------------------------------------

    images = extract_images(page)

    image_blocks = [
        block
        for block in blocks
        if block["type"] == "image"
    ]

    # --------------------------------------------------------
    # CONTENT ASSESSMENT
    # --------------------------------------------------------

    content_assessment = assess_page_content(
        words,
        blocks,
        images,
        image_blocks
    )

    # --------------------------------------------------------
    # LAYOUT EVIDENCE
    # --------------------------------------------------------

    layout_information = create_layout_information(
        blocks,
        images
    )

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    word_statistics = calculate_word_statistics(words)

    page_area = (
        page.rect.width
        * page.rect.height
    )

    image_bboxes = [
        image["bbox"]
        for image in images
        if image["bbox"] is not None
    ]

    text_bboxes = [
        block["bbox"]
        for block in blocks
        if (
            block["type"] == "text"
            and block["bbox"] is not None
        )
    ]

    statistics = {
        "character_count": len(page_text),
        "word_count": word_statistics["total_words"],
        "block_count": len(blocks),
        "table_count": len(tables),
        "image_count": len(images),
        "image_block_count": len(image_blocks),
        "text_block_count": len(text_bboxes),

        "image_coverage": round(
            calculate_page_coverage(
                image_bboxes,
                page_area
            ),
            4
        ),

        "text_block_coverage": round(
            calculate_page_coverage(
                text_bboxes,
                page_area
            ),
            4
        )
    }

    # --------------------------------------------------------
    # WARNINGS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # FINAL PAGE RESULT
    # --------------------------------------------------------

    return {
        "physical_page_number": page.number + 1,

        "page_information": {
            "width": round(page.rect.width, 2),
            "height": round(page.rect.height, 2),
            "rotation": page.rotation,
            "page_bbox": clean_bbox(page.rect),
            "page_area": round(page_area, 2)
        },

        "text": page_text,

        "words": words,
        "blocks": blocks,
        "tables": tables,
        "images": images,

        "layout": layout_information,

        "content_assessment": content_assessment,

        "statistics": statistics,

        # Backward-compatible fields.
        "has_text": bool(page_text.strip()),
        "needs_ocr": content_assessment["needs_ocr"],

        "warnings": warnings
    }


# ============================================================
# 9. VALIDATE PHYSICAL PAGE SELECTION
# ============================================================

def validate_page_numbers(
    page_numbers: Iterable[int] | None,
    total_pages: int
):
    """
    Accept 1-based physical PDF page numbers.

    None means all pages.

    Examples:
        None
        [1, 3, 5]
        [8, 9, 10]
    """

    if page_numbers is None:
        return list(range(1, total_pages + 1))

    if isinstance(page_numbers, (str, bytes)):
        raise ValueError(
            "Page numbers must be an iterable of integers, "
            "not a string."
        )

    try:
        requested_pages = list(page_numbers)

    except TypeError:
        raise ValueError(
            "Invalid page number collection."
        )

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
# 10. MAIN PDF PARSER
# ============================================================

def parse_pdf(
    pdf_path: str | Path,
    page_numbers: Iterable[int] | None = None
) -> dict:
    """
    Extract native PDF content.

    Parameters
    ----------
    pdf_path:
        PDF file path.

    page_numbers:
        Optional 1-based physical PDF page numbers.

        None extracts all pages.

    Extracts
    --------
    - Native selectable text
    - Word coordinates
    - Text blocks
    - Lines and spans
    - Font information
    - Native table candidates and cell coordinates
    - Image placements
    - Page geometry
    - Content assessment
    - Layout evidence

    Does not perform
    ----------------
    - OCR
    - Advanced column detection
    - Two-page spread classification
    - Semantic reading-order reconstruction
    - Logical page-number recognition
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            "Provided path is not a file."
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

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
            raise ValueError(
                "PDF contains no physical pages."
            )

        selected_pages = validate_page_numbers(
            page_numbers,
            total_pages
        )

        pages = []

        total_characters = 0
        total_words = 0
        total_blocks = 0
        total_tables = 0
        total_images = 0

        pages_without_text = []
        pages_with_images = []
        pages_with_hybrid_content = []

        # ----------------------------------------------------
        # PROCESS SELECTED PHYSICAL PAGES
        # ----------------------------------------------------

        for physical_page_number in selected_pages:

            page = document.load_page(
                physical_page_number - 1
            )

            page_data = extract_page(page)

            pages.append(page_data)

            stats = page_data["statistics"]

            total_characters += stats["character_count"]
            total_words += stats["word_count"]
            total_blocks += stats["block_count"]
            total_tables += stats["table_count"]
            total_images += stats["image_count"]

            assessment = page_data["content_assessment"]

            if not assessment["has_selectable_text"]:
                pages_without_text.append(
                    physical_page_number
                )

            if assessment["has_image_content"]:
                pages_with_images.append(
                    physical_page_number
                )

            if assessment["has_potential_hybrid_content"]:
                pages_with_hybrid_content.append(
                    physical_page_number
                )

            logger.info(
                (
                    "Physical page %s processed | "
                    "Words: %s | Blocks: %s | "
                    "Tables: %s | Images: %s"
                ),
                physical_page_number,
                stats["word_count"],
                stats["block_count"],
                stats["table_count"],
                stats["image_count"]
            )

        # ----------------------------------------------------
        # DOCUMENT RESULT
        # ----------------------------------------------------

        result = {
            "file_name": path.name,

            "page_count": total_pages,

            "processed_page_count": len(pages),

            "selected_physical_pages": selected_pages,

            "metadata": make_json_safe(
                document.metadata
            ),

            "pages": pages,

            "statistics": {
                "total_physical_pages": total_pages,
                "processed_pages": len(pages),
                "total_characters": total_characters,
                "total_words": total_words,
                "total_blocks": total_blocks,
                "total_tables_detected": total_tables,
                "total_images": total_images,

                "pages_without_selectable_text": (
                    len(pages_without_text)
                ),

                "pages_with_images": len(pages_with_images),

                "pages_with_potential_hybrid_content": (
                    len(pages_with_hybrid_content)
                ),

                "pages_requiring_ocr_assessment": (
                    pages_without_text
                ),

                "pages_requiring_image_region_review": (
                    pages_with_hybrid_content
                )
            }
        }

        logger.info(
            (
                "PDF native extraction completed: %s | "
                "Processed: %s/%s pages | Words: %s"
            ),
            path.name,
            len(pages),
            total_pages,
            total_words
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
