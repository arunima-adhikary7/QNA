
import logging
import unicodedata

logger = logging.getLogger(__name__)


# ============================================================
# 1. BASIC TEXT VALIDATION
# ============================================================

def validate_text(text: str) -> dict:

    if not isinstance(text, str):
        text = ""

    stripped_text = text.strip()

    character_count = len(stripped_text)

    meaningful_characters = sum(
        char.isalnum() for char in stripped_text
    )

    replacement_count = stripped_text.count("\uFFFD")

    control_count = sum(
        unicodedata.category(char) == "Cc"
        and char not in "\n\r\t"
        for char in stripped_text
    )

    unusual_count = sum(
        unicodedata.category(char) in {"Co", "Cn"}
        for char in stripped_text
    )

    warnings = []

    if character_count == 0:
        warnings.append("No selectable text found.")

    if character_count > 0 and meaningful_characters == 0:
        warnings.append("No meaningful letters or digits found.")

    if replacement_count:
        warnings.append("Replacement characters detected.")

    if control_count:
        warnings.append("Unexpected control characters detected.")

    if unusual_count:
        warnings.append("Unusual Unicode characters detected.")

    return {
        "character_count": character_count,
        "meaningful_characters": meaningful_characters,
        "replacement_characters": replacement_count,
        "control_characters": control_count,
        "unusual_unicode_characters": unusual_count,
        "warnings": warnings,
    }


# ============================================================
# 2. BOUNDING BOX VALIDATION
# ============================================================

def validate_bbox(bbox, page_width, page_height):

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False, "Invalid bounding box format."

    try:
        x0, y0, x1, y1 = map(float, bbox)
    except (TypeError, ValueError):
        return False, "Bounding box contains non-numeric values."

    if not all(
        value == value and abs(value) != float("inf")
        for value in (x0, y0, x1, y1)
    ):
        return False, "Bounding box contains invalid coordinates."

    if x1 <= x0 or y1 <= y0:
        return False, "Bounding box has zero or negative dimensions."

    if (
        x0 < -1 or y0 < -1
        or x1 > page_width + 1
        or y1 > page_height + 1
    ):
        return False, "Bounding box extends outside the page."

    return True, None


# ============================================================
# 3. WORD VALIDATION
# ============================================================

def validate_words(words, page_width, page_height):

    warnings = []

    if not isinstance(words, list):
        return {
            "word_count": 0,
            "invalid_coordinates": 0,
            "empty_words": 0,
            "warnings": ["Word data is not a list."],
        }

    invalid_coordinates = 0
    empty_words = 0

    for index, word in enumerate(words):

        if not isinstance(word, dict):
            invalid_coordinates += 1
            warnings.append(
                f"Word entry {index + 1} is not a dictionary."
            )
            continue

        word_text = word.get("text")

        if not isinstance(word_text, str) or not word_text.strip():
            empty_words += 1

        valid, error = validate_bbox(
            word.get("bbox"),
            page_width,
            page_height,
        )

        if not valid:
            invalid_coordinates += 1
            warnings.append(
                f"Word {index + 1}: {error}"
            )

    if empty_words:
        warnings.append("Empty word entries detected.")

    if invalid_coordinates:
        warnings.append("Invalid word coordinates detected.")

    return {
        "word_count": len(words),
        "invalid_coordinates": invalid_coordinates,
        "empty_words": empty_words,
        "warnings": warnings,
    }


# ============================================================
# 4. BLOCK AND LINE VALIDATION
# ============================================================

def validate_blocks(blocks, page_width, page_height):

    warnings = []

    if not isinstance(blocks, list):
        return {
            "block_count": 0,
            "invalid_coordinates": 0,
            "invalid_lines": 0,
            "warnings": ["Block data is not a list."],
        }

    invalid_coordinates = 0
    invalid_lines = 0

    for block_index, block in enumerate(blocks):

        if not isinstance(block, dict):
            invalid_coordinates += 1
            warnings.append(
                f"Block {block_index + 1} is not a dictionary."
            )
            continue

        valid, error = validate_bbox(
            block.get("bbox"),
            page_width,
            page_height,
        )

        if not valid:
            invalid_coordinates += 1
            warnings.append(
                f"Block {block_index + 1}: {error}"
            )

        if block.get("type") == "text":

            lines = block.get("lines", [])

            if not isinstance(lines, list):
                invalid_lines += 1
                warnings.append(
                    f"Block {block_index + 1} has invalid line data."
                )
                continue

            for line_index, line in enumerate(lines):

                if not isinstance(line, dict):
                    invalid_lines += 1
                    continue

                if not isinstance(line.get("text"), str):
                    invalid_lines += 1

                if not isinstance(line.get("spans"), list):
                    invalid_lines += 1

    if invalid_coordinates:
        warnings.append("Invalid block coordinates detected.")

    if invalid_lines:
        warnings.append("Invalid line or span structure detected.")

    return {
        "block_count": len(blocks),
        "invalid_coordinates": invalid_coordinates,
        "invalid_lines": invalid_lines,
        "warnings": warnings,
    }


# ============================================================
# 5. TABLE VALIDATION
# ============================================================

def validate_tables(tables):

    warnings = []

    if not isinstance(tables, list):
        return {
            "table_count": 0,
            "invalid_tables": 1,
            "warnings": ["Table data is not a list."],
        }

    invalid_tables = 0

    for table_index, table in enumerate(tables):

        if not isinstance(table, dict):
            invalid_tables += 1
            continue

        rows = table.get("rows", [])

        if not isinstance(rows, list) or not rows:
            invalid_tables += 1
            warnings.append(
                f"Table {table_index + 1} has no rows."
            )
            continue

        expected_columns = table.get("column_count")

        if not isinstance(expected_columns, int) or expected_columns <= 0:
            invalid_tables += 1
            warnings.append(
                f"Table {table_index + 1} has invalid column count."
            )
            continue

        for row_index, row in enumerate(rows):

            if not isinstance(row, dict):
                invalid_tables += 1
                warnings.append(
                    f"Table {table_index + 1}, row {row_index + 1} is invalid."
                )
                continue

            cells = row.get("cells", [])

            if not isinstance(cells, list):
                invalid_tables += 1
                continue

            if len(cells) != expected_columns:
                warnings.append(
                    f"Table {table_index + 1}, row {row_index + 1}: "
                    f"expected {expected_columns} cells, got {len(cells)}."
                )

    if invalid_tables:
        warnings.append("Invalid table structures detected.")

    return {
        "table_count": len(tables),
        "invalid_tables": invalid_tables,
        "warnings": warnings,
    }


# ============================================================
# 6. IMAGE VALIDATION
# ============================================================

def validate_images(images, page_width, page_height):

    warnings = []

    if not isinstance(images, list):
        return {
            "image_count": 0,
            "invalid_coordinates": 0,
            "warnings": ["Image data is not a list."],
        }

    invalid_coordinates = 0

    for index, image in enumerate(images):

        if not isinstance(image, dict):
            invalid_coordinates += 1
            continue

        valid, error = validate_bbox(
            image.get("bbox"),
            page_width,
            page_height,
        )

        if not valid:
            invalid_coordinates += 1
            warnings.append(
                f"Image {index + 1}: {error}"
            )

    return {
        "image_count": len(images),
        "invalid_coordinates": invalid_coordinates,
        "warnings": warnings,
    }


# ============================================================
# 7. VALIDATE ONE PAGE
# ============================================================

def validate_page(page):

    warnings = []

    if not isinstance(page, dict):
        return {
            "page_number": None,
            "quality_check": "WARNING",
            "warnings": ["Invalid page structure."],
        }

    # Text validation
    text_report = validate_text(page.get("text", ""))

    warnings.extend(text_report["warnings"])

    # Page dimensions
    page_info = page.get("page_information", {})

    page_width = page_info.get("width", 0)
    page_height = page_info.get("height", 0)

    try:
        page_width = float(page_width)
        page_height = float(page_height)

        if (
            not page_width > 0
            or not page_height > 0
            or not float("-inf") < page_width < float("inf")
            or not float("-inf") < page_height < float("inf")
        ):
            raise ValueError

    except (TypeError, ValueError):
        page_width = 0
        page_height = 0
        warnings.append("Invalid page dimensions.")

    # Word validation
    word_report = validate_words(
        page.get("words", []),
        page_width,
        page_height,
    )

    warnings.extend(word_report["warnings"])

    # Block validation
    block_report = validate_blocks(
        page.get("blocks", []),
        page_width,
        page_height,
    )

    warnings.extend(block_report["warnings"])

    # Table validation
    table_report = validate_tables(
        page.get("tables", [])
    )

    warnings.extend(table_report["warnings"])

    # Image validation
    image_report = validate_images(
        page.get("images", []),
        page_width,
        page_height,
    )

    warnings.extend(image_report["warnings"])

    return {
"page_number": page.get(
    "physical_page_number",
    page.get("page_number")
),
        "text_validation": text_report,

        "word_validation": word_report,

        "block_validation": block_report,

        "table_validation": table_report,

        "image_validation": image_report,

        "warnings": warnings,

        "quality_check": "WARNING" if warnings else "PASSED",
    }


# ============================================================
# 8. MAIN DOCUMENT VALIDATOR
# ============================================================

def validate_extraction(parsed_document: dict) -> dict:

    if not isinstance(parsed_document, dict):
        raise ValueError("Parsed document must be a dictionary.")

    pages = parsed_document.get("pages", [])

    if not isinstance(pages, list) or not pages:
        raise ValueError("No extracted pages were provided.")

    page_reports = []

    pages_with_warnings = 0

    total_characters = 0
    total_words = 0
    total_blocks = 0
    total_tables = 0
    total_images = 0

    for page in pages:

        report = validate_page(page)

        page_reports.append(report)

        if report["quality_check"] == "WARNING":
            pages_with_warnings += 1

        text_report = report.get("text_validation", {})
        word_report = report.get("word_validation", {})
        block_report = report.get("block_validation", {})
        table_report = report.get("table_validation", {})
        image_report = report.get("image_validation", {})

        total_characters += text_report.get("character_count", 0)
        total_words += word_report.get("word_count", 0)
        total_blocks += block_report.get("block_count", 0)
        total_tables += table_report.get("table_count", 0)
        total_images += image_report.get("image_count", 0)

    return {
        "file_name": parsed_document.get("file_name"),

        "total_pages": len(pages),

        "total_characters": total_characters,

        "total_words": total_words,

        "total_blocks": total_blocks,

        "total_tables": total_tables,

        "total_images": total_images,

        "pages_with_warnings": pages_with_warnings,

        "pages_passed": len(pages) - pages_with_warnings,

        "page_reports": page_reports,
    }
