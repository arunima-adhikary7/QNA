
import json
import re
import unicodedata

from pathlib import Path
from datetime import datetime, timezone


# ---------------------------------------------------------
# 1. UNICODE NORMALIZATION
# ---------------------------------------------------------

def normalize_unicode(text):
    """
    Normalize canonically equivalent Unicode characters.

    NFC preserves compatibility distinctions that NFKC
    might otherwise change.
    """
    return unicodedata.normalize("NFC", text)


# ---------------------------------------------------------
# 2. LINE ENDING NORMALIZATION
# ---------------------------------------------------------

def normalize_line_endings(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------
# 3. CONTROL CHARACTER HANDLING
# ---------------------------------------------------------

def remove_control_characters(text):
    """
    Remove unwanted control characters.

    Preserve:
    - Newlines
    - Tabs
    - Form feeds
    """

    preserved = {"\n", "\t", "\f"}

    return "".join(
        char
        for char in text
        if char in preserved
        or unicodedata.category(char) != "Cc"
    )


# ---------------------------------------------------------
# 4. CONSERVATIVE WHITESPACE NORMALIZATION
# ---------------------------------------------------------

def normalize_whitespace(text):
    """
    Normalize whitespace without collapsing meaningful
    horizontal spacing or paragraph boundaries.
    """

    text = text.replace("\u00a0", " ")

    lines = text.split("\n")

    cleaned_lines = [
        line.strip(" \t")
        for line in lines
    ]

    text = "\n".join(cleaned_lines)

    text = re.sub(r"\n{4,}", "\n\n\n", text)

    return text.strip()


# ---------------------------------------------------------
# 5. PAGE TEXT COLLECTION
# ---------------------------------------------------------

def collect_text(page):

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

            if not isinstance(block, dict):
                continue

            value = block.get("text")

            if isinstance(value, str):
                parts.append(value)

        return "\n".join(parts)

    return ""


# ---------------------------------------------------------
# 6. TEXT CLEANING
# ---------------------------------------------------------

def clean_page_text(original_text):

    if not isinstance(original_text, str):
        original_text = ""

    cleaned = normalize_unicode(original_text)

    cleaned = normalize_line_endings(cleaned)

    cleaned = remove_control_characters(cleaned)

    cleaned = normalize_whitespace(cleaned)

    return {
        "original_text": original_text,
        "cleaned_text": cleaned,

        "original_characters": len(original_text),
        "cleaned_characters": len(cleaned),

        "characters_changed": original_text != cleaned,

        "empty_after_cleaning": not bool(cleaned.strip()),
    }


# ---------------------------------------------------------
# 7. CLEAN PAGE RECORD
# ---------------------------------------------------------

def clean_page_record(page, index, page_type):

    if not isinstance(page, dict):
        return None

    original_text = collect_text(page)

    cleaning_result = clean_page_text(original_text)

    cleaned_page = dict(page)

    # Preserve source metadata and add cleaning results.
    cleaned_page.update(cleaning_result)

    if page_type == "logical":

        cleaned_page.setdefault(
            "logical_page_number",
            None
        )

        cleaned_page.setdefault(
            "physical_page_number",
            None
        )

        cleaned_page.setdefault(
            "side",
            None
        )

    else:

        cleaned_page.setdefault(
            "physical_page_number",
            page.get("page_number", index)
        )

    return cleaned_page


# ---------------------------------------------------------
# 8. DOCUMENT CLEANING
# ---------------------------------------------------------

def clean_document(raw_data):

    if not isinstance(raw_data, dict):
        raise ValueError(
            "Raw JSON must contain a dictionary."
        )

    raw_pages = raw_data.get("pages", [])

    raw_logical_pages = raw_data.get(
        "logical_pages",
        []
    )

    if not isinstance(raw_pages, list):
        raise ValueError(
            "Raw JSON pages must be a list."
        )

    if not isinstance(raw_logical_pages, list):
        raw_logical_pages = []

    if not raw_pages and not raw_logical_pages:
        raise ValueError(
            "Raw JSON contains neither physical nor logical pages."
        )

    # -----------------------------------------------------
    # Clean physical pages
    # -----------------------------------------------------

    cleaned_pages = []

    for index, page in enumerate(raw_pages, start=1):

        cleaned_page = clean_page_record(
            page,
            index,
            "physical"
        )

        if cleaned_page is not None:
            cleaned_pages.append(cleaned_page)

    # -----------------------------------------------------
    # Clean logical pages independently
    # -----------------------------------------------------

    cleaned_logical_pages = []

    for index, page in enumerate(
        raw_logical_pages,
        start=1
    ):

        cleaned_page = clean_page_record(
            page,
            index,
            "logical"
        )

        if cleaned_page is not None:
            cleaned_logical_pages.append(cleaned_page)

    # -----------------------------------------------------
    # Build physical-page text
    # -----------------------------------------------------

    full_cleaned_text = "\n\n".join(
        page["cleaned_text"]
        for page in cleaned_pages
        if page["cleaned_text"]
    )

    # -----------------------------------------------------
    # Build logical-page text
    # -----------------------------------------------------

    full_logical_cleaned_text = "\n\n".join(
        page["cleaned_text"]
        for page in cleaned_logical_pages
        if page["cleaned_text"]
    )

    # -----------------------------------------------------
    # Calculate statistics
    # -----------------------------------------------------

    total_original_characters = sum(
        page["original_characters"]
        for page in cleaned_pages
    )

    total_cleaned_characters = sum(
        page["cleaned_characters"]
        for page in cleaned_pages
    )

    total_logical_original_characters = sum(
        page["original_characters"]
        for page in cleaned_logical_pages
    )

    total_logical_cleaned_characters = sum(
        page["cleaned_characters"]
        for page in cleaned_logical_pages
    )

    return {

        "document": raw_data.get(
            "filename",
            "unknown.pdf"
        ),

        "filename": raw_data.get(
            "filename",
            "unknown.pdf"
        ),

        "processing_stage": "text_cleaning",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_pages": len(cleaned_pages),

        "total_logical_pages": len(
            cleaned_logical_pages
        ),

        "total_original_characters": (
            total_original_characters
        ),

        "total_cleaned_characters": (
            total_cleaned_characters
        ),

        "total_logical_original_characters": (
            total_logical_original_characters
        ),

        "total_logical_cleaned_characters": (
            total_logical_cleaned_characters
        ),

        # Preserve both representations.
        "pages": cleaned_pages,

        "logical_pages": cleaned_logical_pages,

        "full_cleaned_text": full_cleaned_text,

        "full_logical_cleaned_text": (
            full_logical_cleaned_text
        ),
    }


# ---------------------------------------------------------
# 9. JSON FILE PROCESSING
# ---------------------------------------------------------

def clean_json_file(input_path, output_path=None):

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw JSON file not found: {input_path}"
        )

    if output_path is None:

        output_path = (
            Path("parsed_output")
            / "cleaned"
            / f"{input_path.stem}_cleaned.json"
        )

    output_path = Path(output_path)

    # Never overwrite the input file.
    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "Input and output paths must be different."
        )

    with input_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        raw_data = json.load(file)

    cleaned_data = clean_document(raw_data)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            cleaned_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    return {

        "input_file": str(input_path),

        "output_file": str(output_path),

        "total_pages": cleaned_data["total_pages"],

        "total_logical_pages": (
            cleaned_data["total_logical_pages"]
        ),

        "original_characters": (
            cleaned_data["total_original_characters"]
        ),

        "cleaned_characters": (
            cleaned_data["total_cleaned_characters"]
        ),

        "status": "completed"
    }
