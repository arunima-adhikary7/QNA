
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import redis
from collections import defaultdict, Counter
import math
from redis.commands.search.field import (
    TextField,
    TagField,
    NumericField,
    VectorField,
)
from redis.commands.search.index_definition import (
    IndexDefinition,
    IndexType,
)
from redis.exceptions import ResponseError

from processing.embedding_model import encode_texts


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIMENSION = 384

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 300

MAX_FAQ_SIZE = 2400

# Keep normal-sized tables together.
MAX_TABLE_SIZE = 6000

VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"
CHUNK_OUTPUT_DIR = PROJECT_ROOT / "parsed_output" / "chunks"

REDIS_HOST = "localhost"
REDIS_PORT = 6380

INDEX_NAME = "idx:pdf_chunks"
KEY_PREFIX = "pdf:chunk:"

BATCH_SIZE = 32

HNSW_M = 16
EF_CONSTRUCTION = 200

MIN_BOUNDARY_RATIO = 0.50

# =========================================================
# BM25 + RRF CONFIGURATION
# =========================================================

BM25_K1 = 1.5
BM25_B = 0.75

RRF_K = 60

# Keep the strongest candidates from the fused ranking.
MAX_FUSED_CANDIDATES = 40
# =========================================================
# FAQ DETECTION
# =========================================================

QUESTION_PATTERN = re.compile(
    r"(?im)^\s*(?:Q(?:uestion)?\.?\s*[:.]?\s*|\d+[.)]\s*)(?=\S)"
)

ANSWER_PATTERN = re.compile(
    r"(?im)^\s*(?:Ans(?:wer)?\.?\s*[:.]?\s*)"
)


# =========================================================
# TABLE DETECTION
# =========================================================

TABLE_HEADING_PATTERN = re.compile(
    r"(?i)^\s*(?:"
    r"table\s*[-.:]?\s*\d*|"
    r"annexure|"
    r"schedule|"
    r"statement|"
    r"category|"
    r"maximum\s+time|"
    r"turnaround\s+time|"
    r"premium\s+rates|"
    r"coverage|"
    r"benefits|"
    r"limits|"
    r"deductibles"
    r")\b"
)

OPTION_PATTERN = re.compile(
    r"(?i)^\s*(?:"
    r"[A-E][.)]\s+|"
    r"\([A-E]\)\s+"
    r")\S+"
)

TABLE_ROW_LABEL_PATTERN = re.compile(
    r"^\s*(?:"
    r"[A-E][.)]|"
    r"\([A-E]\)|"
    r"\d+[.)]"
    r")\s+\S+"
)


def is_table_like_line(line):
    """
    Detect common text representations of PDF tables.

    Supports:
    - Pipe-separated rows.
    - Tab-separated rows.
    - Rows separated by multiple spaces.
    - A/B/C/D/E option rows.
    - Numbered table rows.

    A single numbered or lettered line is not enough
    to classify a document section as a table.
    """

    line = line.strip()

    if not line:
        return False

    if "|" in line:
        return len([
            part for part in line.split("|")
            if part.strip()
        ]) >= 2

    if "\t" in line:
        return len([
            part for part in line.split("\t")
            if part.strip()
        ]) >= 2

    columns = re.split(r"\s{2,}", line)

    if len(columns) >= 2:
        return True

    if TABLE_ROW_LABEL_PATTERN.match(line):
        return True

    return False


def find_table_units(text):
    """
    Detect consecutive table-like lines.

    A short preceding line may be included as the table heading.
    Table rows are retained in their original order.
    """

    lines = text.splitlines(keepends=True)

    line_positions = []
    position = 0

    for line in lines:
        line_positions.append({
            "text": line,
            "start": position,
            "end": position + len(line),
        })
        position += len(line)

    table_groups = []
    current_group = []

    for item in line_positions:

        if is_table_like_line(item["text"]):

            current_group.append(item)

        else:

            if len(current_group) >= 2:
                table_groups.append(current_group)

            current_group = []

    if len(current_group) >= 2:
        table_groups.append(current_group)

    tables = []

    for group in table_groups:

        first = group[0]
        last = group[-1]

        start = first["start"]
        end = last["end"]

        # Include a short preceding heading if available.
        previous_lines = [
            item for item in line_positions
            if item["end"] <= start
        ]

        if previous_lines:

            previous = previous_lines[-1]
            previous_text = previous["text"].strip()

            if (
                previous_text
                and len(previous_text) <= 150
                and not is_table_like_line(previous_text)
            ):

                start = previous["start"]

        table_text = text[start:end].strip()

        if not table_text:
            continue

        tables.append({
            "start": start,
            "end": end,
            "text": table_text,
            "type": "table",
        })

    # Remove overlapping table detections.
    unique_tables = []

    for table in tables:

        if unique_tables and table["start"] < unique_tables[-1]["end"]:

            if table["end"] > unique_tables[-1]["end"]:
                unique_tables[-1]["end"] = table["end"]
                unique_tables[-1]["text"] = text[
                    unique_tables[-1]["start"]:table["end"]
                ].strip()

        else:
            unique_tables.append(table)

    print(
        f"[VECTOR] Detected {len(unique_tables)} possible table regions."
    )

    return unique_tables


def extract_table_heading(table_text):
    """
    Extract a short heading from the beginning of a table.
    """

    lines = [
        line.strip()
        for line in table_text.splitlines()
        if line.strip()
    ]

    if not lines:
        return ""

    first_line = lines[0]

    if len(first_line) <= 150:
        return first_line

    return ""


# =========================================================
# REDIS CONNECTION
# =========================================================

_redis_client = None


def get_redis_client():

    global _redis_client

    if _redis_client is None:

        client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            decode_responses=False,
            socket_connect_timeout=5,
            socket_timeout=30,
            health_check_interval=30,
        )

        client.ping()

        _redis_client = client

    return _redis_client


# =========================================================
# CREATE VECTOR INDEX
# =========================================================

def ensure_vector_index():

    client = get_redis_client()

    schema = [
        TextField("text"),

        TagField("document_id"),
        TagField("source_file"),

        NumericField("physical_page_number"),
        NumericField("start_page"),
        NumericField("end_page"),

        TagField("page_numbers"),
        TagField("logical_page_numbers"),
        TagField("sides"),

        NumericField("chunk_index"),
        NumericField("character_count"),

        VectorField(
            "embedding",
            "HNSW",
            {
                "TYPE": "FLOAT32",
                "DIM": MODEL_DIMENSION,
                "DISTANCE_METRIC": "COSINE",
                "M": HNSW_M,
                "EF_CONSTRUCTION": EF_CONSTRUCTION,
            },
        ),
    ]

    try:

        client.ft(INDEX_NAME).create_index(
            schema,
            definition=IndexDefinition(
                prefix=[KEY_PREFIX],
                index_type=IndexType.HASH,
            ),
        )

        print("[VECTOR] Redis vector index created.")

    except ResponseError as error:

        if "already exists" in str(error).lower():

            print("[VECTOR] Redis vector index already exists.")

        else:
            raise


# =========================================================
# LOAD CLEANED DOCUMENT
# =========================================================

def load_cleaned_document(json_path):

    json_path = Path(json_path)

    if not json_path.exists():

        raise FileNotFoundError(
            f"Cleaned JSON not found: {json_path}"
        )

    with open(
        json_path,
        "r",
        encoding="utf-8",
    ) as file:

        document = json.load(file)

    if not isinstance(document, dict):

        raise ValueError(
            "Invalid cleaned document format."
        )

    return document


# =========================================================
# PAGE VALUE HELPERS
# =========================================================

def normalize_page_number(value):

    if value is None:
        return None

    try:
        return int(value)

    except (TypeError, ValueError):

        value = str(value).strip()

        return value if value else None


def numeric_page_sort_key(value):

    try:
        return (0, int(value))

    except (TypeError, ValueError):

        return (1, str(value))


def unique_values(values):

    result = []
    seen = set()

    for value in values:

        if value is None:
            continue

        key = str(value).strip()

        if not key or key in seen:
            continue

        seen.add(key)
        result.append(value)

    return result


# =========================================================
# GET PAGE TEXT
# =========================================================

def get_page_text(page):

    if not isinstance(page, dict):
        return ""

    for key in (
        "cleaned_text",
        "text",
        "original_text",
        "full_text",
        "extracted_text",
        "plain_text",
    ):

        value = page.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


# =========================================================
# GET DOCUMENT PAGES
# =========================================================

def get_document_pages(document):
    """
    Prefer logical pages because physical pages may contain
    mixed two-column text.
    """

    logical_pages = document.get("logical_pages")

    if isinstance(logical_pages, list) and logical_pages:

        print(
            f"[VECTOR] Using {len(logical_pages)} logical pages."
        )

        return logical_pages

    physical_pages = document.get("pages")

    if isinstance(physical_pages, list) and physical_pages:

        print(
            "[VECTOR] WARNING: Logical pages unavailable. "
            f"Using {len(physical_pages)} physical pages."
        )

        return physical_pages

    print("[VECTOR] No usable document pages found.")

    return []


# =========================================================
# PREPARE DOCUMENT TEXT
# =========================================================

def prepare_document_text(document):

    pages = get_document_pages(document)

    combined_text = []
    page_references = []

    current_position = 0

    for page in pages:

        if not isinstance(page, dict):
            continue

        page_text = get_page_text(page)

        if not page_text:
            continue

        if combined_text:

            combined_text.append("\n\n")
            current_position += 2

        start = current_position

        combined_text.append(page_text)

        current_position += len(page_text)

        end = current_position

        physical_page = normalize_page_number(
            page.get(
                "physical_page_number",
                page.get("page_number"),
            )
        )

        logical_page = normalize_page_number(
            page.get(
                "logical_page_number",
                page.get("logical_page"),
            )
        )

        page_references.append({
            "start": start,
            "end": end,
            "physical_page_number": physical_page,
            "logical_page_number": logical_page,
            "side": page.get("side"),
        })

    text = "".join(combined_text)

    print(
        f"[VECTOR] Prepared {len(page_references)} page references."
    )

    print(
        f"[VECTOR] Combined document characters: {len(text)}"
    )

    return text, page_references


# =========================================================
# FAQ DETECTION
# =========================================================

def find_faq_units(text):

    question_matches = list(
        QUESTION_PATTERN.finditer(text)
    )

    if not question_matches:
        return []

    units = []

    for index, match in enumerate(question_matches):

        start = match.start()

        end = (
            question_matches[index + 1].start()
            if index + 1 < len(question_matches)
            else len(text)
        )

        unit_text = text[start:end].strip()

        if not unit_text:
            continue

        answer_match = ANSWER_PATTERN.search(unit_text)

        if not answer_match:
            continue

        leading_spaces = (
            len(text[start:end])
            - len(text[start:end].lstrip())
        )

        trailing_spaces = (
            len(text[start:end])
            - len(text[start:end].rstrip())
        )

        actual_start = start + leading_spaces
        actual_end = end - trailing_spaces

        units.append({
            "start": actual_start,
            "end": actual_end,
            "text": text[actual_start:actual_end],
            "type": "faq",
        })

    print(
        f"[VECTOR] Detected {len(units)} FAQ units."
    )

    return units


# =========================================================
# FIND SAFE CHUNK END
# =========================================================

def find_chunk_end(text, start, hard_end):

    minimum_boundary = (
        start
        + int(
            (hard_end - start) * MIN_BOUNDARY_RATIO
        )
    )

    newline_boundary = text.rfind(
        "\n",
        minimum_boundary,
        hard_end,
    )

    if newline_boundary >= minimum_boundary:
        return newline_boundary + 1

    space_boundary = text.rfind(
        " ",
        minimum_boundary,
        hard_end,
    )

    tab_boundary = text.rfind(
        "\t",
        minimum_boundary,
        hard_end,
    )

    boundary = max(
        space_boundary,
        tab_boundary,
    )

    if boundary >= minimum_boundary:
        return boundary + 1

    return hard_end


# =========================================================
# FIND NEXT CHUNK START
# =========================================================

def find_next_chunk_start(
    text,
    current_start,
    current_end,
    overlap,
):

    candidate_start = max(
        current_start + 1,
        current_end - overlap,
    )

    if candidate_start >= current_end:
        return current_end

    newline_position = text.find(
        "\n",
        candidate_start,
        current_end,
    )

    if newline_position != -1:

        next_start = newline_position + 1

    else:

        next_start = candidate_start

        while (
            next_start < current_end
            and next_start < len(text)
            and next_start > 0
            and not text[next_start - 1].isspace()
            and not text[next_start].isspace()
        ):
            next_start += 1

    if next_start <= current_start:
        return current_end

    if next_start >= current_end:
        return current_end

    return next_start


# =========================================================
# GENERIC TEXT CHUNKING
# =========================================================

def split_text_region(
    text,
    region_start,
    region_end,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):

    chunks = []

    start = region_start

    while start < region_end:

        hard_end = min(
            start + chunk_size,
            region_end,
        )

        if hard_end < region_end:

            end = find_chunk_end(
                text,
                start,
                hard_end,
            )

        else:

            end = hard_end

        raw_text = text[start:end]

        leading_spaces = (
            len(raw_text) - len(raw_text.lstrip())
        )

        trailing_spaces = (
            len(raw_text) - len(raw_text.rstrip())
        )

        actual_start = start + leading_spaces
        actual_end = end - trailing_spaces

        if actual_end > actual_start:

            chunks.append({
                "text": text[actual_start:actual_end],
                "start": actual_start,
                "end": actual_end,
                "type": "text",
            })

        if end >= region_end:
            break

        next_start = find_next_chunk_start(
            text=text,
            current_start=start,
            current_end=end,
            overlap=overlap,
        )

        if next_start <= start:
            next_start = end

        if next_start >= region_end:
            break

        start = next_start

    return chunks


# =========================================================
# SPLIT LARGE FAQ
# =========================================================

def split_large_faq_unit(
    text,
    start,
    end,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):

    segments = []

    current_start = start
    first_segment = True

    while current_start < end:

        hard_end = min(
            current_start + chunk_size,
            end,
        )

        if hard_end < end:

            current_end = find_chunk_end(
                text,
                current_start,
                hard_end,
            )

        else:

            current_end = hard_end

        if first_segment:

            answer_match = ANSWER_PATTERN.search(
                text[current_start:current_end]
            )

            if answer_match:

                answer_end = (
                    current_start + answer_match.end()
                )

                minimum_answer_end = min(
                    end,
                    answer_end + 250,
                )

                if current_end < minimum_answer_end:

                    current_end = minimum_answer_end

                    if current_end < end:

                        newline = text.rfind(
                            "\n",
                            max(current_start, current_end - 80),
                            current_end,
                        )

                        if newline != -1:
                            current_end = newline + 1

        raw_text = text[current_start:current_end]

        leading_spaces = (
            len(raw_text) - len(raw_text.lstrip())
        )

        trailing_spaces = (
            len(raw_text) - len(raw_text.rstrip())
        )

        actual_start = current_start + leading_spaces
        actual_end = current_end - trailing_spaces

        if actual_end > actual_start:

            segments.append({
                "text": text[actual_start:actual_end],
                "start": actual_start,
                "end": actual_end,
                "type": "faq",
            })

        if current_end >= end:
            break

        next_start = find_next_chunk_start(
            text,
            current_start,
            current_end,
            overlap,
        )

        if next_start <= current_start:
            next_start = current_end

        current_start = next_start
        first_segment = False

    return segments


# =========================================================
# SPLIT LARGE TABLE
# =========================================================

def split_large_table(
    text,
    start,
    end,
    chunk_size=CHUNK_SIZE,
):
    """
    Split large tables by complete lines, not arbitrary
    character positions.

    The heading is repeated in each table chunk so that
    a query containing only the heading can retrieve
    the corresponding table sections.

    A/B/C/D/E labels remain attached to their original rows.
    """

    table_text = text[start:end]

    lines = table_text.splitlines(keepends=True)

    if not lines:
        return []

    heading = extract_table_heading(table_text)

    chunks = []

    current_lines = []
    current_length = 0

    current_start = start
    position = start

    for line in lines:

        line_length = len(line)

        # Never split a row.
        if (
            current_lines
            and current_length + line_length > chunk_size
        ):

            body = "".join(current_lines).strip()

            output_text = body

            if heading and heading not in body:
                output_text = heading + "\n" + body

            chunks.append({
                "text": output_text,
                "start": current_start,
                "end": position,
                "type": "table",
                "table_heading": heading,
            })

            current_lines = []
            current_length = 0
            current_start = position

        current_lines.append(line)
        current_length += line_length

        position += line_length

    if current_lines:

        body = "".join(current_lines).strip()

        output_text = body

        if heading and heading not in body:
            output_text = heading + "\n" + body

        chunks.append({
            "text": output_text,
            "start": current_start,
            "end": end,
            "type": "table",
            "table_heading": heading,
        })

    print(
        f"[VECTOR] Split large table into {len(chunks)} chunks."
    )

    return chunks


# =========================================================
# BUILD PROTECTED REGIONS
# =========================================================

def get_protected_regions(text):
    """
    Combine FAQ and table regions.

    FAQ regions take priority when a table appears inside
    an FAQ answer, because the FAQ should remain together
    whenever possible.
    """

    faq_units = find_faq_units(text)
    table_units = find_table_units(text)

    regions = list(faq_units)

    for table in table_units:

        overlaps_faq = any(
            table["start"] < faq["end"]
            and table["end"] > faq["start"]
            for faq in faq_units
        )

        if not overlaps_faq:
            regions.append(table)

    regions.sort(
        key=lambda item: (
            item["start"],
            item["end"],
        )
    )

    # Remove overlapping regions.
    final_regions = []

    for region in regions:

        if not final_regions:

            final_regions.append(region)
            continue

        previous = final_regions[-1]

        if region["start"] < previous["end"]:

            # Prefer the FAQ region when overlap occurs.
            if region["type"] == "faq":
                final_regions[-1] = region

            continue

        final_regions.append(region)

    return final_regions


# =========================================================
# SPLIT DOCUMENT INTO CHUNKS
# =========================================================

def split_document_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """
    Table-aware and FAQ-aware chunking.

    1. FAQ entries stay together whenever possible.
    2. Tables stay together whenever possible.
    3. Large tables are split only between rows.
    4. Table headings are repeated in large-table chunks.
    5. A-E option labels remain attached to their rows.
    6. Normal text uses overlapping chunks.
    7. Original character offsets are preserved.
    """

    if not isinstance(text, str) or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size."
        )

    protected_regions = get_protected_regions(text)

    if not protected_regions:

        print(
            "[VECTOR] No FAQ or table regions detected. "
            "Using normal chunking."
        )

        return split_text_region(
            text,
            0,
            len(text),
            chunk_size,
            overlap,
        )

    chunks = []
    current_position = 0

    for region in protected_regions:

        region_start = region["start"]
        region_end = region["end"]

        # Normal text before protected region.
        if region_start > current_position:

            chunks.extend(
                split_text_region(
                    text=text,
                    region_start=current_position,
                    region_end=region_start,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            )

        region_length = region_end - region_start

        if region["type"] == "faq":

            if region_length <= MAX_FAQ_SIZE:

                chunks.append({
                    "text": text[
                        region_start:region_end
                    ].strip(),
                    "start": region_start,
                    "end": region_end,
                    "type": "faq",
                })

                print(
                    "[VECTOR] Kept FAQ together:",
                    region_length,
                    "characters.",
                )

            else:

                print(
                    "[VECTOR] Splitting oversized FAQ:",
                    region_length,
                    "characters.",
                )

                chunks.extend(
                    split_large_faq_unit(
                        text,
                        region_start,
                        region_end,
                        chunk_size,
                        overlap,
                    )
                )

        elif region["type"] == "table":

            if region_length <= MAX_TABLE_SIZE:

                chunks.append({
                    "text": text[
                        region_start:region_end
                    ].strip(),
                    "start": region_start,
                    "end": region_end,
                    "type": "table",
                    "table_heading": extract_table_heading(
                        text[region_start:region_end]
                    ),
                })

                print(
                    "[VECTOR] Kept table together:",
                    region_length,
                    "characters.",
                )

            else:

                print(
                    "[VECTOR] Splitting large table:",
                    region_length,
                    "characters.",
                )

                chunks.extend(
                    split_large_table(
                        text,
                        region_start,
                        region_end,
                        chunk_size,
                    )
                )

        current_position = region_end

    # Remaining text.
    if current_position < len(text):

        chunks.extend(
            split_text_region(
                text=text,
                region_start=current_position,
                region_end=len(text),
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    chunks.sort(
        key=lambda item: (
            item["start"],
            item["end"],
        )
    )

    # Remove exact duplicate chunks.
    unique_chunks = []
    seen = set()

    for chunk in chunks:

        key = (
            chunk["start"],
            chunk["end"],
            chunk["text"],
        )

        if key in seen:
            continue

        seen.add(key)
        unique_chunks.append(chunk)

    print(
        "[VECTOR] Final chunks:",
        len(unique_chunks),
    )

    print(
        "[VECTOR] Table chunks:",
        sum(
            1 for chunk in unique_chunks
            if chunk.get("type") == "table"
        ),
    )

    print(
        "[VECTOR] FAQ chunks:",
        sum(
            1 for chunk in unique_chunks
            if chunk.get("type") == "faq"
        ),
    )

    return unique_chunks


# =========================================================
# GET PAGE REFERENCES FOR A CHUNK
# =========================================================

def get_chunk_page_references(
    chunk_start,
    chunk_end,
    page_references,
):

    matched = []

    for page in page_references:

        overlaps = (
            chunk_start < page["end"]
            and chunk_end > page["start"]
        )

        if overlaps:
            matched.append(page.copy())

    return matched


# =========================================================
# CREATE DOCUMENT CHUNKS
# =========================================================

def create_document_chunks(
    document,
    source_file,
):

    text, page_references = prepare_document_text(
        document
    )

    if not text.strip():
        return []

    raw_chunks = split_document_text(
        text=text,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )

    document_id = hashlib.sha256(
        str(source_file).lower().encode("utf-8")
    ).hexdigest()[:20]

    chunks = []

    for index, raw_chunk in enumerate(raw_chunks):

        references = get_chunk_page_references(
            raw_chunk["start"],
            raw_chunk["end"],
            page_references,
        )

        physical_pages = unique_values(
            reference["physical_page_number"]
            for reference in references
        )

        logical_pages = unique_values(
            reference["logical_page_number"]
            for reference in references
        )

        sides = unique_values(
            reference["side"]
            for reference in references
        )

        physical_pages.sort(
            key=numeric_page_sort_key
        )

        logical_pages.sort(
            key=numeric_page_sort_key
        )

        numeric_physical_pages = [
            page
            for page in physical_pages
            if isinstance(page, int)
        ]

        chunk_id = f"{document_id}_{index}"

        chunk_text = raw_chunk["text"]

        chunks.append({

            "chunk_id": chunk_id,

            "document_id": document_id,

            "source_file": str(source_file),

            "physical_page_number": (
                numeric_physical_pages[0]
                if numeric_physical_pages
                else None
            ),

            "start_page": (
                min(numeric_physical_pages)
                if numeric_physical_pages
                else None
            ),

            "end_page": (
                max(numeric_physical_pages)
                if numeric_physical_pages
                else None
            ),

            "page_numbers": physical_pages,

            "logical_page_numbers": logical_pages,

            "sides": sides,

            "page_references": references,

            "chunk_index": index,

            "text": chunk_text,

            "character_count": len(chunk_text),

            "start_character": raw_chunk["start"],

            "end_character": raw_chunk["end"],

            "chunk_type": raw_chunk.get("type", "text"),

            "table_heading": raw_chunk.get(
                "table_heading",
                "",
            ),

        })

    print(
        f"[VECTOR] Created {len(chunks)} document chunks."
    )

    return chunks


# =========================================================
# SAVE CHUNKS AS JSON
# =========================================================

def save_chunks(chunks, source_file):

    CHUNK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_name = Path(source_file).stem

    output_path = (
        CHUNK_OUTPUT_DIR
        / f"{safe_name}_chunks.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"[VECTOR] Chunk JSON saved: {output_path}"
    )

    return output_path


# =========================================================
# REDIS KEY HELPERS
# =========================================================

def get_document_key_prefix(document_id):

    safe_document_id = hashlib.sha256(
        str(document_id).encode("utf-8")
    ).hexdigest()[:20]

    return f"{KEY_PREFIX}{safe_document_id}:"


# =========================================================
# DELETE PREVIOUS DOCUMENT VECTORS
# =========================================================

def delete_document_vectors(document_id):

    client = get_redis_client()

    prefix = get_document_key_prefix(
        document_id
    )

    deleted_count = 0
    batch = []

    for key in client.scan_iter(
        match=f"{prefix}*",
        count=500,
    ):

        batch.append(key)

        if len(batch) >= 500:

            deleted_count += client.delete(*batch)
            batch.clear()

    if batch:
        deleted_count += client.delete(*batch)

    return deleted_count


# =========================================================
# METADATA CONVERSION
# =========================================================

def metadata_to_redis(chunk):

    metadata = {

        "chunk_id": str(chunk["chunk_id"]),

        "document_id": str(chunk["document_id"]),

        "source_file": str(chunk["source_file"]),

        "text": str(chunk["text"]),

        "page_numbers": ",".join(
            str(value)
            for value in chunk.get("page_numbers", [])
            if value is not None
        ),

        "logical_page_numbers": ",".join(
            str(value)
            for value in chunk.get("logical_page_numbers", [])
            if value is not None
        ),

        "sides": ",".join(
            str(value)
            for value in chunk.get("sides", [])
            if value is not None
        ),

        "chunk_index": int(chunk["chunk_index"]),

        "character_count": int(
            chunk["character_count"]
        ),

    }

    for field in (
        "physical_page_number",
        "start_page",
        "end_page",
    ):

        value = chunk.get(field)

        if value is not None:
            metadata[field] = int(value)

    return metadata


# =========================================================
# VALIDATE EMBEDDINGS
# =========================================================

def validate_embedding(embedding):

    embedding_array = np.asarray(
        embedding,
        dtype=np.float32,
    )

    if embedding_array.ndim != 1:

        raise ValueError(
            "Embedding must be a one-dimensional vector."
        )

    if embedding_array.size != MODEL_DIMENSION:

        raise ValueError(
            f"Invalid embedding dimension: "
            f"{embedding_array.size}. "
            f"Expected {MODEL_DIMENSION}."
        )

    if not np.all(np.isfinite(embedding_array)):

        raise ValueError(
            "Embedding contains NaN or infinite values."
        )

    return embedding_array


# =========================================================
# STORE EMBEDDINGS IN REDIS
# =========================================================

def store_embeddings(
    chunks,
    batch_size=BATCH_SIZE,
):

    if not chunks:
        return 0

    if batch_size < 1:

        raise ValueError(
            "batch_size must be at least 1."
        )

    client = get_redis_client()

    ensure_vector_index()

    document_ids = {
        chunk["document_id"]
        for chunk in chunks
    }

    if len(document_ids) != 1:

        raise ValueError(
            "All chunks must belong to the same document."
        )

    document_id = chunks[0]["document_id"]

    # Generate and validate all embeddings before
    # deleting the existing document vectors.
    prepared_batches = []

    print(
        "[VECTOR] Preparing embeddings..."
    )

    for start in range(
        0,
        len(chunks),
        batch_size,
    ):

        batch = chunks[
            start:start + batch_size
        ]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        embeddings = encode_texts(texts)

        if len(embeddings) != len(batch):

            raise ValueError(
                "Embedding count does not match chunk count."
            )

        validated_embeddings = [
            validate_embedding(embedding)
            for embedding in embeddings
        ]

        prepared_batches.append(
            (batch, validated_embeddings)
        )

    # Delete old vectors only after successful embedding creation.
    deleted_count = delete_document_vectors(
        document_id
    )

    print(
        f"[VECTOR] Deleted {deleted_count} previous "
        f"vectors for document {document_id}."
    )

    stored_count = 0

    for batch, embeddings in prepared_batches:

        pipeline = client.pipeline(
            transaction=False
        )

        for chunk, embedding_array in zip(
            batch,
            embeddings,
        ):

            key_prefix = get_document_key_prefix(
                chunk["document_id"]
            )

            redis_key = (
                key_prefix + chunk["chunk_id"]
            )

            metadata = metadata_to_redis(
                chunk
            )

            metadata["embedding"] = (
                embedding_array.tobytes()
            )

            pipeline.hset(
                redis_key,
                mapping=metadata,
            )

        pipeline.execute()

        stored_count += len(batch)

        print(
            f"[VECTOR] Stored "
            f"{stored_count}/{len(chunks)} chunks."
        )

    return stored_count


# =========================================================
# COMPLETE VECTOR PIPELINE
# =========================================================

def run_vector_pipeline(json_path):

    start_time = time.perf_counter()

    json_path = Path(json_path)

    document = load_cleaned_document(
        json_path
    )

    source_file = document.get(
        "filename",
        json_path.stem,
    )

    chunks = create_document_chunks(
        document=document,
        source_file=source_file,
    )

    if not chunks:

        return {
            "status": "failed",
            "message": "No usable text chunks found.",
            "chunks_created": 0,
            "vectors_stored": 0,
        }

    chunk_file = save_chunks(
        chunks=chunks,
        source_file=source_file,
    )

    stored_count = store_embeddings(
        chunks=chunks,
        batch_size=BATCH_SIZE,
    )

    elapsed = time.perf_counter() - start_time

    result = {

        "status": "success",

        "source_file": str(source_file),

        "document_id": chunks[0]["document_id"],

        "chunks_created": len(chunks),

        "vectors_stored": stored_count,

        "table_chunks": sum(
            1 for chunk in chunks
            if chunk.get("chunk_type") == "table"
        ),

        "faq_chunks": sum(
            1 for chunk in chunks
            if chunk.get("chunk_type") == "faq"
        ),

        "chunk_output": str(chunk_file),

        "vector_database": "Redis Stack",

        "index_name": INDEX_NAME,

        "chunk_size": CHUNK_SIZE,

        "chunk_overlap": CHUNK_OVERLAP,

        "max_faq_size": MAX_FAQ_SIZE,

        "max_table_size": MAX_TABLE_SIZE,

        "elapsed_seconds": round(elapsed, 2),

    }

    print(
        "\n========== VECTOR PIPELINE SUMMARY =========="
    )

    for key, value in result.items():
        print(f"{key}: {value}")

    print(
        "==============================================\n"
    )

    return result


# =========================================================
# COMMAND LINE
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Create and store PDF document embeddings."
        )
    )

    parser.add_argument(
        "json_path",
        help="Path to cleaned document JSON.",
    )

    args = parser.parse_args()

    result = run_vector_pipeline(
        args.json_path
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )
