
import json
import re
import string

from pathlib import Path
from datetime import datetime, timezone
from difflib import SequenceMatcher
from collections import defaultdict


# =========================================================
# CONFIGURATION
# =========================================================

DEFAULT_OUTPUT_DIR = Path("parsed_output/ocr_validation")

MIN_WORD_LENGTH = 3

FUZZY_SIMILARITY_THRESHOLD = 0.88

# Fuzzy matches are suggestions, never confirmed duplicates.
# No source text is automatically deleted.


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_word(text):
    """
    Normalize one word for comparison.

    Removes punctuation and converts to lowercase.
    Original text remains unchanged.
    """

    if not isinstance(text, str):
        return ""

    text = text.casefold()

    text = re.sub(
        r"[\W_]+",
        "",
        text,
    )

    return text.strip()


def calculate_similarity(text_a, text_b):

    a = normalize_word(text_a)
    b = normalize_word(text_b)

    if not a or not b:
        return 0.0

    return round(
        SequenceMatcher(
            None,
            a,
            b,
        ).ratio(),
        4,
    )


# =========================================================
# JSON LOADING
# =========================================================

def load_json_file(path):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# =========================================================
# BOUNDING BOX VALIDATION
# =========================================================

def validate_bbox(bbox):

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    try:

        x0, y0, x1, y1 = map(float, bbox)

    except (TypeError, ValueError):

        return False

    return (
        x1 > x0
        and y1 > y0
    )


# =========================================================
# NATIVE TEXT EXTRACTION
# =========================================================

def extract_native_words(raw_data):

    pages = raw_data.get("pages", [])

    if not isinstance(pages, list):

        raise ValueError(
            "Raw PDF JSON must contain a pages list."
        )

    native_words = []

    for page_index, page in enumerate(pages):

        if not isinstance(page, dict):
            continue

        page_number = page.get(
            "physical_page_number",
            page.get(
                "page_number",
                page_index + 1,
            ),
        )

        # -------------------------------------------------
        # Case 1: Structured word records
        # -------------------------------------------------

        structured_words = page.get("words", [])

        if isinstance(structured_words, list) and structured_words:

            for word_index, word in enumerate(structured_words):

                if not isinstance(word, dict):
                    continue

                text = word.get(
                    "text",
                    word.get("word", ""),
                )

                if not isinstance(text, str) or not text.strip():
                    continue

                bbox = word.get(
                    "bbox",
                    word.get("page_bbox"),
                )

                native_words.append({

                    "native_word_id": (
                        f"native_{page_number}_{word_index}"
                    ),

                    "physical_page_number": page_number,

                    "text": text,

                    "normalized_text": normalize_word(text),

                    "bbox": (
                        list(bbox)
                        if validate_bbox(bbox)
                        else None
                    ),

                })

            continue

        # -------------------------------------------------
        # Case 2: Text blocks
        # -------------------------------------------------

        blocks = page.get("blocks", [])

        if isinstance(blocks, list) and blocks:

            for block_index, block in enumerate(blocks):

                if not isinstance(block, dict):
                    continue

                block_text = block.get(
                    "text",
                    block.get("content", ""),
                )

                if not isinstance(block_text, str):
                    continue

                block_bbox = block.get("bbox")

                for word_index, word in enumerate(
                    block_text.split()
                ):

                    native_words.append({

                        "native_word_id": (
                            f"native_{page_number}_"
                            f"{block_index}_{word_index}"
                        ),

                        "physical_page_number": page_number,

                        "text": word,

                        "normalized_text": normalize_word(word),

                        "bbox": (
                            list(block_bbox)
                            if validate_bbox(block_bbox)
                            else None
                        ),

                    })

            continue

        # -------------------------------------------------
        # Case 3: Plain page text
        # -------------------------------------------------

        page_text = (
            page.get("text")
            or page.get("full_text")
            or page.get("extracted_text")
            or page.get("plain_text")
            or ""
        )

        if not isinstance(page_text, str):
            continue

        for word_index, word in enumerate(page_text.split()):

            native_words.append({

                "native_word_id": (
                    f"native_{page_number}_{word_index}"
                ),

                "physical_page_number": page_number,

                "text": word,

                "normalized_text": normalize_word(word),

                "bbox": None,

            })

    return native_words


# =========================================================
# OCR TEXT EXTRACTION
# =========================================================

def extract_ocr_words(ocr_data):

    regions = ocr_data.get("regions", [])

    if not isinstance(regions, list):

        raise ValueError(
            "OCR JSON must contain a regions list."
        )

    ocr_words = []

    for region in regions:

        if not isinstance(region, dict):
            continue

        if region.get("ocr_status") not in (
            "completed",
            "completed_no_text",
        ):
            continue

        page_number = region.get(
            "physical_page_number"
        )

        words = region.get("words", [])

        if not isinstance(words, list):
            continue

        for word_index, word in enumerate(words):

            if not isinstance(word, dict):
                continue

            text = word.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            bbox = word.get("page_bbox")

            ocr_words.append({

                "ocr_word_id": (
                    f"{region.get('region_id')}_{word_index}"
                ),

                "region_id": region.get("region_id"),

                "physical_page_number": page_number,

                "text": text,

                "normalized_text": normalize_word(text),

                "confidence": word.get("confidence"),

                "bbox": (
                    list(bbox)
                    if validate_bbox(bbox)
                    else None
                ),

            })

    return ocr_words


# =========================================================
# GROUP WORDS BY PHYSICAL PAGE
# =========================================================

def group_words_by_page(words):

    grouped = defaultdict(list)

    for word in words:

        grouped[word["physical_page_number"]].append(word)

    return grouped


# =========================================================
# BUILD MATCH CANDIDATES
# =========================================================

def build_match_candidates(
    native_words,
    ocr_words,
):
    """
    Find possible matches on the same physical page.

    Short tokens are excluded because words such as
    'i', 'a', and 'at' are weak matching evidence.
    """

    native_by_page = group_words_by_page(
        native_words
    )

    ocr_by_page = group_words_by_page(
        ocr_words
    )

    candidates = []

    for page_number, page_ocr_words in ocr_by_page.items():

        page_native_words = native_by_page.get(
            page_number,
            [],
        )

        # Index native words by normalized text.
        native_index = defaultdict(list)

        for native_word in page_native_words:

            normalized = native_word["normalized_text"]

            if len(normalized) < MIN_WORD_LENGTH:
                continue

            native_index[normalized].append(
                native_word
            )

        for ocr_word in page_ocr_words:

            normalized_ocr = ocr_word["normalized_text"]

            if len(normalized_ocr) < MIN_WORD_LENGTH:
                continue

            # First look for exact normalized matches.
            exact_matches = native_index.get(
                normalized_ocr,
                [],
            )

            if exact_matches:

                for native_word in exact_matches:

                    candidates.append({

                        "native_word": native_word,

                        "ocr_word": ocr_word,

                        "similarity": 1.0,

                        "match_type": "exact",

                        "candidate_count": len(exact_matches),

                    })

                continue

            # If no exact match exists, consider fuzzy matches.
            for native_word in page_native_words:

                normalized_native = (
                    native_word["normalized_text"]
                )

                if len(normalized_native) < MIN_WORD_LENGTH:
                    continue

                similarity = calculate_similarity(
                    native_word["text"],
                    ocr_word["text"],
                )

                if similarity >= FUZZY_SIMILARITY_THRESHOLD:

                    candidates.append({

                        "native_word": native_word,

                        "ocr_word": ocr_word,

                        "similarity": similarity,

                        "match_type": "fuzzy",

                        "candidate_count": 1,

                    })

    return candidates


# =========================================================
# ONE-TO-ONE MATCHING
# =========================================================

def match_words_one_to_one(
    native_words,
    ocr_words,
):
    """
    Ensure that:

    - One OCR word matches at most one native word.
    - One native word matches at most one OCR word.
    - Ambiguous repeated words remain flagged.
    - No original text is changed.
    """

    candidates = build_match_candidates(
        native_words,
        ocr_words,
    )

    # Prefer exact matches and then higher similarity.
    # Resolve candidates with fewer alternatives first.
    candidates.sort(
        key=lambda item: (
            item["match_type"] != "exact",
            item["candidate_count"],
            -item["similarity"],
        )
    )

    used_native_ids = set()
    used_ocr_ids = set()

    comparisons = []

    for candidate in candidates:

        native_word = candidate["native_word"]

        ocr_word = candidate["ocr_word"]

        native_id = native_word["native_word_id"]

        ocr_id = ocr_word["ocr_word_id"]

        # Prevent multiple matches.
        if native_id in used_native_ids:
            continue

        if ocr_id in used_ocr_ids:
            continue

        used_native_ids.add(native_id)

        used_ocr_ids.add(ocr_id)

        if candidate["match_type"] == "exact":

            if candidate["candidate_count"] > 1:

                status = "ambiguous_text_match"

            else:

                status = "text_match_unverified"

        else:

            status = "possible_ocr_error"

        comparisons.append({

            "native_word_id": native_id,

            "ocr_word_id": ocr_id,

            "physical_page_number": (
                native_word["physical_page_number"]
            ),

            "native_text": native_word["text"],

            "ocr_text": ocr_word["text"],

            "text_similarity": candidate["similarity"],

            "match_type": candidate["match_type"],

            "native_candidate_count": (
                candidate["candidate_count"]
            ),

            "status": status,

        })

    # -----------------------------------------------------
    # Collect unmatched words
    # -----------------------------------------------------

    native_unmatched = [

        word

        for word in native_words

        if word["native_word_id"] not in used_native_ids

    ]

    ocr_unmatched = []

    insufficient_text = []

    for word in ocr_words:

        if word["ocr_word_id"] in used_ocr_ids:
            continue

        if len(word["normalized_text"]) < MIN_WORD_LENGTH:

            insufficient_text.append({

                **word,

                "reason": "token_too_short_for_reliable_matching",

            })

        else:

            ocr_unmatched.append(word)

    return {

        "comparisons": comparisons,

        "native_unmatched": native_unmatched,

        "ocr_unmatched": ocr_unmatched,

        "insufficient_text": insufficient_text,

        "used_native_ids": used_native_ids,

        "used_ocr_ids": used_ocr_ids,

    }


# =========================================================
# BUILD VALIDATION REPORT
# =========================================================

def build_validation_report(
    raw_data,
    ocr_data,
    native_words,
    ocr_words,
    matching_result,
):

    comparisons = matching_result["comparisons"]

    status_counts = {}

    for comparison in comparisons:

        status = comparison["status"]

        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

    return {

        "processing_stage": "native_ocr_validation",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "source_files": {

            "native_extraction": raw_data.get(
                "filename",
                raw_data.get("source_pdf"),
            ),

            "ocr_extraction": ocr_data.get(
                "source_metadata"
            ),

        },

        "matching_configuration": {

            "minimum_word_length": MIN_WORD_LENGTH,

            "fuzzy_similarity_threshold": (
                FUZZY_SIMILARITY_THRESHOLD
            ),

            "matching_method": "one_to_one_greedy_matching",

            "page_constraint": (
                "same physical page only"
            ),

            "coordinate_verification": False,

        },

        "statistics": {

            "native_word_count": len(native_words),

            "ocr_word_count": len(ocr_words),

            "comparison_count": len(comparisons),

            "status_counts": status_counts,

            "native_unmatched_count": len(
                matching_result["native_unmatched"]
            ),

            "ocr_unmatched_count": len(
                matching_result["ocr_unmatched"]
            ),

            "insufficient_text_count": len(
                matching_result["insufficient_text"]
            ),

            "multiply_matched_native_count": 0,

            "multiply_matched_ocr_count": 0,

        },

        "comparisons": comparisons,

        "native_unmatched_words": (
            matching_result["native_unmatched"]
        ),

        "ocr_unmatched_words": (
            matching_result["ocr_unmatched"]
        ),

        "insufficient_text_words": (
            matching_result["insufficient_text"]
        ),

        "source_preservation": {

            "native_text_modified": False,

            "ocr_text_modified": False,

            "words_deleted": False,

            "automatic_merging_performed": False,

        },

    }


# =========================================================
# MAIN FUNCTION
# =========================================================

def validate_ocr_against_native(
    raw_path,
    ocr_path,
    output_path=None,
):
    """
    Compare native PDF extraction against selective OCR.

    Inputs:
        raw_path:
            Native PDF extraction JSON.

        ocr_path:
            Selective OCR JSON.

        output_path:
            Optional custom validation output path.
    """

    raw_path = Path(raw_path)

    ocr_path = Path(ocr_path)

    raw_data = load_json_file(
        raw_path
    )

    ocr_data = load_json_file(
        ocr_path
    )

    native_words = extract_native_words(
        raw_data
    )

    ocr_words = extract_ocr_words(
        ocr_data
    )

    matching_result = match_words_one_to_one(
        native_words,
        ocr_words,
    )

    report = build_validation_report(
        raw_data,
        ocr_data,
        native_words,
        ocr_words,
        matching_result,
    )

    if output_path is None:

        output_path = (
            DEFAULT_OUTPUT_DIR
            / f"{raw_path.stem}_ocr_validation.json"
        )

    output_path = Path(output_path)

    # Prevent overwriting either input.
    if output_path.resolve() in {
        raw_path.resolve(),
        ocr_path.resolve(),
    }:

        raise ValueError(
            "Output path cannot overwrite an input file."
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
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return {

        "raw_file": str(raw_path),

        "ocr_file": str(ocr_path),

        "output_file": str(output_path),

        "native_word_count": len(native_words),

        "ocr_word_count": len(ocr_words),

        "comparison_count": len(
            matching_result["comparisons"]
        ),

        "status_counts": (
            report["statistics"]["status_counts"]
        ),

        "native_unmatched_count": len(
            matching_result["native_unmatched"]
        ),

        "ocr_unmatched_count": len(
            matching_result["ocr_unmatched"]
        ),

        "insufficient_text_count": len(
            matching_result["insufficient_text"]
        ),

        "status": "completed",

    }
