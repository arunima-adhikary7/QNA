
import json
from pathlib import Path
from datetime import datetime, timezone

import pymupdf


def extract_native_words(pdf_path):
    """
    Extract individual native PDF words with their
    physical page numbers and PDF-coordinate bounding boxes.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    document = pymupdf.open(str(pdf_path))

    pages = []

    try:
        for page_index, page in enumerate(document):

            extracted_words = page.get_text("words")

            words = []

            for word_index, item in enumerate(extracted_words):

                if len(item) < 5:
                    continue

                x0, y0, x1, y1, text = item[:5]

                if not str(text).strip():
                    continue

                block_number = item[5] if len(item) > 5 else None
                line_number = item[6] if len(item) > 6 else None
                word_number = item[7] if len(item) > 7 else None

                words.append({

                    "word_id": (
                        f"native_{page_index + 1}_{word_index}"
                    ),

                    "text": str(text),

                    "bbox": [
                        round(float(x0), 3),
                        round(float(y0), 3),
                        round(float(x1), 3),
                        round(float(y1), 3),
                    ],

                    "block_number": block_number,

                    "line_number": line_number,

                    "word_number": word_number,

                    "coordinate_system": "pdf_points",

                })

            pages.append({

                "physical_page_number": page_index + 1,

                "page_width": round(page.rect.width, 3),

                "page_height": round(page.rect.height, 3),

                "native_word_count": len(words),

                "words": words,

            })

    finally:
        document.close()

    return {

        "source_pdf": str(pdf_path),

        "processing_stage": "native_word_extraction",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_physical_pages": len(pages),

        "total_native_words": sum(
            page["native_word_count"]
            for page in pages
        ),

        "pages": pages,

    }


def enrich_raw_extraction(
    raw_json_path,
    pdf_path,
    output_path=None,
):
    """
    Add native word coordinates to the existing raw extraction.

    Existing page text and metadata are preserved.
    The original JSON is never overwritten.
    """

    raw_json_path = Path(raw_json_path)
    pdf_path = Path(pdf_path)

    if not raw_json_path.is_file():
        raise FileNotFoundError(
            f"Raw extraction JSON not found: {raw_json_path}"
        )

    with raw_json_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        raw_data = json.load(file)

    if not isinstance(raw_data.get("pages"), list):
        raise ValueError(
            "Raw extraction JSON must contain a pages list."
        )

    native_data = extract_native_words(pdf_path)

    native_pages = {
        page["physical_page_number"]: page
        for page in native_data["pages"]
    }

    enriched_pages = []

    for page_index, raw_page in enumerate(raw_data["pages"]):

        if not isinstance(raw_page, dict):
            enriched_pages.append(raw_page)
            continue

        page_number = raw_page.get(
            "physical_page_number",
            raw_page.get("page_number", page_index + 1),
        )

        native_page = native_pages.get(page_number)

        enriched_page = dict(raw_page)

        if native_page:

            enriched_page["words"] = native_page["words"]

            enriched_page["native_word_count"] = (
                native_page["native_word_count"]
            )

            enriched_page["native_word_coordinates_available"] = True

            enriched_page["coordinate_system"] = "pdf_points"

            enriched_page["page_width"] = native_page["page_width"]

            enriched_page["page_height"] = native_page["page_height"]

        else:

            enriched_page["words"] = []

            enriched_page["native_word_count"] = 0

            enriched_page["native_word_coordinates_available"] = False

        enriched_pages.append(enriched_page)

    enriched_data = dict(raw_data)

    enriched_data["pages"] = enriched_pages

    enriched_data["native_word_extraction"] = {

        "processing_stage": "native_word_extraction",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "source_pdf": str(pdf_path),

        "total_native_words": native_data["total_native_words"],

        "coordinate_system": "pdf_points",

    }

    if output_path is None:

        output_path = (
            Path("parsed_output/native_words")
            / f"{raw_json_path.stem}_with_native_words.json"
        )

    output_path = Path(output_path)

    if output_path.resolve() in {
        raw_json_path.resolve(),
        pdf_path.resolve(),
    }:
        raise ValueError(
            "Output must not overwrite an input file."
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
            enriched_data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return {

        "raw_file": str(raw_json_path),

        "source_pdf": str(pdf_path),

        "output_file": str(output_path),

        "total_pages": len(enriched_pages),

        "total_native_words": native_data["total_native_words"],

        "status": "completed",

    }
