
import json
import shutil

from pathlib import Path
from datetime import datetime, timezone

import pytesseract

from PIL import Image
from pytesseract import Output


# =========================================================
# CONFIGURATION
# =========================================================

TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

DEFAULT_LANGUAGE = "eng"

DEFAULT_OCR_CONFIG = "--oem 3 --psm 6"


# =========================================================
# INITIALIZE TESSERACT
# =========================================================

def configure_tesseract():

    if Path(TESSERACT_PATH).is_file():

        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

    else:

        installed_path = shutil.which("tesseract")

        if installed_path is None:

            raise FileNotFoundError(
                "Tesseract executable was not found. "
                "Check your Tesseract installation."
            )

        pytesseract.pytesseract.tesseract_cmd = installed_path


# =========================================================
# VALIDATION HELPERS
# =========================================================

def safe_float(value, default=0.0):

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def validate_bbox(bbox):

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    try:
        x0, y0, x1, y1 = map(float, bbox)
    except (TypeError, ValueError):
        return False

    return x1 > x0 and y1 > y0


# =========================================================
# IMAGE PATH RESOLUTION
# =========================================================

def resolve_region_image_path(image_file, metadata_path):
    """
    Resolve an image crop path without joining the metadata
    directory to an already project-relative path.

    Supports:
        1. Absolute paths.
        2. Paths relative to the current project directory.
        3. Paths relative to the metadata directory.
        4. Filenames located directly in the metadata directory.

    Returns an absolute path if the image exists.
    """

    if not image_file:

        raise ValueError(
            "Region metadata does not contain an image_file path."
        )

    image_path = Path(image_file)

    if image_path.is_absolute():

        if image_path.is_file():
            return image_path.resolve()

        raise FileNotFoundError(
            f"Image crop not found: {image_path}"
        )

    metadata_path = Path(metadata_path).resolve()

    candidates = [

        # Project-relative path.
        Path.cwd() / image_path,

        # Relative to metadata directory.
        metadata_path.parent / image_path,

        # Filename directly inside metadata directory.
        metadata_path.parent / image_path.name,

    ]

    checked_paths = []

    for candidate in candidates:

        candidate = candidate.resolve()

        if candidate not in checked_paths:
            checked_paths.append(candidate)

        if candidate.is_file():
            return candidate

    searched_locations = "\n".join(
        str(path) for path in checked_paths
    )

    raise FileNotFoundError(
        f"Image crop not found: {image_file}\n"
        f"Locations checked:\n{searched_locations}"
    )


# =========================================================
# OCR WORD EXTRACTION
# =========================================================

def extract_words_with_ocr(
    image_path,
    language=DEFAULT_LANGUAGE,
    config=DEFAULT_OCR_CONFIG,
):
    """
    Run Tesseract OCR on one image crop.

    Keeps word-level confidence and pixel coordinates.
    """

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"OCR image not found: {image_path}"
        )

    with Image.open(image_path) as source_image:

        image = source_image.convert("RGB")

        image_width, image_height = image.size

        data = pytesseract.image_to_data(
            image,
            lang=language,
            config=config,
            output_type=Output.DICT,
        )

    words = []

    text_parts = []

    for index, raw_text in enumerate(data["text"]):

        word = str(raw_text).strip()

        if not word:
            continue

        confidence = safe_float(
            data["conf"][index],
            -1,
        )

        left = int(data["left"][index])
        top = int(data["top"][index])

        width = int(data["width"][index])
        height = int(data["height"][index])

        word_record = {

            "text": word,

            "confidence": round(confidence, 2),

            "pixel_bbox": [
                left,
                top,
                left + width,
                top + height,
            ],

            "block_number": int(
                data["block_num"][index]
            ),

            "paragraph_number": int(
                data["par_num"][index]
            ),

            "line_number": int(
                data["line_num"][index]
            ),

        }

        words.append(word_record)

        text_parts.append(word)

    return {

        "text": " ".join(text_parts),

        "words": words,

        "word_count": len(words),

        "image_dimensions": {
            "width": image_width,
            "height": image_height,
        },

        "ocr_engine": "Tesseract",

        "language": language,

        "configuration": config,

    }


# =========================================================
# RESTORE OCR COORDINATES TO PDF PAGE
# =========================================================

def restore_page_coordinates(
    words,
    crop_bbox,
    image_dimensions,
):
    """
    Convert OCR pixel coordinates into original PDF points.

    Uses the crop bounding box and actual rendered image
    dimensions instead of assuming a fixed rendering scale.
    """

    if not validate_bbox(crop_bbox):

        raise ValueError(
            "Invalid crop bounding box."
        )

    x0, y0, x1, y1 = map(
        float,
        crop_bbox,
    )

    image_width = image_dimensions["width"]
    image_height = image_dimensions["height"]

    if image_width <= 0 or image_height <= 0:

        raise ValueError(
            "Invalid OCR image dimensions."
        )

    scale_x = (x1 - x0) / image_width
    scale_y = (y1 - y0) / image_height

    restored_words = []

    for word in words:

        px0, py0, px1, py1 = word["pixel_bbox"]

        page_bbox = [

            round(x0 + px0 * scale_x, 3),

            round(y0 + py0 * scale_y, 3),

            round(x0 + px1 * scale_x, 3),

            round(y0 + py1 * scale_y, 3),

        ]

        restored_words.append({

            **word,

            "page_bbox": page_bbox,

        })

    return restored_words


# =========================================================
# PROCESS ONE IMAGE REGION
# =========================================================

def process_one_region(
    region,
    language=DEFAULT_LANGUAGE,
    config=DEFAULT_OCR_CONFIG,
):
    """
    Process one previously extracted image region.

    OCR output is stored separately from native PDF text.
    """

    image_path = Path(region["image_file"])

    result = {

        "region_id": region.get("region_id"),

        "physical_page_number": region.get(
            "physical_page_number"
        ),

        "placement_index": region.get(
            "placement_index"
        ),

        "source_bbox": region.get(
            "source_bbox"
        ),

        "crop_bbox": region.get(
            "crop_bbox"
        ),

        "image_file": str(image_path),

        "ocr_status": "pending",

        "ocr_text": "",

        "word_count": 0,

        "words": [],

        "error": None,

    }

    try:

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image crop not found: {image_path}"
            )

        if not validate_bbox(region.get("crop_bbox")):

            raise ValueError(
                "Invalid crop_bbox in region metadata."
            )

        ocr_result = extract_words_with_ocr(
            image_path,
            language=language,
            config=config,
        )

        restored_words = restore_page_coordinates(
            ocr_result["words"],
            region["crop_bbox"],
            ocr_result["image_dimensions"],
        )

        result.update({

            "ocr_status": (
                "completed"
                if ocr_result["word_count"] > 0
                else "completed_no_text"
            ),

            "ocr_text": ocr_result["text"],

            "word_count": ocr_result["word_count"],

            "words": restored_words,

            "image_dimensions": (
                ocr_result["image_dimensions"]
            ),

            "ocr_engine": ocr_result["ocr_engine"],

            "language": ocr_result["language"],

            "configuration": ocr_result["configuration"],

        })

    except Exception as exc:

        result["ocr_status"] = "failed"

        result["error"] = str(exc)

    return result


# =========================================================
# LOAD REGION METADATA
# =========================================================

def load_region_metadata(metadata_path):

    metadata_path = Path(metadata_path)

    if not metadata_path.is_file():

        raise FileNotFoundError(
            f"Region metadata not found: {metadata_path}"
        )

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):

        raise ValueError(
            "Region metadata must contain a JSON object."
        )

    pages = data.get("pages")

    if not isinstance(pages, list):

        raise ValueError(
            "Region metadata must contain a pages list."
        )

    return data


# =========================================================
# SELECTIVE OCR PIPELINE
# =========================================================

def run_selective_ocr(
    metadata_path,
    page_numbers=None,
    region_ids=None,
    output_path=None,
    language=DEFAULT_LANGUAGE,
    config=DEFAULT_OCR_CONFIG,
):
    """
    Run OCR only on selected image regions.

    page_numbers:
        Physical PDF page numbers to process.

    region_ids:
        Specific image region IDs to process.

    If both are omitted, all regions are processed.
    """

    metadata_path = Path(metadata_path).resolve()

    metadata = load_region_metadata(metadata_path)

    configure_tesseract()

    selected_pages = (
        set(page_numbers)
        if page_numbers is not None
        else None
    )

    selected_region_ids = (
        set(region_ids)
        if region_ids is not None
        else None
    )

    results = []

    for page in metadata["pages"]:

        page_number = page.get(
            "physical_page_number"
        )

        if (
            selected_pages is not None
            and page_number not in selected_pages
        ):
            continue

        regions = page.get("regions", [])

        for original_region in regions:

            region = dict(original_region)

            region_id = region.get("region_id")

            if (
                selected_region_ids is not None
                and region_id not in selected_region_ids
            ):
                continue

            # Resolve the image path safely.
            try:

                resolved_image_path = resolve_region_image_path(
                    region.get("image_file"),
                    metadata_path,
                )

                region["image_file"] = str(
                    resolved_image_path
                )

            except Exception as exc:

                results.append({

                    "region_id": region_id,

                    "physical_page_number": page_number,

                    "image_file": region.get("image_file"),

                    "ocr_status": "failed",

                    "ocr_text": "",

                    "word_count": 0,

                    "words": [],

                    "error": str(exc),

                })

                continue

            result = process_one_region(
                region,
                language=language,
                config=config,
            )

            results.append(result)

    if selected_region_ids is not None:

        processed_ids = {
            result["region_id"]
            for result in results
        }

        missing_ids = (
            selected_region_ids - processed_ids
        )

        if missing_ids:

            raise ValueError(
                "Some requested region IDs were not found: "
                + ", ".join(sorted(missing_ids))
            )

    completed = sum(
        item["ocr_status"] == "completed"
        for item in results
    )

    completed_no_text = sum(
        item["ocr_status"] == "completed_no_text"
        for item in results
    )

    failed = sum(
        item["ocr_status"] == "failed"
        for item in results
    )

    output = {

        "source_metadata": str(metadata_path),

        "processing_stage": "selective_region_ocr",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "ocr_engine": "Tesseract",

        "language": language,

        "total_regions_processed": len(results),

        "completed_regions": completed,

        "completed_without_text": completed_no_text,

        "failed_regions": failed,

        "regions": results,

    }

    if output_path is None:

        output_path = (
            Path("parsed_output")
            / "ocr"
            / f"{metadata_path.stem}_ocr.json"
        )

    output_path = Path(output_path)

    if output_path.resolve() == metadata_path.resolve():

        raise ValueError(
            "OCR output must not overwrite region metadata."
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
            output,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return {

        "metadata_file": str(metadata_path),

        "output_file": str(output_path),

        "total_regions_processed": len(results),

        "completed_regions": completed,

        "completed_without_text": completed_no_text,

        "failed_regions": failed,

        "status": "completed",

    }
