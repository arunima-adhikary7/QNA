
from pathlib import Path
import traceback

from extraction.document_parser import parse_pdf
from extraction.page_renderer import render_page

from layout.region_detector import (
    detect_content_regions,
    classify_regions,
    detect_region_relationships,
)

from layout.spread_detector import detect_gutter_candidates

from extraction.region_ocr import extract_all_regions_with_ocr


def _get_rendered_image_path(render_result):
    """
    Normalize the page-renderer result to a Path.

    Supports a Path, string, or a dictionary containing
    a rendered image path.
    """

    if isinstance(render_result, (str, Path)):
        return Path(render_result)

    if isinstance(render_result, dict):
        for key in ("image_path", "rendered_path", "path"):
            value = render_result.get(key)

            if value:
                return Path(value)

    raise TypeError(
        "render_page() must return a path or a dictionary "
        "containing image_path, rendered_path, or path."
    )


def _get_bbox(region):
    """
    Return a normalized dictionary bounding box.

    OCR output may store the original region bbox as
    original_bbox, while detected regions use bbox.
    """

    bbox = region.get("bbox")

    if not isinstance(bbox, dict):
        bbox = region.get("original_bbox")

    if not isinstance(bbox, dict):
        return None

    try:
        x0 = float(bbox["x0"])
        y0 = float(bbox["y0"])
        x1 = float(bbox["x1"])
        y1 = float(bbox["y1"])
    except (KeyError, TypeError, ValueError):
        return None

    if x1 <= x0 or y1 <= y0:
        return None

    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
    }


def _get_region_id(region, fallback):
    """
    Use one consistent region ID precedence.
    """

    for key in (
        "relationship_id",
        "region_id",
        "component_id",
    ):
        value = region.get(key)

        if value is not None:
            return value

    return fallback


def _build_reading_order(ocr_regions):
    """
    Build a provisional geometric reading order.

    This is not a final multi-column or spread-aware
    reading order. It preserves all OCR region records
    and places invalid-geometry records at the end.
    """

    valid = []
    invalid = []

    for index, region in enumerate(ocr_regions, start=1):
        bbox = _get_bbox(region)

        item = dict(region)
        item["region_id"] = _get_region_id(region, index)

        if bbox is None:
            item["reading_order_status"] = (
                "geometry_unavailable"
            )
            invalid.append(item)
            continue

        item["bbox"] = bbox
        valid.append(item)

    valid.sort(
        key=lambda item: (
            item["bbox"]["y0"],
            item["bbox"]["x0"],
        )
    )

    ordered = valid + invalid

    for position, region in enumerate(ordered, start=1):
        region["reading_order"] = position

    return {
        "regions": ordered,
        "total_regions": len(ordered),
        "valid_geometry_regions": len(valid),
        "invalid_geometry_regions": len(invalid),
        "ordering_method": "provisional_top_to_bottom_left_to_right",
        "is_final_layout_aware_order": False,
    }


def process_one_page(
    image_path,
    physical_page_number,
    language="eng",
    crop_padding=3,
):
    """
    Process one rendered physical PDF page.

    This stage performs visual region detection, heuristic
    classification, region OCR, geometric relationships,
    gutter candidate detection and provisional reading order.

    It does not claim to have confirmed columns or page spreads.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Rendered page image not found: {image_path}"
        )

    # -----------------------------------------------------
    # 1. Detect visual regions
    # -----------------------------------------------------

    detection_result = detect_content_regions(
        str(image_path)
    )

    detected_regions = detection_result["regions"]

    # -----------------------------------------------------
    # 2. Classify candidate regions
    # -----------------------------------------------------

    classification_result = classify_regions(
        detected_regions,
        detection_result["image_width"],
        detection_result["image_height"],
    )

    classified_regions = classification_result["all_regions"]

    if len(classified_regions) != len(detected_regions):
        raise RuntimeError(
            "Region classification did not preserve all "
            "detected regions."
        )

    # -----------------------------------------------------
    # 3. OCR detected regions
    # -----------------------------------------------------

    ocr_result = extract_all_regions_with_ocr(
        image_path=str(image_path),
        regions=classified_regions,
        language=language,
        padding=crop_padding,
    )

    ocr_regions = ocr_result["regions"]

    if len(ocr_regions) != len(classified_regions):
        raise RuntimeError(
            "OCR processing did not preserve all supplied regions."
        )

    # -----------------------------------------------------
    # 4. Normalize OCR region identifiers and geometry
    # -----------------------------------------------------

    normalized_ocr_regions = []

    for index, original in enumerate(ocr_regions, start=1):
        region = dict(original)

        region_id = _get_region_id(region, index)
        bbox = _get_bbox(region)

        region["region_id"] = region_id
        region["relationship_id"] = region_id

        if bbox is not None:
            region["bbox"] = bbox

        normalized_ocr_regions.append(region)

    # -----------------------------------------------------
    # 5. Detect geometric relationships
    # -----------------------------------------------------

    relationship_result = detect_region_relationships(
        normalized_ocr_regions
    )

    relationship_regions = relationship_result["regions"]

    # -----------------------------------------------------
    # 6. Detect possible vertical gutter candidates
    # -----------------------------------------------------

    try:
        gutter_result = detect_gutter_candidates(
            str(image_path)
        )

        gutter_status = "completed"

    except Exception as error:
        gutter_result = {
            "candidate_count": 0,
            "candidates": [],
            "error": str(error),
        }

        gutter_status = "failed"

    # -----------------------------------------------------
    # 7. Provisional reading order
    # -----------------------------------------------------

    reading_order_result = _build_reading_order(
        relationship_regions
    )

    # -----------------------------------------------------
    # 8. Preservation checks
    # -----------------------------------------------------

    input_count = len(detected_regions)
    classified_count = len(classified_regions)
    ocr_count = len(ocr_regions)
    relationship_count = len(relationship_regions)
    ordered_count = reading_order_result["total_regions"]

    preservation = {
        "detected_to_classified": (
            input_count == classified_count
        ),
        "classified_to_ocr": (
            classified_count == ocr_count
        ),
        "ocr_to_relationships": (
            ocr_count == relationship_count
        ),
        "relationships_to_reading_order": (
            relationship_count == ordered_count
        ),
    }

    preservation["all_checks_passed"] = all(
        preservation.values()
    )

    return {
        "physical_page_number": physical_page_number,
        "logical_page_number": None,
        "rendered_image_path": str(image_path),

        "image_information": {
            "width": detection_result["image_width"],
            "height": detection_result["image_height"],
        },

        "detection": detection_result,
        "classification": classification_result,
        "ocr": ocr_result,
        "relationships": relationship_result,

        "layout_evidence": {
            "gutter_candidates": gutter_result,
            "gutter_analysis_status": gutter_status,
            "spread_classification": "not_confirmed",
            "column_classification": "not_confirmed",
        },

        "reading_order": reading_order_result,

        "preservation": preservation,

        "page_processing_status": (
            "completed"
            if preservation["all_checks_passed"]
            else "completed_with_preservation_warnings"
        ),
    }


def process_pdf(
    pdf_path,
    page_numbers=None,
    output_dir="parsed_output/rendered_pages",
    dpi=200,
    language="eng",
    crop_padding=3,
):
    """
    Process a PDF using native extraction plus visual OCR.

    page_numbers:
        None -> process every physical page.
        [1, 3, 5] -> process only those 1-based physical pages.

    Native parser output is preserved separately from visual
    OCR output. This function does not merge duplicate text.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Input file must be a PDF.")

    # -----------------------------------------------------
    # 1. Native PDF extraction
    # -----------------------------------------------------

    native_result = parse_pdf(
        str(pdf_path),
        page_numbers=page_numbers,
    )

    statistics = native_result.get("statistics", {})

    total_physical_pages = statistics.get(
        "total_physical_pages"
    )

    if page_numbers is None:
        if not isinstance(total_physical_pages, int):
            raise RuntimeError(
                "Parser output does not contain a valid "
                "total_physical_pages statistic."
            )

        selected_pages = list(
            range(1, total_physical_pages + 1)
        )

    else:
        selected_pages = list(page_numbers)

        if not selected_pages:
            raise ValueError(
                "page_numbers cannot be an empty list."
            )

        if len(selected_pages) != len(set(selected_pages)):
            raise ValueError(
                "page_numbers cannot contain duplicates."
            )

        if any(
            not isinstance(number, int) or number < 1
            for number in selected_pages
        ):
            raise ValueError(
                "Page numbers must be positive integers."
            )

        if (
            isinstance(total_physical_pages, int)
            and any(
                number > total_physical_pages
                for number in selected_pages
            )
        ):
            raise ValueError(
                "A selected page number exceeds the PDF page count."
            )

    # -----------------------------------------------------
    # 2. Render and process selected physical pages
    # -----------------------------------------------------

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    page_results = []

    for physical_page_number in selected_pages:

        try:
            render_result = render_page(
                pdf_path=str(pdf_path),
                page_number=physical_page_number,
                output_dir=str(output_dir),
                dpi=dpi,
            )

            rendered_image_path = _get_rendered_image_path(
                render_result
            )

            page_result = process_one_page(
                image_path=rendered_image_path,
                physical_page_number=physical_page_number,
                language=language,
                crop_padding=crop_padding,
            )

            page_results.append(page_result)

        except Exception as error:
            page_results.append({
                "physical_page_number": physical_page_number,
                "logical_page_number": None,
                "page_processing_status": "failed",
                "error": str(error),
                "traceback": traceback.format_exc(),
            })

    # -----------------------------------------------------
    # 3. Document-level statistics
    # -----------------------------------------------------

    successful_pages = [
        page for page in page_results
        if page.get("page_processing_status", "").startswith(
            "completed"
        )
    ]

    failed_pages = [
        page for page in page_results
        if page.get("page_processing_status") == "failed"
    ]

    total_detected_regions = sum(
        page.get("detection", {}).get(
            "detected_region_count", 0
        )
        for page in successful_pages
    )

    total_ocr_regions = sum(
        page.get("ocr", {}).get("processed_regions", 0)
        for page in successful_pages
    )

    total_ocr_failures = sum(
        page.get("ocr", {}).get("failed_regions", 0)
        for page in successful_pages
    )

    return {
        "document": {
            "file_name": pdf_path.name,
            "file_path": str(pdf_path),
            "total_physical_pages": total_physical_pages,
            "selected_physical_pages": selected_pages,
        },

        "native_extraction": native_result,

        "visual_processing": {
            "total_pages_requested": len(selected_pages),
            "successfully_processed_pages": len(successful_pages),
            "failed_pages": len(failed_pages),
            "total_detected_regions": total_detected_regions,
            "total_ocr_regions": total_ocr_regions,
            "total_ocr_failures": total_ocr_failures,
            "pages": page_results,
        },

        "pipeline_status": (
            "completed"
            if not failed_pages
            else "completed_with_page_failures"
        ),

        "text_reconciliation_status": "not_yet_performed",
        "logical_page_assignment_status": "not_yet_performed",
        "final_layout_classification_status": "not_yet_performed",
    }


# Backward-compatible alias for callers expecting this name.
def process_pdf_pipeline(*args, **kwargs):
    return process_pdf(*args, **kwargs)
