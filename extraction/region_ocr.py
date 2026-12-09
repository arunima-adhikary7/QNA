
from pathlib import Path
from PIL import Image

from extraction.ocr_service import run_structured_ocr


def crop_region(image, bbox, padding=3):
    """
    Crop a detected region from the rendered page.

    Input bbox uses:
    {"x0": ..., "y0": ..., "x1": ..., "y1": ...}
    """

    image_width, image_height = image.size

    x0 = max(0, int(bbox["x0"]) - padding)
    y0 = max(0, int(bbox["y0"]) - padding)

    x1 = min(image_width, int(bbox["x1"]) + padding)
    y1 = min(image_height, int(bbox["y1"]) + padding)

    if x1 <= x0 or y1 <= y0:
        raise ValueError("Invalid region bounding box.")

    cropped_image = image.crop((x0, y0, x1, y1))

    return cropped_image, (x0, y0)


def restore_coordinates(data, offset_x, offset_y):
    """
    Restore OCR crop coordinates to original page coordinates.

    Your OCR service returns bbox as:
    [x0, y0, x1, y1]

    This function preserves that format.
    """

    if isinstance(data, dict):

        for key, value in data.items():

            if key == "bbox" and isinstance(value, (list, tuple)):
                if len(value) == 4:
                    data[key] = [
                        value[0] + offset_x,
                        value[1] + offset_y,
                        value[2] + offset_x,
                        value[3] + offset_y
                    ]
            else:
                restore_coordinates(
                    value,
                    offset_x,
                    offset_y
                )

    elif isinstance(data, list):

        for item in data:
            restore_coordinates(
                item,
                offset_x,
                offset_y
            )

    return data


def extract_region_with_ocr(
    image,
    region,
    language="eng",
    padding=3
):
    """
    Extract text from one detected region using existing OCR.
    """

    bbox = region.get("bbox", region.get("region_bbox"))

    if bbox is None:
      raise ValueError("Region does not contain a bounding box.")

    cropped_image, crop_origin = crop_region(
        image,
        bbox,
        padding
    )

    crop_x, crop_y = crop_origin

    # Reuse existing OCR engine.
    ocr_result = run_structured_ocr(
        cropped_image,
        language=language
    )

    if not isinstance(ocr_result, dict):
        raise TypeError(
            "OCR service must return a dictionary."
        )

    # Restore all nested word, line and block coordinates.
    ocr_result = restore_coordinates(
        ocr_result,
        crop_x,
        crop_y
    )

    return {
        "region_id": region.get("region_id", region.get("component_id")),
        "category": region.get(
            "category",
            "unknown"
        ),
        "original_bbox": dict(bbox),
        "ocr_text": ocr_result.get("text", ""),
        "words": ocr_result.get("words", []),
        "lines": ocr_result.get("lines", []),
        "blocks": ocr_result.get("blocks", []),
        "statistics": ocr_result.get("statistics", {}),
        "image_information": ocr_result.get(
            "image_information", {}
        ),
        "ocr_configuration": ocr_result.get(
            "ocr_configuration", {}
        ),
        "status": "completed"
    }


def extract_all_regions_with_ocr(
    image_path,
    regions,
    language="eng",
    padding=3
):
    """
    OCR every supplied region.

    Regions are retained even when OCR fails or finds no text.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    results = []

    with Image.open(image_path) as source_image:

        image = source_image.convert("RGB")

        for index, region in enumerate(regions, start=1):

            try:
                result = extract_region_with_ocr(
                    image=image,
                    region=region,
                    language=language,
                    padding=padding
                )

                if not result["ocr_text"].strip():
                    result["text_status"] = "no_text_detected"
                else:
                    result["text_status"] = "text_detected"

            except Exception as error:

                result = {
                    "region_id": region.get(
                        "region_id",
                        region.get("component_id", index)
                    ),
                    "category": region.get(
                        "category",
                        "unknown"
                    ),
                    "original_bbox": dict(
                        region.get("bbox", {})
                    ),
                    "ocr_text": "",
                    "words": [],
                    "lines": [],
                    "blocks": [],
                    "statistics": {},
                    "image_information": {},
                    "ocr_configuration": {},
                    "status": "failed",
                    "text_status": "ocr_error",
                    "error": str(error)
                }

            results.append(result)

    return {
        "image_path": str(image_path),
        "total_regions": len(regions),
        "processed_regions": len(results),
        "successful_regions": sum(
            item["status"] == "completed"
            for item in results
        ),
        "failed_regions": sum(
            item["status"] == "failed"
            for item in results
        ),
        "regions": results
    }
