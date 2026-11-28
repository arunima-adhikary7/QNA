
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import pymupdf


# =========================================================
# IMAGE REGION INSPECTOR
# =========================================================

def calculate_region_id(page_number, bbox, index):

    raw = (
        f"{page_number}|{bbox}|{index}"
    )

    return hashlib.sha1(
        raw.encode("utf-8")
    ).hexdigest()[:12]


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


def inspect_image_regions(
    pdf_path,
    page_numbers=None,
    output_dir="parsed_output/image_regions",
    padding=2,
    minimum_area=100,
):
    """
    Extract image placements from selected physical PDF pages.

    Coordinates are preserved in PDF points.

    Every detected image placement is independently inspected.
    Duplicate placements are retained because they may have
    different positions on the page.
    """

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if padding < 0:
        raise ValueError(
            "Padding cannot be negative."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    document = pymupdf.open(str(pdf_path))

    all_regions = []

    try:

        total_pages = len(document)

        if page_numbers is None:
            page_numbers = list(
                range(1, total_pages + 1)
            )

        page_numbers = sorted(
            set(page_numbers)
        )

        for page_number in page_numbers:

            if not isinstance(page_number, int):
                raise ValueError(
                    f"Invalid page number: {page_number}"
                )

            if not 1 <= page_number <= total_pages:
                raise ValueError(
                    f"Page {page_number} is outside "
                    f"the PDF page range."
                )

            page = document.load_page(
                page_number - 1
            )

            page_rect = page.rect

            page_area = (
                page_rect.width * page_rect.height
            )

            page_output_dir = (
                output_dir / f"page_{page_number:04d}"
            )

            page_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            page_dict = page.get_text("dict")

            image_blocks = [
                block
                for block in page_dict.get("blocks", [])
                if block.get("type") == 1
            ]

            page_regions = []

            for index, block in enumerate(
                image_blocks,
                start=1,
            ):

                original_bbox = block.get("bbox")

                if not validate_bbox(original_bbox):
                    continue

                x0, y0, x1, y1 = map(
                    float,
                    original_bbox,
                )

                original_rect = pymupdf.Rect(
                    x0, y0, x1, y1
                )

                clipped_rect = original_rect & page_rect

                if clipped_rect.is_empty:
                    continue

                if clipped_rect.is_infinite:
                    continue

                region_area = (
                    clipped_rect.width
                    * clipped_rect.height
                )

                if region_area < minimum_area:
                    continue

                expanded_rect = pymupdf.Rect(
                    clipped_rect.x0 - padding,
                    clipped_rect.y0 - padding,
                    clipped_rect.x1 + padding,
                    clipped_rect.y1 + padding,
                ) & page_rect

                region_id = calculate_region_id(
                    page_number,
                    original_bbox,
                    index,
                )

                image_path = (
                    page_output_dir
                    / f"region_{index:03d}_{region_id}.png"
                )

                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    clip=expanded_rect,
                    alpha=False,
                )

                pixmap.save(str(image_path))

                image_width = pixmap.width
                image_height = pixmap.height

                image_pixel_area = (
                    image_width * image_height
                )

                page_regions.append({

                    "region_id": region_id,

                    "physical_page_number": page_number,

                    "placement_index": index,

                    "region_type": "embedded_image_placement",

                    "source_bbox": [
                        round(x0, 2),
                        round(y0, 2),
                        round(x1, 2),
                        round(y1, 2),
                    ],

                    "clipped_bbox": [
                        round(clipped_rect.x0, 2),
                        round(clipped_rect.y0, 2),
                        round(clipped_rect.x1, 2),
                        round(clipped_rect.y1, 2),
                    ],

                    "crop_bbox": [
                        round(expanded_rect.x0, 2),
                        round(expanded_rect.y0, 2),
                        round(expanded_rect.x1, 2),
                        round(expanded_rect.y1, 2),
                    ],

                    "page_area": round(
                        page_area,
                        2,
                    ),

                    "region_area": round(
                        region_area,
                        2,
                    ),

                    "page_area_ratio": round(
                        region_area / page_area
                        if page_area else 0,
                        6,
                    ),

                    "rendered_width_pixels": image_width,

                    "rendered_height_pixels": image_height,

                    "rendered_pixel_area": image_pixel_area,

                    "image_file": str(image_path),

                    "inspection_status": "crop_created",
                })

            page_result = {

                "physical_page_number": page_number,

                "page_dimensions": {
                    "width": round(page_rect.width, 2),
                    "height": round(page_rect.height, 2),
                    "unit": "PDF points",
                },

                "detected_image_blocks": len(image_blocks),

                "saved_regions": len(page_regions),

                "regions": page_regions,
            }

            all_regions.append(page_result)

    finally:

        document.close()

    result = {

        "source_pdf": pdf_path.name,

        "processing_stage": "image_region_inspection",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_physical_pages_inspected": len(
            all_regions
        ),

        "total_image_regions": sum(
            page["saved_regions"]
            for page in all_regions
        ),

        "pages": all_regions,
    }

    metadata_path = (
        output_dir / "image_region_inspection.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return {

        "source_pdf": str(pdf_path),

        "metadata_file": str(metadata_path),

        "total_pages_inspected": len(all_regions),

        "total_image_regions": result[
            "total_image_regions"
        ],

        "status": "completed",
    }
