
from PIL import Image

from layout.region_detector import (
    detect_content_regions,
    classify_regions,
    detect_region_relationships
)

from layout.column_detector import analyze_group_geometry

from layout.reading_order import (
    classify_paragraph_structure,
    reconstruct_page_reading_order,
    reconstruct_paragraphs,
    detect_cross_page_continuations,
    sort_regions_hierarchy_aware,
    analyze_region_roles,
    reconstruct_text_lines
)

from extraction.region_ocr import extract_all_regions_with_ocr


# ============================================================
# HELPERS
# ============================================================

def get_region_id(region, index=None):
    """
    Use relationship_id first after relationship analysis.
    Fall back to the original region identifiers.
    """

    for key in (
        "relationship_id",
        "region_id",
        "component_id"
    ):
        value = region.get(key)

        if value is not None:
            return value

    return index


def get_bbox(region):
    """
    Return a normalized dictionary bbox.

    Supports:
    - {"x0": ..., "y0": ..., "x1": ..., "y1": ...}
    - [x0, y0, x1, y1]
    - (x0, y0, x1, y1)
    """

    bbox = region.get("bbox")

    if bbox is None:
        bbox = region.get("original_bbox")

    if isinstance(bbox, dict):

        try:
            return {
                "x0": float(bbox["x0"]),
                "y0": float(bbox["y0"]),
                "x1": float(bbox["x1"]),
                "y1": float(bbox["y1"])
            }

        except (KeyError, TypeError, ValueError):
            return None

    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:

        try:
            x0, y0, x1, y1 = map(
                float,
                bbox[:4]
            )

            return {
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1
            }

        except (TypeError, ValueError):
            return None

    return None


def get_region_text(region):

    return str(
        region.get("ocr_text")
        or region.get("text")
        or ""
    ).strip()


def normalize_ocr_regions(ocr_regions):
    """
    Normalize OCR records.

    Preserve the original OCR fields and add
    consistent region_id, bbox and text fields.
    """

    normalized = []

    for index, region in enumerate(ocr_regions):

        item = dict(region)

        region_id = get_region_id(item, index)

        item["region_id"] = region_id

        bbox = (
            item.get("original_bbox")
            if item.get("original_bbox") is not None
            else item.get("bbox")
        )

        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:

            try:
                x0, y0, x1, y1 = map(
                    float,
                    bbox[:4]
                )

                item["bbox"] = {
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1
                }

            except (TypeError, ValueError):
                pass

        elif isinstance(bbox, dict):

            item["bbox"] = get_bbox({
                "bbox": bbox
            })

        item["text"] = get_region_text(item)

        normalized.append(item)

    return normalized


def print_section(title):

    print("\n")
    print("=" * 65)
    print(title)
    print("=" * 65)


def get_top_level_parent_regions(regions):
    """
    Find regions that have children but no parent.
    """

    return [
        region
        for region in regions
        if (
            region.get("parent_region_id") is None
            and region.get("child_region_ids")
        )
    ]


# ============================================================
# PROCESS ONE PHYSICAL PAGE
# ============================================================

def process_one_page(image_path, page_number):

    print_section(
        f"PROCESSING INPUT PAGE {page_number}"
    )

    # --------------------------------------------------------
    # STEP 1: READ PAGE IMAGE
    # --------------------------------------------------------

    image = Image.open(image_path).convert("RGB")

    image_width, image_height = image.size

    print("Image:", image_path)
    print("Width:", image_width)
    print("Height:", image_height)

    # --------------------------------------------------------
    # STEP 2: REGION DETECTION
    # --------------------------------------------------------

    print_section("STEP 2: REGION DETECTION")

    detection_result = detect_content_regions(
        image_path
    )

    detected_regions = detection_result["regions"]

    print(
        "Total detected regions:",
        len(detected_regions)
    )

    # --------------------------------------------------------
    # STEP 3: REGION CLASSIFICATION
    # --------------------------------------------------------

    print_section("STEP 3: REGION CLASSIFICATION")

    classification_result = classify_regions(
        detected_regions,
        image_width,
        image_height
    )

    classified_regions = classification_result["all_regions"]

    print(
        "Total detected:",
        classification_result["total_detected"]
    )

    print(
        "Total preserved:",
        classification_result["total_preserved"]
    )

    print(
        "Classification status:",
        classification_result["classification_status"]
    )

    assert (
        classification_result["total_detected"]
        == len(detected_regions)
    ), "Classification detection count mismatch."

    assert (
        classification_result["total_preserved"]
        == len(detected_regions)
    ), "Some detected regions were not preserved."

    # --------------------------------------------------------
    # STEP 4: REGION OCR
    # --------------------------------------------------------

    print_section("STEP 4: REGION OCR")

    ocr_result = extract_all_regions_with_ocr(
        image_path,
        classified_regions
    )

    ocr_regions = (
        ocr_result["regions"]
        if isinstance(ocr_result, dict)
        else ocr_result
    )

    print("OCR regions:", len(ocr_regions))

    assert len(ocr_regions) == len(classified_regions), (
        "OCR output count differs from classified region count."
    )

    # --------------------------------------------------------
    # STEP 5: NORMALIZE OCR RESULTS
    # --------------------------------------------------------

    print_section("STEP 5: NORMALIZE OCR RESULTS")

    page_ocr_regions = normalize_ocr_regions(
        ocr_regions
    )

    print(
        "Normalized OCR regions:",
        len(page_ocr_regions)
    )

    # --------------------------------------------------------
    # STEP 6: REGION RELATIONSHIPS
    # --------------------------------------------------------

    print_section("STEP 6: REGION RELATIONSHIPS")

    relationship_result = detect_region_relationships(
        page_ocr_regions
    )

    relationship_regions = relationship_result["regions"]

    print(
        "Total relationship regions:",
        len(relationship_regions)
    )

    print(
        "Valid geometry regions:",
        relationship_result["valid_geometry_regions"]
    )

    print(
        "Invalid geometry regions:",
        relationship_result["invalid_geometry_regions"]
    )

    parent_regions = get_top_level_parent_regions(
        relationship_regions
    )

    print(
        "Top-level parent candidates:",
        len(parent_regions)
    )

    # --------------------------------------------------------
    # STEP 7: HIERARCHY-AWARE ORDERING
    # --------------------------------------------------------

    print_section("STEP 7: HIERARCHY-AWARE ORDERING")

    hierarchy_result = sort_regions_hierarchy_aware(
        relationship_regions
    )

    ordered_regions = hierarchy_result["regions"]

    print(
        "Input regions:",
        hierarchy_result["total_regions"]
    )

    print(
        "Ordered regions:",
        hierarchy_result["total_ordered"]
    )

    print(
        "Preservation:",
        hierarchy_result["preservation_validated"]
    )

    # --------------------------------------------------------
    # STEP 8: REGION ROLE ANALYSIS
    # --------------------------------------------------------

    print_section("STEP 8: REGION ROLE ANALYSIS")

    role_result = analyze_region_roles(
        ordered_regions
    )

    role_regions = role_result["all_regions"]

    print("Role counts:")

    for role, count in role_result["role_counts"].items():

        print(f"{role}: {count}")

    # --------------------------------------------------------
    # STEP 9: REGION PRESERVATION
    # --------------------------------------------------------

    print_section("STEP 9: REGION PRESERVATION")

    original_ids = {
        get_region_id(region, index)
        for index, region in enumerate(page_ocr_regions)
    }

    hierarchy_ids = {
        get_region_id(region, index)
        for index, region in enumerate(ordered_regions)
    }

    role_ids = {
        get_region_id(region, index)
        for index, region in enumerate(role_regions)
    }

    assert len(original_ids) == len(page_ocr_regions), (
        "Duplicate or missing original region IDs."
    )

    assert original_ids == hierarchy_ids, (
        "Hierarchy ordering changed the region collection."
    )

    assert original_ids == role_ids, (
        "Role analysis changed the region collection."
    )

    print("Original OCR regions:", len(original_ids))
    print("Hierarchy regions:", len(hierarchy_ids))
    print("Role regions:", len(role_ids))
    print("Region preservation: PASSED")

    # --------------------------------------------------------
    # STEP 10: TEXT-LINE RECONSTRUCTION
    # --------------------------------------------------------

    print_section("STEP 10: TEXT-LINE RECONSTRUCTION")

    all_line_results = []

    for parent_index, parent in enumerate(
        parent_regions,
        start=1
    ):

        parent_id = get_region_id(parent)

        child_ids = set(
            parent.get("child_region_ids", [])
        )

        # Match using the same IDs created by the
        # relationship detector.
        children = [
            region
            for region in relationship_regions
            if get_region_id(region) in child_ids
        ]

        print("\nParent group:", parent_id)

        print(
            "Child IDs recorded by parent:",
            len(child_ids)
        )

        print(
            "Matched child regions:",
            len(children)
        )

        if not children:

            print(
                "No matched child regions. "
                "Skipping line reconstruction."
            )

            continue

        # ----------------------------------------------------
        # GEOMETRY ANALYSIS
        # ----------------------------------------------------

        # IMPORTANT:
        # This function is used only for geometry statistics.
        # Its returned records are NOT used as the input
        # to reconstruct_text_lines().
        #
        # We preserve the original OCR records below.

        geometry_result = analyze_group_geometry(
            children
        )

        print(
            "Geometry analysis valid regions:",
            geometry_result.get("valid_regions", "Not reported")
        )

        # ----------------------------------------------------
        # PREPARE ORIGINAL CHILD REGIONS
        # ----------------------------------------------------

        line_input = []

        for index, region in enumerate(children):

            item = dict(region)

            region_id = get_region_id(
                region,
                index
            )

            item["region_id"] = region_id

            item["parent_region_id"] = parent_id

            item["text"] = get_region_text(region)

            bbox = get_bbox(region)

            # Do not discard a region if its bbox is missing.
            # reconstruct_text_lines() can report invalid
            # geometry and preserve the original record.

            if bbox is not None:
                item["bbox"] = bbox

            line_input.append(item)

        print(
            "Original child records passed to line reconstruction:",
            len(line_input)
        )

        assert len(line_input) == len(children), (
            "Some child regions were lost before line reconstruction."
        )

        # ----------------------------------------------------
        # RECONSTRUCT TEXT LINES
        # ----------------------------------------------------

        line_result = reconstruct_text_lines(
            line_input
        )

        all_line_results.append({
            "parent_region_id": parent_id,
            "lines": line_result["lines"],
            "line_result": line_result
        })

        print(
            "Text regions:",
            line_result["text_regions_used"]
        )

        print(
            "Empty OCR regions:",
            line_result["empty_text_regions"]
        )

        print(
            "Invalid geometry:",
            line_result["invalid_geometry_regions"]
        )

        print(
            "Reconstructed lines:",
            line_result["total_lines"]
        )

        print(
            "Preserved regions:",
            line_result["preserved_regions"]
        )

        print(
            "Preservation:",
            line_result["preservation_validated"]
        )

        for line in line_result["lines"]:

            print(
                f"Line {line['line_number']}: "
                f"{line['text']}"
            )

        assert line_result["preservation_validated"], (
            f"Line preservation failed for parent {parent_id}."
        )

        assert (
            line_result["preserved_regions"] == len(line_input)
        ), (
            f"Not all child regions were preserved "
            f"for parent {parent_id}."
        )

    # --------------------------------------------------------
    # STEP 11: PAGE-LEVEL READING ORDER
    # --------------------------------------------------------

    print_section("STEP 11: PAGE-LEVEL READING ORDER")

    all_lines = []

    for group in all_line_results:

        all_lines.extend(group["lines"])

    print(
        "Total input lines:",
        len(all_lines)
    )

    # Parent groups are provisional reading groups.
    # Their left-to-right order is only a temporary
    # test assumption, not proof of a two-page spread.

    sorted_parents = sorted(
        parent_regions,
        key=lambda region: (
            get_bbox(region)["x0"]
            if get_bbox(region) is not None
            else float("inf")
        )
    )

    reading_groups = []

    for group_order, parent in enumerate(
        sorted_parents,
        start=1
    ):

        parent_id = get_region_id(parent)

        reading_groups.append({
            "group_id": f"parent_{parent_id}",
            "reading_order": group_order,
            "region_ids": [parent_id]
        })

    page_order_result = reconstruct_page_reading_order(
        all_lines,
        reading_groups=reading_groups
    )

    ordered_lines = page_order_result["lines"]

    print(
        "Ordered lines:",
        page_order_result["total_ordered_lines"]
    )

    print(
        "Ordering method:",
        page_order_result["ordering_method"]
    )

    print(
        "Ordering status:",
        page_order_result["ordering_status"]
    )

    for line in ordered_lines:

        print(
            f"{line['page_reading_order']}. "
            f"{line['text']}"
        )

    assert page_order_result["preservation_validated"], (
        "Page-level line preservation failed."
    )

    # --------------------------------------------------------
    # STEP 12: PARAGRAPH RECONSTRUCTION
    # --------------------------------------------------------

    print_section("STEP 12: PARAGRAPH RECONSTRUCTION")

    paragraph_result = reconstruct_paragraphs(
        ordered_lines
    )

    paragraphs = paragraph_result["paragraphs"]

    print(
        "Input lines:",
        paragraph_result["total_input_lines"]
    )

    print(
        "Valid text lines:",
        paragraph_result["valid_text_lines"]
    )

    print(
        "Invalid/empty lines:",
        paragraph_result["invalid_or_empty_lines"]
    )

    print(
        "Paragraph candidates:",
        paragraph_result["total_paragraphs"]
    )

    for paragraph in paragraphs:

        print(
            f"\nParagraph {paragraph['paragraph_number']}:"
        )

        print(paragraph["text"])

    # --------------------------------------------------------
    # STEP 13: HEADING AND LIST CLASSIFICATION
    # --------------------------------------------------------

    print_section("STEP 13: HEADING AND LIST CLASSIFICATION")

    structure_result = classify_paragraph_structure(
        paragraphs
    )

    classified_paragraphs = structure_result["paragraphs"]

    print("Structure counts:")

    for structure, count in structure_result["structure_counts"].items():

        print(f"{structure}: {count}")

    print(
        "Detected list groups:",
        structure_result["total_lists"]
    )

    for paragraph in classified_paragraphs:

        print(
            f"\nParagraph {paragraph.get('paragraph_number')}"
        )

        print(
            "Structure:",
            paragraph.get("structure_type")
        )

        print(
            "Confidence:",
            paragraph.get("structure_confidence")
        )

        print(
            "Text:",
            paragraph.get("text")
        )

    # --------------------------------------------------------
    # STEP 14: RETURN PAGE RESULTS
    # --------------------------------------------------------

    return {
        "page_number": page_number,
        "image_path": image_path,
        "detected_regions": detected_regions,
        "classified_regions": classified_regions,
        "ocr_regions": page_ocr_regions,
        "relationship_regions": relationship_regions,
        "hierarchy_regions": ordered_regions,
        "role_regions": role_regions,
        "line_results": all_line_results,
        "lines": ordered_lines,
        "paragraphs": paragraphs,
        "classified_paragraphs": classified_paragraphs,
        "structure_result": structure_result,
        "preservation_validated": (
            hierarchy_result["preservation_validated"]
            and role_result["preservation_validated"]
            and page_order_result["preservation_validated"]
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print_section("FULL PDF READING-ORDER PIPELINE")

    print(
        "Enter rendered page image paths separated by |"
    )

    print(
        r"Example: parsed_output\rendered_pages\physical_page_1.png|parsed_output\rendered_pages\physical_page_2.png"
    )

    raw_paths = input(
        "\nRendered image paths: "
    ).strip()

    image_paths = [
        path.strip().strip('"')
        for path in raw_paths.split("|")
        if path.strip()
    ]

    if not image_paths:

        print("No image paths provided.")

        return

    page_results = []

    for page_number, image_path in enumerate(
        image_paths,
        start=1
    ):

        try:

            result = process_one_page(
                image_path,
                page_number
            )

            page_results.append(result)

        except Exception as error:

            print_section(
                f"PAGE {page_number} PROCESSING ERROR"
            )

            print(
                type(error).__name__,
                error
            )

            raise

    # --------------------------------------------------------
    # STEP 15: CROSS-PAGE CONTINUATION
    # --------------------------------------------------------

    print_section("STEP 15: CROSS-PAGE CONTINUATION")

    if len(page_results) < 2:

        print(
            "SKIPPED: Cross-page continuation requires "
            "at least two sequential physical pages."
        )

        continuation_result = None

    else:

        cross_page_input = [
            {
                "page_number": result["page_number"],
                "paragraphs": result["classified_paragraphs"]
            }
            for result in page_results
        ]

        continuation_result = detect_cross_page_continuations(
            cross_page_input
        )

        print(
            "Pages processed:",
            continuation_result["total_pages"]
        )

        print(
            "Boundary checks:",
            continuation_result["total_boundary_checks"]
        )

        print(
            "Continuation candidates:",
            continuation_result["total_continuation_candidates"]
        )

        for relationship in continuation_result["relationships"]:

            print(
                "\nFrom page:",
                relationship["from_page"]
            )

            print(
                "To page:",
                relationship["to_page"]
            )

            print(
                "Previous text:",
                relationship["previous_text"]
            )

            print(
                "Following text:",
                relationship["following_text"]
            )

            print(
                "Score:",
                relationship["continuation_score"]
            )

            print(
                "Status:",
                relationship["continuation_status"]
            )

            print(
                "Evidence:",
                relationship["evidence"]
            )

            print(
                "Automatic merge:",
                relationship["automatic_merge_performed"]
            )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print_section("FINAL PIPELINE SUMMARY")

    print(
        "Pages processed:",
        len(page_results)
    )

    print(
        "Total detected regions:",
        sum(
            len(page["detected_regions"])
            for page in page_results
        )
    )

    print(
        "Total classified regions:",
        sum(
            len(page["classified_regions"])
            for page in page_results
        )
    )

    print(
        "Total OCR regions:",
        sum(
            len(page["ocr_regions"])
            for page in page_results
        )
    )

    print(
        "Total reconstructed lines:",
        sum(
            len(page["lines"])
            for page in page_results
        )
    )

    print(
        "Total paragraph candidates:",
        sum(
            len(page["paragraphs"])
            for page in page_results
        )
    )

    print(
        "Total classified paragraphs:",
        sum(
            len(page["classified_paragraphs"])
            for page in page_results
        )
    )

    all_pages_preserved = (
        bool(page_results)
        and all(
            page["preservation_validated"]
            for page in page_results
        )
    )

    print(
        "Page preservation checks:",
        "PASSED" if all_pages_preserved else "FAILED"
    )

    print_section("PIPELINE EXECUTION COMPLETED")


if __name__ == "__main__":
    main()
