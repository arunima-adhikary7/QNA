
from PIL import Image

from layout.region_detector import (
    detect_content_regions,
    classify_regions,
    detect_region_relationships
)

from layout.column_detector import (
    analyze_group_geometry,
    group_regions_horizontally
)

from layout.reading_order import (
    sort_regions_hierarchy_aware,
    analyze_region_roles,
    reconstruct_text_lines,
    reconstruct_page_reading_order,
    reconstruct_paragraphs,
    classify_paragraph_structure,
    detect_cross_page_continuations
)

from extraction.region_ocr import (
    extract_all_regions_with_ocr
)


# ============================================================
# SHARED HELPERS
# ============================================================

def get_stable_region_id(region):
    """Get an ID without accidentally treating ID 0 as missing."""

    region_id = region.get("region_id")

    if region_id is None:
        region_id = region.get("component_id")

    return region_id


def get_region_x0(region):
    """Read the left coordinate from a region."""

    bbox = region.get("bbox")

    if isinstance(bbox, dict):
        try:
            return float(bbox["x0"])
        except (KeyError, TypeError, ValueError):
            return float("inf")

    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            return float(bbox[0])
        except (TypeError, ValueError):
            return float("inf")

    return float("inf")


# ============================================================
# PROCESS ONE PHYSICAL PAGE
# ============================================================

def process_page(image_path, page_number):

    print("\n")
    print("=" * 65)
    print(f"PROCESSING PHYSICAL PAGE {page_number}")
    print("=" * 65)

    # ========================================================
    # STEP 1: READ IMAGE DIMENSIONS
    # ========================================================

    with Image.open(image_path) as image:
        image_width, image_height = image.size

    print("\n========== IMAGE INFORMATION ==========")
    print("Image path:", image_path)
    print("Image width:", image_width)
    print("Image height:", image_height)

    # ========================================================
    # STEP 2: DETECT VISUAL REGIONS
    # ========================================================

    detection = detect_content_regions(image_path)

    detected_regions = detection["regions"]

    print("\n========== REGION DETECTION ==========")
    print("Total detected regions:", len(detected_regions))

    # ========================================================
    # STEP 3: CLASSIFY REGIONS
    # ========================================================

    classification = classify_regions(
        detected_regions,
        image_width=image_width,
        image_height=image_height
    )

    all_regions = classification["all_regions"]

    print("\n========== REGION CLASSIFICATION ==========")
    print("Total detected:", classification["total_detected"])
    print("Total preserved:", classification["total_preserved"])
    print(
        "Classification status:",
        classification["classification_status"]
    )

    assert len(all_regions) == len(detected_regions)

    # ========================================================
    # STEP 4: EXTRACT OCR
    # ========================================================

    ocr_result = extract_all_regions_with_ocr(
        image_path=image_path,
        regions=all_regions,
        language="eng"
    )

    ocr_regions = ocr_result["regions"]

    print("\n========== OCR EXTRACTION ==========")
    print("Total OCR regions:", len(ocr_regions))
    print("OCR status:", ocr_result.get("status"))

    # ========================================================
    # STEP 5: NORMALIZE OCR REGION STRUCTURE
    # ========================================================

    reading_regions = []

    for region in ocr_regions:

        region_id = get_stable_region_id(region)

        reading_regions.append({

            "region_id": region_id,

            "bbox": (
                region.get("original_bbox")
                if region.get("original_bbox") is not None
                else region.get("bbox")
            ),

            "text": region.get("ocr_text", ""),

            "category": region.get("category"),

            "original_region": region

        })

    print("\n========== NORMALIZED REGIONS ==========")
    print("Total normalized regions:", len(reading_regions))

    # ========================================================
    # STEP 6: DETECT PARENT-CHILD RELATIONSHIPS
    # ========================================================

    relationship_result = detect_region_relationships(
        reading_regions
    )

    relationship_regions = relationship_result["regions"]

    print("\n========== REGION RELATIONSHIPS ==========")
    print("Total regions:", relationship_result["total_regions"])
    print(
        "Relationship status:",
        relationship_result.get(
            "relationship_status",
            relationship_result.get("status")
        )
    )

    for region in relationship_regions:

        print("\n--------------------------------")
        print("Region ID:", region["region_id"])
        print("Parent:", region["parent_region_id"])
        print("Children:", region["child_region_ids"])
        print("Overlapping regions:", region["overlapping_region_ids"])

    # ========================================================
    # STEP 7: IDENTIFY TOP-LEVEL REGIONS
    # ========================================================

    top_level_regions = [

        region

        for region in relationship_regions

        if region.get("parent_region_id") is None

    ]

    # Sort parent containers from left to right.
    # This is a geometric fallback, not proof of a two-page spread.

    top_level_regions.sort(
        key=get_region_x0
    )

    print("\n========== TOP-LEVEL REGIONS ==========")
    print("Top-level region count:", len(top_level_regions))

    for parent in top_level_regions:

        print(
            "Parent ID:",
            parent["region_id"]
        )

    # ========================================================
    # STEP 8: HORIZONTAL REGION GROUPING
    # ========================================================

    print("\n========== HORIZONTAL REGION GROUPING ==========")

    for parent in top_level_regions:

        parent_id = parent["region_id"]

        children = [

            region

            for region in relationship_regions

            if region.get("parent_region_id") == parent_id

        ]

        geometry = analyze_group_geometry(children)

        grouping = group_regions_horizontally(
            geometry["regions"]
        )

        print("\nParent region:", parent_id)
        print("Child regions:", len(children))
        print("Valid geometry regions:", geometry["valid_regions"])
        print("Horizontal groups:", grouping["total_groups"])

        for index, group in enumerate(
            grouping["groups"],
            start=1
        ):

            print(
                "Group",
                index,
                "Region IDs:",
                [
                    region["region_id"]
                    for region in group
                ]
            )

    # ========================================================
    # STEP 9: HIERARCHY-AWARE READING ORDER
    # ========================================================

    ordering_result = sort_regions_hierarchy_aware(
        relationship_regions
    )

    ordered_regions = ordering_result["regions"]

    print("\n========== HIERARCHY-AWARE READING ORDER ==========")

    print("Total regions:", ordering_result["total_regions"])
    print("Total ordered:", ordering_result["total_ordered"])
    print("Top-level regions:", ordering_result["top_level_count"])
    print("Parent-child groups:", ordering_result["parent_child_groups"])

    print("Ordering method:", ordering_result["ordering_method"])
    print("Ordering status:", ordering_result["ordering_status"])

    # ========================================================
    # STEP 10: DISPLAY ORDERED REGIONS
    # ========================================================

    print("\n========== ORDERED REGIONS ==========")

    for region in ordered_regions:

        print("\n--------------------------------")
        print("Region ID:", region["region_id"])
        print("Reading order:", region["reading_order"])
        print("Parent:", region.get("parent_region_id"))
        print("Bounding box:", region.get("bbox"))
        print("Category:", region.get("category"))
        print("Text:", region.get("text", "")[:150])

    # ========================================================
    # STEP 11: ANALYZE REGION ROLES
    # ========================================================

    role_result = analyze_region_roles(
        ordered_regions
    )

    print("\n========== REGION ROLE ANALYSIS ==========")

    print("Total regions:", role_result["total_regions"])
    print("Role counts:", role_result["role_counts"])
    print("Analysis status:", role_result["analysis_status"])

    for region in role_result["all_regions"]:

        print("\n--------------------------------")
        print("Region ID:", region["region_id"])
        print("Role:", region["region_role"])
        print("Parent:", region.get("parent_region_id"))
        print("Children count:", region["child_count"])

        print(
            "Parent text relation:",
            region["parent_text_relation"]
        )

        print(
            "Parent token coverage:",
            region["parent_token_coverage"]
        )

        print(
            "Matched parent tokens:",
            region["matched_parent_tokens"]
        )

        print("Text:", region.get("text", "")[:150])

    # ========================================================
    # STEP 12: VALIDATE REGION PRESERVATION
    # ========================================================

    original_count = len(ocr_regions)
    ordered_count = len(ordered_regions)

    original_region_ids = {
        get_stable_region_id(region)
        for region in ocr_regions
    }

    ordered_region_ids = {
        region["region_id"]
        for region in ordered_regions
    }

    role_region_ids = {
        region["region_id"]
        for region in role_result["all_regions"]
    }

    assert None not in original_region_ids
    assert None not in ordered_region_ids

    assert relationship_result["total_regions"] == original_count

    assert ordering_result["total_regions"] == original_count
    assert ordering_result["total_ordered"] == original_count

    assert ordered_count == original_count

    assert len(original_region_ids) == original_count
    assert len(ordered_region_ids) == original_count
    assert len(role_region_ids) == original_count

    assert original_region_ids == ordered_region_ids
    assert ordered_region_ids == role_region_ids

    assert role_result["total_regions"] == original_count

    print("\n========== REGION PRESERVATION VALIDATION ==========")

    print("Original OCR regions:", original_count)
    print("Ordered regions:", ordered_count)
    print("Role-analyzed regions:", len(role_region_ids))
    print("Unique region IDs:", len(ordered_region_ids))

    print("Preservation validation: PASSED")

    # ========================================================
    # STEP 13: TEXT LINE RECONSTRUCTION
    # ========================================================

    print("\n========== TEXT LINE RECONSTRUCTION ==========")

    all_line_results = []
    all_reconstructed_lines = []

    for parent in top_level_regions:

        parent_id = parent["region_id"]

        children = [

            region

            for region in relationship_regions

            if region.get("parent_region_id") == parent_id

        ]

        # ----------------------------------------------------
        # 13A: ANALYZE GROUP GEOMETRY
        # ----------------------------------------------------

        geometry = analyze_group_geometry(children)

        # ----------------------------------------------------
        # 13B: NORMALIZE BOUNDING BOXES
        # ----------------------------------------------------

        line_input = []

        for region in geometry["regions"]:

            line_input.append({

                "region_id": region["region_id"],

                "parent_region_id": parent_id,

                "bbox": {

                    "x0": region["x0"],
                    "y0": region["y0"],
                    "x1": region["x1"],
                    "y1": region["y1"]

                },

                "text": region.get("text", ""),

                "category": region.get("category"),

                "original_region": region.get("original_region")

            })

        # ----------------------------------------------------
        # 13C: RECONSTRUCT TEXT LINES
        # ----------------------------------------------------

        line_result = reconstruct_text_lines(
            line_input
        )

        all_line_results.append({

            "parent_region_id": parent_id,

            "line_result": line_result

        })

        all_reconstructed_lines.extend(
            line_result["lines"]
        )

        # ----------------------------------------------------
        # 13D: DISPLAY LINE STATISTICS
        # ----------------------------------------------------

        print("\n--------------------------------")
        print("Parent Region:", parent_id)

        print(
            "Input regions:",
            line_result["total_input_regions"]
        )

        print(
            "Valid geometry:",
            line_result["valid_geometry_regions"]
        )

        print(
            "Invalid geometry:",
            line_result["invalid_geometry_regions"]
        )

        print(
            "Text regions used:",
            line_result["text_regions_used"]
        )

        print(
            "Empty OCR regions:",
            line_result["empty_text_regions"]
        )

        print(
            "Reconstructed lines:",
            line_result["total_lines"]
        )

        print(
            "Single-region lines:",
            line_result["single_region_lines"]
        )

        print(
            "Multi-region lines:",
            line_result["multi_region_lines"]
        )

        print(
            "Preserved regions:",
            line_result["preserved_regions"]
        )

        print(
            "Preservation valid:",
            line_result["preservation_validated"]
        )

        # ----------------------------------------------------
        # 13E: DISPLAY RECONSTRUCTED LINES
        # ----------------------------------------------------

        for line in line_result["lines"]:

            print("\nLine:", line["line_number"])
            print("Region IDs:", line["region_ids"])
            print("Text:", line["text"])
            print("Bounding box:", line["bbox"])

            print(
                "Grouping confidence:",
                line["grouping_confidence"]
            )

            print(
                "Line status:",
                line["line_status"]
            )

        # ----------------------------------------------------
        # 13F: VALIDATE LINE PRESERVATION
        # ----------------------------------------------------

        assert line_result["preservation_validated"] is True

        assert (
            line_result["preserved_regions"]
            == line_result["total_input_regions"]
        )

    # ========================================================
    # STEP 14: PAGE-LEVEL READING ORDER
    # ========================================================

    print("\n========== PAGE-LEVEL READING ORDER ==========")

    # Each top-level parent is used as a reading group.
    # Left-to-right ordering is only a provisional fallback.
    # A real layout detector must establish whether these
    # groups represent columns, spread sides, or other regions.

    reading_groups = []

    for group_order, parent in enumerate(
        top_level_regions,
        start=1
    ):

        reading_groups.append({

            "group_id": parent["region_id"],

            "reading_order": group_order,

            "region_ids": [
                parent["region_id"]
            ]

        })

    page_order_result = reconstruct_page_reading_order(
        all_reconstructed_lines,
        reading_groups=reading_groups
    )

    page_ordered_lines = page_order_result["lines"]

    print(
        "Input lines:",
        page_order_result["total_input_lines"]
    )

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

    print(
        "Preservation validated:",
        page_order_result["preservation_validated"]
    )

    for line in page_ordered_lines:

        print("\nPage reading order:", line["page_reading_order"])
        print("Reading group:", line.get("reading_group_id"))
        print("Text:", line["text"])

    assert page_order_result["preservation_validated"] is True

    # ========================================================
    # STEP 15: PARAGRAPH RECONSTRUCTION
    # ========================================================

    print("\n========== PARAGRAPH RECONSTRUCTION ==========")

    paragraph_result = reconstruct_paragraphs(
        page_ordered_lines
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
        "Invalid or empty lines:",
        paragraph_result["invalid_or_empty_lines"]
    )

    print(
        "Reconstructed paragraphs:",
        paragraph_result["total_paragraphs"]
    )

    print(
        "Paragraph status:",
        paragraph_result["status"]
    )

    for paragraph in paragraphs:

        print("\n--------------------------------")
        print("Paragraph:", paragraph["paragraph_number"])
        print("Line IDs:", paragraph["line_ids"])
        print("Line count:", paragraph["line_count"])
        print("Bounding box:", paragraph["bbox"])
        print("Text:", paragraph["text"])
        print("Status:", paragraph["paragraph_status"])

    # ========================================================
    # STEP 16: HEADING AND LIST STRUCTURE RECONSTRUCTION
    # ========================================================

    print("\n========== HEADING AND LIST RECONSTRUCTION ==========")

    structure_result = classify_paragraph_structure(
        paragraphs
    )

    structured_paragraphs = structure_result["paragraphs"]

    print(
        "Total paragraphs:",
        structure_result["total_paragraphs"]
    )

    print(
        "Structure counts:",
        structure_result["structure_counts"]
    )

    print(
        "Total detected lists:",
        structure_result["total_lists"]
    )

    print(
        "Structure status:",
        structure_result["status"]
    )

    for paragraph in structured_paragraphs:

        print("\n--------------------------------")
        print(
            "Paragraph:",
            paragraph["paragraph_number"]
        )

        print(
            "Structure type:",
            paragraph["structure_type"]
        )

        print(
            "Structure confidence:",
            paragraph["structure_confidence"]
        )

        print(
            "Classification reasons:",
            paragraph["classification_reasons"]
        )

        print("Text:", paragraph["text"])

    # --------------------------------------------------------
    # DISPLAY GROUPED LISTS
    # --------------------------------------------------------

    print("\n========== DETECTED LIST GROUPS ==========")

    for list_group in structure_result["lists"]:

        print("\nList number:", list_group["list_number"])
        print("Item count:", list_group["item_count"])

        for item in list_group["items"]:

            print(
                " - ",
                item["detected_list_marker"],
                item["text"]
            )

    # ========================================================
    # STEP 17: PAGE-LEVEL PRESERVATION VALIDATION
    # ========================================================

    print("\n========== PAGE PRESERVATION VALIDATION ==========")

    print("Original OCR regions:", original_count)

    print(
        "Hierarchy regions:",
        ordering_result["total_ordered"]
    )

    print(
        "Role-analyzed regions:",
        role_result["total_regions"]
    )

    print(
        "Child regions passed to line reconstruction:",
        sum(
            item["line_result"]["total_input_regions"]
            for item in all_line_results
        )
    )

    print(
        "Reconstructed lines:",
        len(all_reconstructed_lines)
    )

    print(
        "Page-ordered lines:",
        len(page_ordered_lines)
    )

    print(
        "Reconstructed paragraphs:",
        len(paragraphs)
    )

    print(
        "Structured paragraphs:",
        len(structured_paragraphs)
    )

    assert len(page_ordered_lines) == len(all_reconstructed_lines)

    assert len(structured_paragraphs) == len(paragraphs)

    # Parent containers are retained in relationship/role results.
    # Their text is not passed into child line reconstruction,
    # because that could duplicate the text inside their children.

    return {
        "page_number": page_number,
        "image_path": image_path,
        "ocr_region_count": original_count,
        "relationship_regions": relationship_regions,
        "role_result": role_result,
        "line_results": all_line_results,
        "lines": page_ordered_lines,
        "paragraph_result": paragraph_result,
        "structure_result": structure_result,
        "paragraphs": structured_paragraphs
    }


# ============================================================
# PROCESS MULTIPLE PAGES
# ============================================================

def main():

    print("Enter one or more rendered page image paths.")
    print("Separate multiple paths using |")
    print(
        r'Example: parsed_output\rendered_pages\physical_page_1.png'
        r'|parsed_output\rendered_pages\physical_page_2.png'
    )

    raw_paths = input(
        "\nEnter rendered image path(s): "
    ).strip()

    image_paths = [
        path.strip().strip('"')
        for path in raw_paths.split("|")
        if path.strip()
    ]

    if not image_paths:
        raise ValueError("At least one image path is required.")

    # ========================================================
    # PROCESS EACH PAGE
    # ========================================================

    processed_pages = []

    for page_number, image_path in enumerate(
        image_paths,
        start=1
    ):

        page_result = process_page(
            image_path=image_path,
            page_number=page_number
        )

        processed_pages.append(page_result)

    # ========================================================
    # STEP 18: CROSS-PAGE CONTINUATION
    # ========================================================

    print("\n")
    print("=" * 65)
    print("CROSS-PAGE CONTINUATION ANALYSIS")
    print("=" * 65)

    continuation_input = [

        {
            "page_number": page["page_number"],
            "paragraphs": page["paragraphs"]
        }

        for page in processed_pages

    ]

    if len(continuation_input) >= 2:

        continuation_result = detect_cross_page_continuations(
            continuation_input
        )

        print(
            "Pages processed:",
            continuation_result["total_pages"]
        )

        print(
            "Page boundaries checked:",
            continuation_result["total_boundary_checks"]
        )

        print(
            "Continuation candidates:",
            continuation_result["total_continuation_candidates"]
        )

        print(
            "Continuation status:",
            continuation_result["status"]
        )

        for relationship in continuation_result["relationships"]:

            print("\n--------------------------------")

            print(
                "From page:",
                relationship["from_page"]
            )

            print(
                "To page:",
                relationship["to_page"]
            )

            print(
                "Previous paragraph:",
                relationship["from_paragraph_number"]
            )

            print(
                "Next paragraph:",
                relationship["to_paragraph_number"]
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
                "Continuation score:",
                relationship["continuation_score"]
            )

            print(
                "Continuation status:",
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

    else:

        print("Only one page was supplied.")
        print(
            "Cross-page continuation cannot be evaluated "
            "without an adjacent page."
        )

        continuation_result = {
            "total_pages": 1,
            "total_boundary_checks": 0,
            "total_continuation_candidates": 0,
            "relationships": [],
            "status": "not_enough_pages"
        }

    # ========================================================
    # FINAL PIPELINE SUMMARY
    # ========================================================

    print("\n")
    print("=" * 65)
    print("FINAL PIPELINE SUMMARY")
    print("=" * 65)

    total_ocr_regions = sum(
        page["ocr_region_count"]
        for page in processed_pages
    )

    total_lines = sum(
        len(page["lines"])
        for page in processed_pages
    )

    total_paragraphs = sum(
        len(page["paragraphs"])
        for page in processed_pages
    )

    total_lists = sum(
        page["structure_result"]["total_lists"]
        for page in processed_pages
    )

    total_parent_groups = sum(
        len(page["line_results"])
        for page in processed_pages
    )

    print("Physical pages processed:", len(processed_pages))
    print("Total OCR regions:", total_ocr_regions)
    print("Parent groups processed:", total_parent_groups)
    print("Total reconstructed lines:", total_lines)
    print("Total reconstructed paragraphs:", total_paragraphs)
    print("Total detected list groups:", total_lists)

    print(
        "Cross-page continuation candidates:",
        continuation_result["total_continuation_candidates"]
    )

    print("\nPIPELINE EXECUTION COMPLETED")


if __name__ == "__main__":
    main()
