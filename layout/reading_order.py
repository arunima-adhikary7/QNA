
import math
import re
from collections import Counter


# ============================================================
# SHARED GEOMETRY AND REGION HELPERS
# ============================================================
def get_region_id(region, index=None):
    """
    Get a stable region identifier.
    ID 0 is valid and must not be treated as missing.
    """

    for key in (
        "region_id",
        "component_id",
        "relationship_id"
    ):
        value = region.get(key)

        if value is not None:
            return value

    return index
def get_parent_id(region):
    """Get the parent region ID, if available."""
    return region.get("parent_region_id")


def get_region_text(region):
    """
    Support common OCR text field names.
    """
    text = region.get("text")

    if text is None:
        text = region.get("ocr_text")

    return str(text or "").strip()


def get_bbox(region):
    """
    Read bounding boxes in either format:

    Dictionary:
        {"x0": 10, "y0": 20, "x1": 100, "y1": 50}

    List:
        [10, 20, 100, 50]

    Returns None when geometry is invalid.
    """

    if not isinstance(region, dict):
        return None

    bbox = region.get("bbox")

    try:

        if isinstance(bbox, dict):

            x0 = float(bbox["x0"])
            y0 = float(bbox["y0"])
            x1 = float(bbox["x1"])
            y1 = float(bbox["y1"])

        elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:

            x0, y0, x1, y1 = map(float, bbox[:4])

        else:
            return None

    except (KeyError, TypeError, ValueError, OverflowError):
        return None

    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None

    if x1 <= x0 or y1 <= y0:
        return None

    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1
    }


def bbox_width(bbox):
    return bbox["x1"] - bbox["x0"]


def bbox_height(bbox):
    return bbox["y1"] - bbox["y0"]


def calculate_vertical_overlap(bbox_a, bbox_b):
    """
    Calculate vertical overlap relative to the smaller height.
    """

    intersection = max(
        0.0,
        min(bbox_a["y1"], bbox_b["y1"])
        - max(bbox_a["y0"], bbox_b["y0"])
    )

    smaller_height = min(
        bbox_height(bbox_a),
        bbox_height(bbox_b)
    )

    if smaller_height <= 0:
        return 0.0

    return intersection / smaller_height


def calculate_horizontal_gap(bbox_a, bbox_b):
    """
    Calculate horizontal distance between two boxes.

    Returns zero if their horizontal ranges overlap.
    """

    if bbox_a["x1"] < bbox_b["x0"]:
        return bbox_b["x0"] - bbox_a["x1"]

    if bbox_b["x1"] < bbox_a["x0"]:
        return bbox_a["x0"] - bbox_b["x1"]

    return 0.0


def calculate_combined_bbox(items):
    """
    Calculate the enclosing bounding box of multiple items.
    """

    if not items:
        return None

    return {
        "x0": min(item["x0"] for item in items),
        "y0": min(item["y0"] for item in items),
        "x1": max(item["x1"] for item in items),
        "y1": max(item["y1"] for item in items)
    }


def validate_unique_region_ids(regions):
    """
    Validate IDs without modifying original regions.
    """

    identifiers = []

    for index, region in enumerate(regions):

        if not isinstance(region, dict):
            raise TypeError(
                f"Region at index {index} must be a dictionary."
            )

        region_id = get_region_id(region)

        if region_id is None:
            raise ValueError(
                f"Region at index {index} has no usable ID."
            )

        identifiers.append(region_id)

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate region IDs found.")

    return identifiers


# ============================================================
# 1. BASIC TOP-TO-BOTTOM READING ORDER
# ============================================================

def sort_regions_top_to_bottom(regions):
    """
    Basic geometric reading order.

    Sorts valid regions using:
        1. Vertical position.
        2. Horizontal position.
        3. Original input position.

    Invalid geometry is preserved separately.
    """

    if not isinstance(regions, list):
        raise TypeError("regions must be a list.")

    valid_regions = []
    invalid_regions = []

    for index, region in enumerate(regions):

        bbox = get_bbox(region)

        if bbox is None:

            invalid_regions.append({
                "original_index": index,
                "region": region,
                "reason": "invalid_or_missing_geometry"
            })

            continue

        valid_regions.append({
            "original_index": index,
            "region": region,
            "bbox": bbox
        })

    valid_regions.sort(
        key=lambda item: (
            item["bbox"]["y0"],
            item["bbox"]["x0"],
            item["original_index"]
        )
    )

    ordered = [
        item["region"]
        for item in valid_regions
    ]

    ordered.extend(
        item["region"]
        for item in invalid_regions
    )

    result_regions = []

    for index, region in enumerate(ordered, start=1):

        status = (
            "basic_geometric_order"
            if index <= len(valid_regions)
            else "geometry_unavailable"
        )

        result_regions.append({
            **region,
            "reading_order": index,
            "reading_order_status": status
        })

    return {
        "total_regions": len(regions),
        "total_ordered": len(result_regions),
        "valid_geometry_regions": len(valid_regions),
        "invalid_geometry_regions": len(invalid_regions),
        "invalid_region_details": invalid_regions,
        "regions": result_regions,
        "ordering_method": "top_to_bottom_then_left_to_right",
        "ordering_status": "basic_geometric_order_not_layout_aware"
    }


# ============================================================
# 2. HIERARCHY-AWARE READING ORDER
# ============================================================

def sort_regions_hierarchy_aware(regions):
    """
    Hierarchy-aware provisional ordering.

    Features:
        - Top-level region ordering.
        - Parent-child traversal.
        - Nested hierarchy support.
        - Missing-parent detection.
        - Circular-reference protection.
        - Orphan preservation.
        - Duplicate inclusion prevention.
        - Original region preservation.

    NOTE:
    A parent container may contain text also present in its
    children. This is a structural ordering, not a final
    deduplicated content sequence.
    """

    if not isinstance(regions, list):
        raise TypeError("regions must be a list.")

    identifiers = validate_unique_region_ids(regions)

    regions_by_id = {
        get_region_id(region): region
        for region in regions
    }

    children_by_parent = {}

    missing_parent_regions = []

    for region in regions:

        parent_id = get_parent_id(region)

        if parent_id is None:
            continue

        children_by_parent.setdefault(
            parent_id, []
        ).append(region)

        if parent_id not in regions_by_id:

            missing_parent_regions.append(
                get_region_id(region)
            )

    top_level = [
        region
        for region in regions
        if get_parent_id(region) is None
    ]

    ordered_regions = []
    visited_ids = set()

    def sort_group(group):

        return sort_regions_top_to_bottom(
            group
        )["regions"]

    def visit(region):

        region_id = get_region_id(region)

        if region_id in visited_ids:
            return

        visited_ids.add(region_id)

        ordered_regions.append(region)

        children = children_by_parent.get(
            region_id, []
        )

        for child in sort_group(children):
            visit(child)

    # Process normal top-level hierarchy.
    for region in sort_group(top_level):
        visit(region)

    # Process orphaned regions and circular hierarchy components.
    # The visited set prevents infinite recursion.
    remaining = [
        region
        for region in regions
        if get_region_id(region) not in visited_ids
    ]

    for region in sort_group(remaining):
        visit(region)

    final_regions = []

    for index, region in enumerate(
        ordered_regions, start=1
    ):

        region_id = get_region_id(region)

        parent_id = get_parent_id(region)

        if parent_id is not None and parent_id not in regions_by_id:
            status = "missing_parent_reference"

        elif region_id in missing_parent_regions:
            status = "orphan_region"

        else:
            status = "hierarchy_aware_provisional"

        final_regions.append({
            **region,
            "reading_order": index,
            "reading_order_status": status
        })

    # Verify that every input region appears exactly once.
    output_ids = [
        get_region_id(region)
        for region in final_regions
    ]

    assert len(output_ids) == len(identifiers)
    assert set(output_ids) == set(identifiers)
    assert len(output_ids) == len(set(output_ids))

    return {
        "total_regions": len(regions),
        "total_ordered": len(final_regions),
        "top_level_count": len(top_level),
        "parent_child_groups": len(children_by_parent),
        "missing_parent_count": len(missing_parent_regions),
        "missing_parent_region_ids": missing_parent_regions,
        "regions": final_regions,
        "ordering_method": "hierarchy_aware_geometric",
        "ordering_status": "provisional_not_layout_verified",
        "preservation_validated": True
    }


# ============================================================
# 3. REGION ROLE ANALYSIS
# ============================================================

def analyze_region_roles(regions):
    """
    Identify likely region roles.

    Features:
        - Container candidates.
        - Content candidates.
        - Visual/unrecognized candidates.
        - Standalone content.
        - Uncertain regions.
        - Parent-child token comparison.
        - Missing parent detection.
        - Parent-child geometry information.
        - Preservation validation.

    Classification remains heuristic.
    """

    if not isinstance(regions, list):
        raise TypeError("regions must be a list.")

    validate_unique_region_ids(regions)

    regions_by_id = {
        get_region_id(region): region
        for region in regions
    }

    children_by_parent = {}

    for region in regions:

        parent_id = get_parent_id(region)

        if parent_id is not None:

            children_by_parent.setdefault(
                parent_id, []
            ).append(region)

    def tokenize(text):
        return re.findall(
            r"[a-z0-9]+",
            str(text or "").lower()
        )

    analyzed_regions = []

    for index, region in enumerate(regions):

        region_id = get_region_id(region, index)
        parent_id = get_parent_id(region)

        children = children_by_parent.get(
            region_id, []
        )

        text = get_region_text(region)
        tokens = tokenize(text)

        bbox = get_bbox(region)

        if children:
            role = "container_candidate"

        elif parent_id is not None and tokens:
            role = "content_candidate"

        elif parent_id is not None:
            role = "visual_or_unrecognized_candidate"

        elif tokens:
            role = "standalone_content_candidate"

        else:
            role = "uncertain_region_candidate"

        parent_relation = "not_applicable"
        token_coverage = None
        matched_tokens = []

        parent_geometry_relation = "not_available"

        if parent_id is not None:

            parent = regions_by_id.get(parent_id)

            if parent is None:

                parent_relation = "parent_unavailable"

            else:

                parent_text = get_region_text(parent)

                parent_tokens = tokenize(parent_text)

                if not tokens:

                    parent_relation = "child_has_no_text"

                elif not parent_tokens:

                    parent_relation = "parent_has_no_text"

                else:

                    child_counts = Counter(tokens)
                    parent_counts = Counter(parent_tokens)

                    common = child_counts & parent_counts

                    matched_tokens = list(
                        common.elements()
                    )

                    token_coverage = (
                        sum(common.values()) / len(tokens)
                    )

                    if token_coverage >= 0.80:
                        parent_relation = "strong_token_overlap"

                    elif token_coverage >= 0.30:
                        parent_relation = "partial_token_overlap"

                    else:
                        parent_relation = "low_token_overlap"

                parent_bbox = get_bbox(parent)

                if bbox is not None and parent_bbox is not None:

                    inside = (
                        bbox["x0"] >= parent_bbox["x0"]
                        and bbox["y0"] >= parent_bbox["y0"]
                        and bbox["x1"] <= parent_bbox["x1"]
                        and bbox["y1"] <= parent_bbox["y1"]
                    )

                    parent_geometry_relation = (
                        "geometrically_inside_parent"
                        if inside
                        else "outside_or_crossing_parent"
                    )

        analyzed_regions.append({

            **region,

            "region_role": role,

            "child_count": len(children),

            "parent_text_relation": parent_relation,

            "parent_token_coverage": token_coverage,

            "matched_parent_tokens": matched_tokens,

            "parent_geometry_relation": parent_geometry_relation,

            "role_analysis_status": (
                "heuristic_not_semantically_verified"
            )
        })

    role_groups = {}

    for region in analyzed_regions:

        role = region["region_role"]

        role_groups.setdefault(
            role, []
        ).append(region)

    output_ids = [
        get_region_id(region)
        for region in analyzed_regions
    ]

    input_ids = [
        get_region_id(region)
        for region in regions
    ]

    assert output_ids == input_ids

    return {

        "total_regions": len(analyzed_regions),

        "role_counts": {
            role: len(group)
            for role, group in role_groups.items()
        },

        "all_regions": analyzed_regions,

        "role_groups": role_groups,

        "analysis_status": (
            "heuristic_roles_all_regions_preserved"
        ),

        "preservation_validated": True
    }


# ============================================================
# 4. TEXT-LINE RECONSTRUCTION
# ============================================================

def reconstruct_text_lines(
    regions,
    vertical_tolerance=0.45,
    minimum_vertical_overlap=0.35,
    maximum_horizontal_gap=3.0,
    maximum_height_ratio=2.5,
    require_same_parent=True
):
    """
    Reconstruct visual text lines from OCR regions.

    Features:
        1. Geometry validation.
        2. Empty OCR preservation.
        3. Invalid region preservation.
        4. Vertical center alignment.
        5. Vertical overlap analysis.
        6. Horizontal proximity analysis.
        7. Line-height compatibility.
        8. Parent-region consistency.
        9. Left-to-right member ordering.
        10. Combined line bounding boxes.
        11. Grouping diagnostics.
        12. Ambiguous candidate reporting.
        13. Original region preservation.
        14. Configurable geometric parameters.

    Important:
    These are initial heuristics, not universal constants.
    """

    if not isinstance(regions, list):
        raise TypeError("regions must be a list.")

    if not 0 < vertical_tolerance <= 1:
        raise ValueError(
            "vertical_tolerance must be between 0 and 1."
        )

    if not 0 <= minimum_vertical_overlap <= 1:
        raise ValueError(
            "minimum_vertical_overlap must be between 0 and 1."
        )

    if maximum_horizontal_gap <= 0:
        raise ValueError(
            "maximum_horizontal_gap must be positive."
        )

    if maximum_height_ratio < 1:
        raise ValueError(
            "maximum_height_ratio must be at least 1."
        )

    # --------------------------------------------------------
    # STEP 1: VALIDATE INPUT REGIONS
    # --------------------------------------------------------

    valid_regions = []
    invalid_regions = []
    empty_text_regions = []

    for index, region in enumerate(regions):

        if not isinstance(region, dict):

            invalid_regions.append({
                "original_index": index,
                "region": region,
                "reason": "region_is_not_a_dictionary"
            })

            continue

        bbox = get_bbox(region)

        if bbox is None:

            invalid_regions.append({
                "original_index": index,
                "region": region,
                "reason": "invalid_or_missing_geometry"
            })

            continue

        text = get_region_text(region)

        width = bbox_width(bbox)
        height = bbox_height(bbox)

        item = {

            "original_index": index,

            "region": region,

            "region_id": get_region_id(region, index),

            "parent_region_id": get_parent_id(region),

            "text": text,

            "bbox": bbox,

            "x0": bbox["x0"],
            "y0": bbox["y0"],
            "x1": bbox["x1"],
            "y1": bbox["y1"],

            "width": width,
            "height": height,

            "center_x": (bbox["x0"] + bbox["x1"]) / 2,

            "center_y": (bbox["y0"] + bbox["y1"]) / 2
        }

        if not text:

            empty_text_regions.append({
                "original_index": index,
                "region": region,
                "reason": "empty_ocr_text"
            })

            continue

        valid_regions.append(item)

    # --------------------------------------------------------
    # STEP 2: CALCULATE LOCAL HEIGHT REFERENCE
    # --------------------------------------------------------

    heights = sorted(
        item["height"]
        for item in valid_regions
    )

    if heights:

        middle = len(heights) // 2

        if len(heights) % 2:

            median_height = heights[middle]

        else:

            median_height = (
                heights[middle - 1] + heights[middle]
            ) / 2

    else:
        median_height = 0.0

    # --------------------------------------------------------
    # STEP 3: SORT REGIONS BY VERTICAL POSITION
    # --------------------------------------------------------

    valid_regions.sort(
        key=lambda item: (
            item["center_y"],
            item["x0"],
            item["original_index"]
        )
    )

    # --------------------------------------------------------
    # STEP 4: FIND WHETHER A REGION CAN JOIN A LINE
    # --------------------------------------------------------

    lines = []

    rejected_candidates = []

    def evaluate_candidate(item, line):

        members = line["members"]

        line_center = line["center_y"]
        line_height = line["typical_height"]

        center_distance = abs(
            item["center_y"] - line_center
        )

        allowed_vertical_distance = max(
            item["height"],
            line_height
        ) * vertical_tolerance

        if center_distance > allowed_vertical_distance:

            return {
                "accepted": False,
                "reason": "vertical_center_mismatch"
            }

        # Compare vertical overlap with the nearest member.
        overlaps = [
            calculate_vertical_overlap(
                item["bbox"],
                member["bbox"]
            )
            for member in members
        ]

        maximum_overlap = max(overlaps, default=0.0)

        if maximum_overlap < minimum_vertical_overlap:

            return {
                "accepted": False,
                "reason": "insufficient_vertical_overlap"
            }

        # Prevent substantially different text heights
        # from being joined into the same line.
        height_ratio = max(
            item["height"],
            line_height
        ) / min(
            item["height"],
            line_height
        )

        if height_ratio > maximum_height_ratio:

            return {
                "accepted": False,
                "reason": "incompatible_line_heights"
            }

        # Parent-region guard.
        if require_same_parent:

            existing_parents = {
                member["parent_region_id"]
                for member in members
            }

            if (
                item["parent_region_id"] not in existing_parents
                or len(existing_parents) > 1
            ):

                return {
                    "accepted": False,
                    "reason": "different_parent_regions"
                }

        # Check horizontal distance to the closest member.
        horizontal_gaps = [
            calculate_horizontal_gap(
                item["bbox"],
                member["bbox"]
            )
            for member in members
        ]

        nearest_gap = min(horizontal_gaps, default=0.0)

        allowed_horizontal_gap = (
            max(item["height"], line_height)
            * maximum_horizontal_gap
        )

        if nearest_gap > allowed_horizontal_gap:

            return {
                "accepted": False,
                "reason": "horizontal_gap_too_large",
                "horizontal_gap": nearest_gap
            }

        # Lower score means a better geometric match.
        vertical_score = (
            center_distance / max(allowed_vertical_distance, 1e-9)
        )

        height_score = (
            abs(math.log(height_ratio))
            if height_ratio > 0
            else 1.0
        )

        horizontal_score = (
            nearest_gap / max(allowed_horizontal_gap, 1e-9)
        )

        score = (
            0.55 * vertical_score
            + 0.25 * (1.0 - maximum_overlap)
            + 0.10 * height_score
            + 0.10 * horizontal_score
        )

        return {
            "accepted": True,
            "score": score,
            "vertical_distance": center_distance,
            "vertical_overlap": maximum_overlap,
            "height_ratio": height_ratio,
            "horizontal_gap": nearest_gap
        }

    # --------------------------------------------------------
    # STEP 5: GROUP REGIONS INTO VISUAL LINES
    # --------------------------------------------------------

    for item in valid_regions:

        best_line = None
        best_score = float("inf")
        best_diagnostics = None

        rejected_for_item = []

        for line in lines:

            result = evaluate_candidate(item, line)

            if not result["accepted"]:

                rejected_for_item.append({
                    "candidate_line": line["temporary_id"],
                    "reason": result["reason"]
                })

                continue

            if result["score"] < best_score:

                best_score = result["score"]
                best_line = line
                best_diagnostics = result

        if best_line is None:

            new_line = {

                "temporary_id": len(lines) + 1,

                "members": [item],

                "center_y": item["center_y"],

                "typical_height": item["height"],

                "grouping_decisions": []
            }

            lines.append(new_line)

            if rejected_for_item:

                rejected_candidates.append({
                    "region_id": item["region_id"],
                    "rejected_candidates": rejected_for_item
                })

        else:

            best_line["members"].append(item)

            members = best_line["members"]

            best_line["center_y"] = sum(
                member["center_y"]
                for member in members
            ) / len(members)

            member_heights = sorted(
                member["height"]
                for member in members
            )

            mid = len(member_heights) // 2

            if len(member_heights) % 2:

                best_line["typical_height"] = member_heights[mid]

            else:

                best_line["typical_height"] = (
                    member_heights[mid - 1]
                    + member_heights[mid]
                ) / 2

            best_line["grouping_decisions"].append({

                "region_id": item["region_id"],

                "decision": "joined_existing_line",

                **best_diagnostics
            })

    # --------------------------------------------------------
    # STEP 6: SORT LINE MEMBERS AND BUILD LINE OBJECTS
    # --------------------------------------------------------

    lines.sort(
        key=lambda line: (
            line["center_y"],
            min(member["x0"] for member in line["members"])
        )
    )

    reconstructed_lines = []

    for line_number, line in enumerate(lines, start=1):

        members = sorted(
            line["members"],
            key=lambda item: (
                item["x0"],
                item["original_index"]
            )
        )

        line_bbox = calculate_combined_bbox(
            members
        )

        line_text = " ".join(
            member["text"]
            for member in members
        )

        # Calculate basic grouping confidence.
        # This is a geometric score, not OCR accuracy.
        if line["grouping_decisions"]:

            average_score = sum(
                decision["score"]
                for decision in line["grouping_decisions"]
            ) / len(line["grouping_decisions"])

            grouping_confidence = max(
                0.0,
                min(1.0, 1.0 - average_score)
            )

        else:

            # A single-member line has no grouping comparison.
            grouping_confidence = None

        reconstructed_lines.append({

            "line_number": line_number,

            "text": line_text,

            "bbox": line_bbox,

            "center_y": line["center_y"],

            "height": bbox_height(line_bbox),

            "region_ids": [
                member["region_id"]
                for member in members
            ],

            "regions": [
                member["region"]
                for member in members
            ],

            "member_count": len(members),

            "parent_region_ids": list({
                member["parent_region_id"]
                for member in members
            }),

            "grouping_confidence": grouping_confidence,

            "grouping_decisions": line["grouping_decisions"],

            "line_status": (
                "single_region_line"
                if len(members) == 1
                else "multi_region_reconstructed_line"
            )
        })

    # --------------------------------------------------------
    # STEP 7: PRESERVATION VALIDATION
    # --------------------------------------------------------

    used_region_objects = [
        id(member["region"])
        for line in lines
        for member in line["members"]
    ]

    empty_region_objects = [
        id(item["region"])
        for item in empty_text_regions
    ]

    invalid_region_objects = [
        id(item["region"])
        for item in invalid_regions
    ]

    all_preserved_objects = (
        used_region_objects
        + empty_region_objects
        + invalid_region_objects
    )

    preservation_valid = (
        len(all_preserved_objects) == len(regions)
        and len(set(all_preserved_objects)) == len(regions)
    )

    assert preservation_valid, (
        "Region preservation validation failed."
    )

    # --------------------------------------------------------
    # STEP 8: RETURN RESULTS AND DIAGNOSTICS
    # --------------------------------------------------------

    return {

        "total_input_regions": len(regions),

        "valid_geometry_regions": (
            len(valid_regions)
            + len(empty_text_regions)
        ),

        "text_regions_used": len(valid_regions),

        "empty_text_regions": len(empty_text_regions),

        "invalid_geometry_regions": len(invalid_regions),

        "total_lines": len(reconstructed_lines),

        "multi_region_lines": sum(
            1
            for line in reconstructed_lines
            if line["member_count"] > 1
        ),

        "single_region_lines": sum(
            1
            for line in reconstructed_lines
            if line["member_count"] == 1
        ),

        "lines": reconstructed_lines,

        "empty_regions": [
            item["region"]
            for item in empty_text_regions
        ],

        "invalid_regions": [
            item["region"]
            for item in invalid_regions
        ],

        "invalid_region_details": invalid_regions,

        "rejected_grouping_candidates": rejected_candidates,

        "median_region_height": median_height,

        "configuration": {

            "vertical_tolerance": vertical_tolerance,

            "minimum_vertical_overlap": minimum_vertical_overlap,

            "maximum_horizontal_gap": maximum_horizontal_gap,

            "maximum_height_ratio": maximum_height_ratio,

            "require_same_parent": require_same_parent
        },

        "preserved_regions": len(all_preserved_objects),

        "preservation_validated": preservation_valid,

        "status": (
            "provisional_geometry_aware_line_reconstruction"
        )
    }


# ============================================================
# SHARED HELPERS FOR PARAGRAPHS, STRUCTURE AND PAGE ORDER
# ============================================================

def get_line_text(line):
    return str(line.get("text") or "").strip()


def get_line_bbox(line):
    """
    Read a reconstructed line bbox.
    Supports dictionary and list formats.
    """
    bbox = line.get("bbox")

    if isinstance(bbox, dict):
        try:
            values = {
                "x0": float(bbox["x0"]),
                "y0": float(bbox["y0"]),
                "x1": float(bbox["x1"]),
                "y1": float(bbox["y1"])
            }
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x0, y0, x1, y1 = map(float, bbox[:4])
            values = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
        except (TypeError, ValueError, OverflowError):
            return None

    else:
        return None

    if not all(math.isfinite(value) for value in values.values()):
        return None

    if values["x1"] <= values["x0"] or values["y1"] <= values["y0"]:
        return None

    return values


def get_line_parent_ids(line):
    """
    Return parent IDs as a set.

    Lines produced by reconstruct_text_lines() contain
    parent_region_ids.
    """
    parent_ids = line.get("parent_region_ids")

    if parent_ids is None:
        parent_id = line.get("parent_region_id")
        return {parent_id} if parent_id is not None else set()

    if not isinstance(parent_ids, (list, tuple, set)):
        return {parent_ids}

    return {
        parent_id
        for parent_id in parent_ids
        if parent_id is not None
    }


def get_line_height(line):
    bbox = get_line_bbox(line)

    if bbox is None:
        return None

    return bbox_height(bbox)


def median_value(values):
    values = sorted(
        value for value in values
        if isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )

    if not values:
        return None

    middle = len(values) // 2

    if len(values) % 2:
        return values[middle]

    return (values[middle - 1] + values[middle]) / 2


# ============================================================
# 7. PARAGRAPH RECONSTRUCTION
# ============================================================

def reconstruct_paragraphs(
    lines,
    maximum_vertical_gap_factor=1.5,
    maximum_indent_difference_factor=1.5,
    require_same_parent=True
):
    """
    Combine reconstructed text lines into paragraph candidates.

    Uses:
        1. Vertical distance between consecutive lines.
        2. Left indentation similarity.
        3. Parent-region consistency.
        4. Optional column/group consistency.
        5. Original line IDs and bounding boxes.

    This is geometric paragraph reconstruction.
    It does not prove that every group is a semantic paragraph.
    """

    if not isinstance(lines, list):
        raise TypeError("lines must be a list.")

    if maximum_vertical_gap_factor <= 0:
        raise ValueError("maximum_vertical_gap_factor must be positive.")

    if maximum_indent_difference_factor <= 0:
        raise ValueError("maximum_indent_difference_factor must be positive.")

    valid_lines = []
    invalid_lines = []

    for index, line in enumerate(lines):

        if not isinstance(line, dict):
            invalid_lines.append({
                "original_index": index,
                "line": line,
                "reason": "line_is_not_a_dictionary"
            })
            continue

        bbox = get_line_bbox(line)
        text = get_line_text(line)

        if bbox is None:
            invalid_lines.append({
                "original_index": index,
                "line": line,
                "reason": "invalid_or_missing_bbox"
            })
            continue

        if not text:
            invalid_lines.append({
                "original_index": index,
                "line": line,
                "reason": "empty_line_text"
            })
            continue

        valid_lines.append({
            "original_index": index,
            "line": line,
            "text": text,
            "bbox": bbox,
            "height": bbox_height(bbox),
            "parent_ids": get_line_parent_ids(line),
            "column_id": line.get("column_id"),
            "reading_group_id": line.get("reading_group_id")
        })

    typical_height = median_value([
        item["height"] for item in valid_lines
    ])

    paragraphs = []

    def can_join(previous, current):
        previous_bbox = previous["bbox"]
        current_bbox = current["bbox"]

        vertical_gap = (
            current_bbox["y0"] - previous_bbox["y1"]
        )

        allowed_gap = (
            typical_height * maximum_vertical_gap_factor
            if typical_height is not None
            else 0
        )

        if vertical_gap < 0:
            # Overlapping lines should not automatically be joined.
            return False, "line_boxes_overlap", vertical_gap

        if vertical_gap > allowed_gap:
            return False, "vertical_gap_too_large", vertical_gap

        indent_difference = abs(
            current_bbox["x0"] - previous_bbox["x0"]
        )

        allowed_indent_difference = (
            typical_height * maximum_indent_difference_factor
            if typical_height is not None
            else 0
        )

        if indent_difference > allowed_indent_difference:
            return False, "indentation_changed", vertical_gap

        if require_same_parent:
            if previous["parent_ids"] != current["parent_ids"]:
                return False, "different_parent_regions", vertical_gap

        if (
            previous["column_id"] is not None
            and current["column_id"] is not None
            and previous["column_id"] != current["column_id"]
        ):
            return False, "different_columns", vertical_gap

        if (
            previous["reading_group_id"] is not None
            and current["reading_group_id"] is not None
            and previous["reading_group_id"] != current["reading_group_id"]
        ):
            return False, "different_reading_groups", vertical_gap

        return True, "compatible_line_geometry", vertical_gap

    for item in valid_lines:

        if not paragraphs:
            paragraphs.append({
                "members": [item],
                "joining_decisions": []
            })
            continue

        current_paragraph = paragraphs[-1]
        previous_item = current_paragraph["members"][-1]

        accepted, reason, vertical_gap = can_join(
            previous_item,
            item
        )

        if accepted:
            current_paragraph["members"].append(item)
            current_paragraph["joining_decisions"].append({
                "line_index": item["original_index"],
                "decision": "joined_previous_paragraph",
                "reason": reason,
                "vertical_gap": vertical_gap
            })
        else:
            paragraphs.append({
                "members": [item],
                "joining_decisions": []
            })

    reconstructed = []

    for paragraph_number, paragraph in enumerate(paragraphs, start=1):

        members = paragraph["members"]

        combined_bbox = calculate_combined_bbox([
            item["bbox"] for item in members
        ])

        paragraph_text = " ".join(
            item["text"] for item in members
        )

        line_ids = []

        for item in members:
            line_id = item["line"].get("line_number")

            if line_id is None:
                line_id = item["original_index"] + 1

            line_ids.append(line_id)

        reconstructed.append({
            "paragraph_number": paragraph_number,
            "text": paragraph_text,
            "bbox": combined_bbox,
            "line_ids": line_ids,
            "line_count": len(members),
            "lines": [
                item["line"] for item in members
            ],
            "parent_region_ids": sorted(
                set().union(*[
                    item["parent_ids"] for item in members
                ]),
                key=str
            ),
            "joining_decisions": paragraph["joining_decisions"],
            "paragraph_status": "geometric_paragraph_candidate"
        })

    return {
        "total_input_lines": len(lines),
        "valid_text_lines": len(valid_lines),
        "invalid_or_empty_lines": len(invalid_lines),
        "total_paragraphs": len(reconstructed),
        "paragraphs": reconstructed,
        "invalid_lines": invalid_lines,
        "typical_line_height": typical_height,
        "configuration": {
            "maximum_vertical_gap_factor": maximum_vertical_gap_factor,
            "maximum_indent_difference_factor": maximum_indent_difference_factor,
            "require_same_parent": require_same_parent
        },
        "status": "provisional_geometric_paragraph_reconstruction"
    }


# ============================================================
# 8. HEADING AND LIST STRUCTURE RECONSTRUCTION
# ============================================================

def classify_paragraph_structure(paragraphs):
    """
    Identify likely:
        - Headings
        - Numbered list items
        - Lettered list items
        - Bulleted list items
        - Ordinary paragraphs
        - Uncertain content

    Text and geometry are evidence, not semantic certainty.
    Original paragraph text is never removed.
    """

    if not isinstance(paragraphs, list):
        raise TypeError("paragraphs must be a list.")

    list_pattern = re.compile(
        r"""^\s*(
            (?:\d{1,3}[.)])|
            (?:[a-zA-Z][.)])|
            (?:[ivxlcdmIVXLCDM]+[.)])|
            (?:[-*•▪◦‣])
        )\s+""",
        re.VERBOSE
    )

    def get_font_sizes(paragraph):
        sizes = []

        for line in paragraph.get("lines", []):
            for region in line.get("regions", []):
                for span in region.get("spans", []):
                    size = span.get("size")

                    if isinstance(size, (int, float)) and size > 0:
                        sizes.append(float(size))

                # Some extractors may store font size directly.
                size = region.get("font_size")

                if isinstance(size, (int, float)) and size > 0:
                    sizes.append(float(size))

        return sizes

    all_font_sizes = []

    for paragraph in paragraphs:
        all_font_sizes.extend(get_font_sizes(paragraph))

    typical_font_size = median_value(all_font_sizes)

    classified = []

    for index, paragraph in enumerate(paragraphs):

        text = str(paragraph.get("text") or "").strip()

        if not text:
            item = {
                **paragraph,
                "structure_type": "uncertain",
                "structure_confidence": 0.0,
                "classification_reasons": ["empty_paragraph"]
            }
            classified.append(item)
            continue

        reasons = []
        list_match = list_pattern.match(text)

        font_sizes = get_font_sizes(paragraph)
        paragraph_font_size = median_value(font_sizes)

        font_is_large = (
            paragraph_font_size is not None
            and typical_font_size is not None
            and paragraph_font_size > typical_font_size * 1.15
        )

        is_short = len(text.split()) <= 12
        is_uppercase = (
            len(text) > 2
            and text == text.upper()
            and any(character.isalpha() for character in text)
        )

        ends_with_colon = text.endswith(":")
        ends_with_sentence_punctuation = text.endswith(
            (".", "!", "?", ";")
        )

        if list_match:
            marker = list_match.group(1)

            if marker in ("-", "*", "•", "▪", "◦", "‣"):
                structure_type = "bulleted_list_item"
            elif marker.isdigit():
                structure_type = "numbered_list_item"
            elif len(marker) == 2 and marker[0].isalpha():
                structure_type = "lettered_list_item"
            else:
                structure_type = "ordered_list_item"

            reasons.append("leading_list_marker")
            confidence = 0.90

        else:
            heading_score = 0

            if font_is_large:
                heading_score += 2
                reasons.append("larger_than_typical_font")

            if is_short:
                heading_score += 1
                reasons.append("short_text")

            if is_uppercase:
                heading_score += 2
                reasons.append("uppercase_text")

            if ends_with_colon:
                heading_score += 1
                reasons.append("ends_with_colon")

            if not ends_with_sentence_punctuation:
                heading_score += 1
                reasons.append("no_sentence_ending_punctuation")

            if heading_score >= 3:
                structure_type = "heading_candidate"
                confidence = min(0.95, 0.45 + heading_score * 0.08)

            elif text.startswith(("Note:", "Warning:", "Example:")):
                structure_type = "label_or_note_candidate"
                confidence = 0.75
                reasons.append("known_label_pattern")

            else:
                structure_type = "paragraph_candidate"
                confidence = 0.65
                reasons.append("no_strong_heading_or_list_signal")

        classified.append({
            **paragraph,
            "structure_type": structure_type,
            "structure_confidence": round(confidence, 3),
            "classification_reasons": reasons,
            "detected_list_marker": (
                list_match.group(1) if list_match else None
            ),
            "font_size_evidence": {
                "paragraph_font_size": paragraph_font_size,
                "typical_font_size": typical_font_size,
                "font_is_larger": font_is_large
            }
        })

    # Group consecutive list items into list structures.
    list_groups = []
    current_list = []

    list_types = {
        "bulleted_list_item",
        "numbered_list_item",
        "lettered_list_item",
        "ordered_list_item"
    }

    def save_current_list():
        if not current_list:
            return

        list_groups.append({
            "list_number": len(list_groups) + 1,
            "items": list(current_list),
            "item_count": len(current_list),
            "list_status": "consecutive_list_item_group"
        })

        current_list.clear()

    for paragraph in classified:

        if paragraph["structure_type"] in list_types:

            if current_list:
                previous_type = current_list[-1]["structure_type"]
                current_type = paragraph["structure_type"]

                if previous_type != current_type:
                    save_current_list()

            current_list.append(paragraph)

        else:
            save_current_list()

    save_current_list()

    structure_counts = {}

    for paragraph in classified:
        kind = paragraph["structure_type"]
        structure_counts[kind] = structure_counts.get(kind, 0) + 1

    return {
        "total_paragraphs": len(classified),
        "structure_counts": structure_counts,
        "paragraphs": classified,
        "lists": list_groups,
        "total_lists": len(list_groups),
        "typical_font_size": typical_font_size,
        "status": "heuristic_heading_and_list_classification"
    }


# ============================================================
# 9. PAGE-LEVEL READING ORDER
# ============================================================

def reconstruct_page_reading_order(
    lines,
    reading_groups=None
):
    """
    Reconstruct reading order for one physical page.

    If reading_groups are supplied, they define the order of
    columns, spread sides, or other detected layout groups.

    Expected reading_groups format:

        [
            {
                "group_id": "left",
                "reading_order": 1,
                "region_ids": [1]
            },
            {
                "group_id": "right",
                "reading_order": 2,
                "region_ids": [2]
            }
        ]

    A line belongs to a group when one of its
    parent_region_ids matches a group's region_ids.

    If groups are not supplied, this function uses a basic
    top-to-bottom, left-to-right fallback.
    """

    if not isinstance(lines, list):
        raise TypeError("lines must be a list.")

    if reading_groups is not None and not isinstance(reading_groups, list):
        raise TypeError("reading_groups must be a list or None.")

    valid_lines = []
    invalid_lines = []

    for index, line in enumerate(lines):

        if not isinstance(line, dict):
            invalid_lines.append({
                "original_index": index,
                "line": line,
                "reason": "line_is_not_a_dictionary"
            })
            continue

        bbox = get_line_bbox(line)

        if bbox is None:
            invalid_lines.append({
                "original_index": index,
                "line": line,
                "reason": "invalid_or_missing_bbox"
            })
            continue

        valid_lines.append({
            "original_index": index,
            "line": line,
            "bbox": bbox,
            "parent_ids": get_line_parent_ids(line)
        })

    ordered_items = []
    ordering_method = "basic_geometric_fallback"

    if reading_groups:

        ordering_method = "detected_layout_group_order"

        sorted_groups = sorted(
            reading_groups,
            key=lambda group: (
                group.get("reading_order", float("inf")),
                str(group.get("group_id", ""))
            )
        )

        assigned_indices = set()

        for group in sorted_groups:

            group_ids = set(group.get("region_ids", []))
            group_lines = []

            for item in valid_lines:

                if item["original_index"] in assigned_indices:
                    continue

                if item["parent_ids"] & group_ids:
                    group_lines.append(item)
                    assigned_indices.add(item["original_index"])

            group_lines.sort(
                key=lambda item: (
                    item["bbox"]["y0"],
                    item["bbox"]["x0"],
                    item["original_index"]
                )
            )

            for item in group_lines:
                ordered_items.append({
                    **item,
                    "reading_group_id": group.get("group_id"),
                    "reading_group_order": group.get("reading_order")
                })

        # Never discard lines that were not assigned to a group.
        unassigned = [
            item for item in valid_lines
            if item["original_index"] not in assigned_indices
        ]

        unassigned.sort(
            key=lambda item: (
                item["bbox"]["y0"],
                item["bbox"]["x0"],
                item["original_index"]
            )
        )

        for item in unassigned:
            ordered_items.append({
                **item,
                "reading_group_id": None,
                "reading_group_order": None
            })

    else:

        ordered_items = sorted(
            valid_lines,
            key=lambda item: (
                item["bbox"]["y0"],
                item["bbox"]["x0"],
                item["original_index"]
            )
        )

    ordered_lines = []

    for order, item in enumerate(ordered_items, start=1):

        ordered_lines.append({
            **item["line"],
            "page_reading_order": order,
            "reading_group_id": item.get("reading_group_id"),
            "reading_group_order": item.get("reading_group_order"),
            "page_order_status": ordering_method
        })

    return {
        "total_input_lines": len(lines),
        "total_ordered_lines": len(ordered_lines),
        "invalid_lines": invalid_lines,
        "lines": ordered_lines,
        "ordering_method": ordering_method,
        "ordering_status": (
            "layout_group_order_with_unassigned_fallback"
            if reading_groups
            else "geometric_fallback_not_layout_verified"
        ),
        "preservation_validated": (
            len(ordered_lines) + len(invalid_lines) == len(lines)
        )
    }


# ============================================================
# 10. CROSS-PAGE CONTINUATION DETECTION
# ============================================================

def detect_cross_page_continuations(pages):
    """
    Find likely continuation relationships between adjacent pages.

    Expected input:

        [
            {
                "page_number": 1,
                "paragraphs": [...]
            },
            {
                "page_number": 2,
                "paragraphs": [...]
            }
        ]

    This function does not join or delete paragraphs.
    It only reports possible continuation relationships.
    """

    if not isinstance(pages, list):
        raise TypeError("pages must be a list.")

    normalized_pages = []

    for index, page in enumerate(pages):

        if not isinstance(page, dict):
            raise TypeError(
                f"Page at index {index} must be a dictionary."
            )

        paragraphs = page.get("paragraphs", [])

        if not isinstance(paragraphs, list):
            raise TypeError(
                f"Paragraphs for page at index {index} must be a list."
            )

        normalized_pages.append({
            **page,
            "page_number": page.get("page_number", index + 1),
            "paragraphs": paragraphs
        })

    normalized_pages.sort(
        key=lambda page: page["page_number"]
    )

    relationships = []

    for index in range(len(normalized_pages) - 1):

        current_page = normalized_pages[index]
        next_page = normalized_pages[index + 1]

        current_paragraphs = current_page["paragraphs"]
        next_paragraphs = next_page["paragraphs"]

        if not current_paragraphs or not next_paragraphs:
            continue

        previous = current_paragraphs[-1]
        following = next_paragraphs[0]

        previous_text = str(previous.get("text") or "").strip()
        following_text = str(following.get("text") or "").strip()

        if not previous_text or not following_text:
            continue

        score = 0
        reasons = []

        # A hyphen at the page end can indicate a split word.
        if previous_text.endswith(("-", "‐", "‑")):
            score += 3
            reasons.append("possible_hyphenated_word_continuation")

        # A sentence without terminal punctuation may continue.
        elif not previous_text.endswith((".", "!", "?", ":", ";")):
            score += 2
            reasons.append("previous_paragraph_has_no_terminal_punctuation")

        # Lowercase beginning may indicate continuation.
        if following_text[0].islower():
            score += 2
            reasons.append("next_paragraph_starts_with_lowercase")

        # A list item may continue on the next page.
        previous_type = previous.get("structure_type", "")
        following_type = following.get("structure_type", "")

        list_types = {
            "bulleted_list_item",
            "numbered_list_item",
            "lettered_list_item",
            "ordered_list_item"
        }

        if previous_type in list_types or following_type in list_types:
            score += 1
            reasons.append("list_structure_near_page_boundary")

        # Explicit continuation metadata can be supplied by
        # another stage of the pipeline.
        if previous.get("continues_on_next_page") is True:
            score += 3
            reasons.append("explicit_continuation_metadata")

        if following.get("continues_from_previous_page") is True:
            score += 3
            reasons.append("explicit_previous_page_metadata")

        if score >= 3:
            status = "likely_continuation_candidate"
        elif score >= 2:
            status = "possible_continuation_candidate"
        else:
            status = "weak_continuation_evidence"

        relationships.append({
            "from_page": current_page["page_number"],
            "to_page": next_page["page_number"],
            "from_paragraph_number": previous.get("paragraph_number"),
            "to_paragraph_number": following.get("paragraph_number"),
            "previous_text": previous_text,
            "following_text": following_text,
            "continuation_score": score,
            "continuation_status": status,
            "evidence": reasons,
            "automatic_merge_performed": False
        })

    return {
        "total_pages": len(normalized_pages),
        "total_boundary_checks": max(0, len(normalized_pages) - 1),
        "total_continuation_candidates": len(relationships),
        "relationships": relationships,
        "status": "cross_page_continuation_candidates_only"
    }