
import cv2
import numpy as np


def detect_content_regions(image_path):
    """
    Detect visual content regions in a rendered PDF page.

    Returns bounding boxes, area, and dimensions for
    detected connected regions.

    This is a visual region detector, not a semantic
    paragraph or table detector.
    """

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    height, width = image.shape

    # Step 1: Convert the page into a binary image.
    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Step 2: Join nearby foreground pixels.
    # Kernel size is relative to image dimensions.
    horizontal_kernel_width = max(3, round(width * 0.015))
    vertical_kernel_height = max(3, round(height * 0.005))

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            horizontal_kernel_width,
            vertical_kernel_height
        )
    )

    connected = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Step 3: Find connected components.
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            connected,
            connectivity=8
        )
    )

    regions = []

    # Component 0 represents the background.
    for component_id in range(1, count):

        x = int(stats[component_id, cv2.CC_STAT_LEFT])
        y = int(stats[component_id, cv2.CC_STAT_TOP])

        w = int(stats[component_id, cv2.CC_STAT_WIDTH])
        h = int(stats[component_id, cv2.CC_STAT_HEIGHT])

        area = int(stats[component_id, cv2.CC_STAT_AREA])

        # Discard extremely small components.
        # Keep the threshold proportional to page area.
        minimum_area = max(4, round(width * height * 0.000005))

        if area < minimum_area:
            continue

        regions.append({
            "component_id": component_id,
            "bbox": {
                "x0": x,
                "y0": y,
                "x1": x + w,
                "y1": y + h
            },
            "width": w,
            "height": h,
            "area": area,
            "centroid": {
                "x": round(float(centroids[component_id][0]), 2),
                "y": round(float(centroids[component_id][1]), 2)
            }
        })

    # Sort visually from top to bottom, then left to right.
    regions.sort(
        key=lambda region: (
            region["bbox"]["y0"],
            region["bbox"]["x0"]
        )
    )

    return {
        "image_path": image_path,
        "image_width": width,
        "image_height": height,
        "total_components": count - 1,
        "detected_region_count": len(regions),
        "regions": regions,
        "status": "visual_regions_detected_not_classified"
    }




def group_text_lines(regions, image_width, image_height):
    """
    Groups nearby text-line regions into paragraph-like blocks.

    Improvements:
    1. Compares against the last line, not the entire group bbox.
    2. Checks vertical gap.
    3. Checks horizontal overlap or alignment.
    4. Checks similarity of line heights.
    5. Prevents a line from joining multiple groups.
    """

    if not regions:
        return []

    # 1. Sort lines from top to bottom, then left to right.
    sorted_regions = sorted(
        regions,
        key=lambda r: (
            r["bbox"]["y0"],
            r["bbox"]["x0"]
        )
    )

    # 2. Estimate typical line height.
    heights = [
        r["height"]
        for r in sorted_regions
        if r["height"] > 0
    ]

    if not heights:
        return []

    typical_height = float(np.median(heights))

    # Initial heuristic parameters. These need testing on varied PDFs.
    max_vertical_gap = typical_height * 0.9
    alignment_tolerance = typical_height * 0.75
    min_horizontal_overlap = 0.30

    groups = []

    # 3. Process each line.
    for region in sorted_regions:

        current = region["bbox"]
        current_height = region["height"]

        best_group = None
        best_gap = float("inf")

        # 4. Compare with the last line of each existing group.
        for group in groups:

            previous_region = group["line_regions"][-1]
            previous = previous_region["bbox"]

            previous_height = previous_region["height"]

            # Check vertical gap.
            vertical_gap = current["y0"] - previous["y1"]

            if vertical_gap < 0:
                continue

            if vertical_gap > max_vertical_gap:
                continue

            # Check line-height similarity.
            if previous_height <= 0 or current_height <= 0:
                continue

            height_ratio = (
                current_height / previous_height
            )

            if not 0.65 <= height_ratio <= 1.50:
                continue

            # Calculate horizontal overlap.
            overlap = max(
                0,
                min(current["x1"], previous["x1"])
                - max(current["x0"], previous["x0"])
            )

            smaller_width = min(
                current["x1"] - current["x0"],
                previous["x1"] - previous["x0"]
            )

            if smaller_width <= 0:
                continue

            overlap_ratio = overlap / smaller_width

            # Check left-edge alignment.
            left_aligned = (
                abs(current["x0"] - previous["x0"])
                <= alignment_tolerance
            )

            # At least one horizontal relationship is required.
            if (
                overlap_ratio < min_horizontal_overlap
                and not left_aligned
            ):
                continue

            # Select the closest eligible previous line.
            if vertical_gap < best_gap:
                best_gap = vertical_gap
                best_group = group

        # 5. Add the line to the best group or create a new group.
        if best_group is not None:

            best_group["line_regions"].append(region)
            best_group["line_count"] += 1

            bbox = best_group["bbox"]

            bbox["x0"] = min(bbox["x0"], current["x0"])
            bbox["y0"] = min(bbox["y0"], current["y0"])
            bbox["x1"] = max(bbox["x1"], current["x1"])
            bbox["y1"] = max(bbox["y1"], current["y1"])

        else:

            groups.append({
                "bbox": dict(current),
                "line_count": 1,
                "line_regions": [region]
            })

    # 6. Add final group dimensions.
    for index, group in enumerate(groups, start=1):

        bbox = group["bbox"]

        group["region_id"] = index
        group["width"] = bbox["x1"] - bbox["x0"]
        group["height"] = bbox["y1"] - bbox["y0"]

    # 7. Sort final groups.
    groups.sort(
        key=lambda g: (
            g["bbox"]["y0"],
            g["bbox"]["x0"]
        )
    )

    return groups

def classify_regions(regions, image_width, image_height):
    """
    Classifies visual regions without deleting any region.

    Every detected region is preserved in all_regions.
    Classification is heuristic and does not guarantee
    that the region contains only one type of content.
    """

    all_regions = []

    categories = {
        "page_container_candidates": [],
        "text_line_candidates": [],
        "multiline_text_candidates": [],
        "large_visual_or_mixed_candidates": [],
        "small_fragment_candidates": [],
        "uncertain_candidates": []
    }

    page_area = image_width * image_height

    for original_region in regions:

        # Copy the region so the original detection result
        # is not modified.
        region = dict(original_region)

        bbox = region["bbox"]

        width = region["width"]
        height = region["height"]
        area = region["area"]

        if width <= 0 or height <= 0:
            category = "uncertain_candidates"

        else:

            aspect_ratio = width / height
            area_ratio = area / page_area if page_area > 0 else 0

            # Large regions covering most of the page
            # may be containers or page-level components.
            if area_ratio > 0.20:

                category = "page_container_candidates"

            # Very small components are preserved because
            # they may be punctuation, symbols or small text.
            elif area < 40:

                category = "small_fragment_candidates"

            # Short and relatively thin regions are
            # possible individual text lines.
            elif (
                height <= image_height * 0.06
                and aspect_ratio >= 1.2
            ):

                category = "text_line_candidates"

            # Taller regions may contain multiple text lines,
            # notices, captions, labels or mixed content.
            elif (
                height > image_height * 0.06
                and aspect_ratio >= 1.0
            ):

                category = "multiline_text_candidates"

            # Large regions may contain photographs,
            # illustrations, mixed text and images, etc.
            elif area_ratio > 0.01:

                category = "large_visual_or_mixed_candidates"

            else:

                category = "uncertain_candidates"

        # Attach classification metadata.
        region["category"] = category
        region["classification_method"] = "geometric_heuristic"
        region["classification_confidence"] = "unverified"

        # Preserve the region in the master collection.
        all_regions.append(region)

        # Also add it to its category collection.
        categories[category].append(region)

    return {
        "all_regions": all_regions,
        "categories": categories,
        "total_detected": len(regions),
        "total_preserved": len(all_regions),
        "classification_status": "heuristic_not_semantically_verified"
    }



def detect_region_relationships(
    regions,
    containment_threshold=0.95
):
    """
    Detect geometric parent-child relationships.

    Features:
    1. Preserves every input region.
    2. Supports dictionary and list bounding boxes.
    3. Handles missing or invalid bounding boxes.
    4. Does not crash when geometry is unavailable.
    5. Selects the smallest valid containing region
       as the direct parent.
    6. Does not delete, merge, or modify input regions.

    Regions without valid geometry remain in the output,
    but are excluded from geometric relationship checks.
    """

    if not isinstance(regions, list):
        raise TypeError("regions must be a list")

    if not 0 < containment_threshold <= 1:
        raise ValueError(
            "containment_threshold must be between 0 and 1"
        )

    # --------------------------------------------------------
    # HELPER: EXTRACT REGION ID
    # --------------------------------------------------------

    def get_id(region, index):

        for key in (
            "region_id",
            "component_id",
            "relationship_id"
        ):
            value = region.get(key)

            if value is not None:
                return value

        return index

    # --------------------------------------------------------
    # HELPER: NORMALIZE BBOX
    # --------------------------------------------------------

def normalize_bbox(bbox):
    """
    Accept either:
    [x0, y0, x1, y1]
    or:
    {"x0": ..., "y0": ..., "x1": ..., "y1": ...}
    """
    if isinstance(bbox, dict):
        values = [
            bbox.get("x0"),
            bbox.get("y0"),
            bbox.get("x1"),
            bbox.get("y1")
        ]
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        values = list(bbox)
    else:
        raise ValueError("Invalid bounding box format.")

    try:
        x0, y0, x1, y1 = map(float, values)
    except (TypeError, ValueError):
        raise ValueError("Bounding box contains invalid coordinates.")

    return x0, y0, x1, y1


def crop_region(image, bbox, padding=3):
    image_width, image_height = image.size

    x0, y0, x1, y1 = normalize_bbox(bbox)

    x0 = max(0, int(x0) - padding)
    y0 = max(0, int(y0) - padding)
    x1 = min(image_width, int(x1) + padding)
    y1 = min(image_height, int(y1) + padding)

    if x1 <= x0 or y1 <= y0:
        raise ValueError("Invalid region bounding box.")

    return image.crop((x0, y0, x1, y1)), (x0, y0)

    # --------------------------------------------------------
    # HELPER: AREA
    # --------------------------------------------------------

    def calculate_area(bbox):

        width = bbox["x1"] - bbox["x0"]
        height = bbox["y1"] - bbox["y0"]

        return width * height

    # --------------------------------------------------------
    # HELPER: INTERSECTION AREA
    # --------------------------------------------------------

    def calculate_intersection(bbox_a, bbox_b):

        x0 = max(bbox_a["x0"], bbox_b["x0"])
        y0 = max(bbox_a["y0"], bbox_b["y0"])

        x1 = min(bbox_a["x1"], bbox_b["x1"])
        y1 = min(bbox_a["y1"], bbox_b["y1"])

        if x1 <= x0 or y1 <= y0:
            return 0.0

        return (x1 - x0) * (y1 - y0)

    # --------------------------------------------------------
    # STEP 1: COPY AND NORMALIZE ALL REGIONS
    # --------------------------------------------------------

    relationship_regions = []

    for index, region in enumerate(regions):

        if not isinstance(region, dict):
            raise TypeError(
                f"Region at index {index} must be a dictionary"
            )

        copied = dict(region)

        region_id = get_id(region, index)

        bbox = normalize_bbox(region)

        copied["relationship_id"] = region_id

        copied["parent_region_id"] = None

        copied["child_region_ids"] = []

        copied["overlapping_region_ids"] = []

        copied["geometry_available"] = bbox is not None

        if bbox is not None:
            copied["bbox"] = bbox

        relationship_regions.append(copied)

    # --------------------------------------------------------
    # STEP 2: SELECT REGIONS WITH VALID GEOMETRY
    # --------------------------------------------------------

    valid_regions = [
        region
        for region in relationship_regions
        if region["geometry_available"]
    ]

    # --------------------------------------------------------
    # STEP 3: FIND CONTAINMENT RELATIONSHIPS
    # --------------------------------------------------------

    parent_candidates = {
        region["relationship_id"]: []
        for region in relationship_regions
    }

    for region_a in valid_regions:

        bbox_a = region_a["bbox"]

        area_a = calculate_area(bbox_a)

        id_a = region_a["relationship_id"]

        for region_b in valid_regions:

            id_b = region_b["relationship_id"]

            if id_a == id_b:
                continue

            bbox_b = region_b["bbox"]

            area_b = calculate_area(bbox_b)

            # A parent must be larger than its child.
            if area_a <= area_b:
                continue

            intersection = calculate_intersection(
                bbox_a,
                bbox_b
            )

            if area_b <= 0:
                continue

            child_coverage = intersection / area_b

            if child_coverage >= containment_threshold:

                parent_candidates[id_b].append({
                    "parent_id": id_a,
                    "parent_area": area_a,
                    "containment_ratio": child_coverage
                })

    # --------------------------------------------------------
    # STEP 4: SELECT THE SMALLEST DIRECT PARENT
    # --------------------------------------------------------

    region_lookup = {
        region["relationship_id"]: region
        for region in relationship_regions
    }

    for child_id, candidates in parent_candidates.items():

        if not candidates:
            continue

        # The smallest containing region is selected
        # as the direct parent.
        candidates.sort(
            key=lambda candidate: candidate["parent_area"]
        )

        selected_parent = candidates[0]["parent_id"]

        child_region = region_lookup[child_id]

        child_region["parent_region_id"] = selected_parent

        parent_region = region_lookup[selected_parent]

        if child_id not in parent_region["child_region_ids"]:

            parent_region["child_region_ids"].append(
                child_id
            )

    # --------------------------------------------------------
    # STEP 5: DETECT PARTIAL OVERLAPS
    # --------------------------------------------------------

    for index_a in range(len(valid_regions)):

        region_a = valid_regions[index_a]

        bbox_a = region_a["bbox"]

        id_a = region_a["relationship_id"]

        for index_b in range(index_a + 1, len(valid_regions)):

            region_b = valid_regions[index_b]

            bbox_b = region_b["bbox"]

            id_b = region_b["relationship_id"]

            intersection = calculate_intersection(
                bbox_a,
                bbox_b
            )

            if intersection <= 0:
                continue

            # Containment is already represented through
            # parent-child relationships.
            area_a = calculate_area(bbox_a)
            area_b = calculate_area(bbox_b)

            smaller_area = min(area_a, area_b)

            if smaller_area <= 0:
                continue

            containment_ratio = (
                intersection / smaller_area
            )

            if containment_ratio >= containment_threshold:
                continue

            region_a["overlapping_region_ids"].append(id_b)

            region_b["overlapping_region_ids"].append(id_a)

    # --------------------------------------------------------
    # STEP 6: SORT RELATIONSHIP LISTS
    # --------------------------------------------------------

    for region in relationship_regions:

        region["child_region_ids"].sort(
            key=str
        )

        region["overlapping_region_ids"].sort(
            key=str
        )

    # --------------------------------------------------------
    # STEP 7: SUMMARY
    # --------------------------------------------------------

    total_regions = len(relationship_regions)

    valid_geometry_count = len(valid_regions)

    invalid_geometry_count = (
        total_regions - valid_geometry_count
    )

    parent_count = sum(
        1
        for region in relationship_regions
        if region["child_region_ids"]
    )

    child_count = sum(
        1
        for region in relationship_regions
        if region["parent_region_id"] is not None
    )

    return {
        "total_regions": total_regions,
        "valid_geometry_regions": valid_geometry_count,
        "invalid_geometry_regions": invalid_geometry_count,
        "parent_regions": parent_count,
        "child_regions": child_count,
        "regions": relationship_regions,
        "preservation_validated": (
            len(relationship_regions) == len(regions)
        ),
        "relationship_status": (
            "geometric_heuristic_with_missing_geometry_preserved"
        )
    }


def measure_region_overlaps(
    regions,
    near_identical_threshold=0.90,
    containment_threshold=0.95
):
    """
    Measure geometric overlap between every pair of regions.

    Calculates:
    - Intersection area
    - Coverage percentage of Region A
    - Coverage percentage of Region B
    - Intersection over Union (IoU)
    - Geometric relationship type

    Does not delete, modify, or merge original regions.
    """

    # Validate thresholds.
    if not 0 < near_identical_threshold <= 1:
        raise ValueError(
            "near_identical_threshold must be between 0 and 1"
        )

    if not 0 < containment_threshold <= 1:
        raise ValueError(
            "containment_threshold must be between 0 and 1"
        )

    if containment_threshold < near_identical_threshold:
        raise ValueError(
            "containment_threshold must be greater than "
            "or equal to near_identical_threshold"
        )

    relationships = []

    # Compare every region with every other region.
    for i in range(len(regions)):

        first = regions[i]
        a = first["bbox"]

        ax0 = a["x0"]
        ay0 = a["y0"]
        ax1 = a["x1"]
        ay1 = a["y1"]

        area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)

        if area_a == 0:
            continue

        for j in range(i + 1, len(regions)):

            second = regions[j]
            b = second["bbox"]

            bx0 = b["x0"]
            by0 = b["y0"]
            bx1 = b["x1"]
            by1 = b["y1"]

            area_b = max(0, bx1 - bx0) * max(0, by1 - by0)

            if area_b == 0:
                continue

            # Calculate intersection rectangle.
            intersection_width = max(
                0,
                min(ax1, bx1) - max(ax0, bx0)
            )

            intersection_height = max(
                0,
                min(ay1, by1) - max(ay0, by0)
            )

            intersection_area = (
                intersection_width * intersection_height
            )

            # Skip pairs with no positive-area overlap.
            if intersection_area == 0:
                continue

            # Calculate union area.
            union_area = area_a + area_b - intersection_area

            # Calculate coverage percentages.
            coverage_a = intersection_area / area_a
            coverage_b = intersection_area / area_b

            # Calculate IoU.
            iou = (
                intersection_area / union_area
                if union_area > 0
                else 0
            )

            # Classify geometric relationship.
            if (
                coverage_a >= near_identical_threshold
                and coverage_b >= near_identical_threshold
            ):
                relationship_type = "near_identical"

            elif coverage_a >= containment_threshold:
                relationship_type = "second_contains_first"

            elif coverage_b >= containment_threshold:
                relationship_type = "first_contains_second"

            elif (
                coverage_a >= near_identical_threshold
                or coverage_b >= near_identical_threshold
            ):
                relationship_type = "near_containment"

            else:
                relationship_type = "partial_overlap"

            # Get stable region identifiers.
            first_id = (
                first.get("relationship_id")
                or first.get("region_id")
                or first.get("component_id")
                or i + 1
            )

            second_id = (
                second.get("relationship_id")
                or second.get("region_id")
                or second.get("component_id")
                or j + 1
            )

            relationships.append({

                "region_a_id": first_id,

                "region_b_id": second_id,

                "intersection_area": intersection_area,

                "area_a": area_a,

                "area_b": area_b,

                "coverage_a_percent": round(
                    coverage_a * 100, 4
                ),

                "coverage_b_percent": round(
                    coverage_b * 100, 4
                ),

                "iou_percent": round(
                    iou * 100, 4
                ),

                "relationship_type": relationship_type

            })

    return {

        "total_regions": len(regions),

        "total_overlapping_pairs": len(relationships),

        "relationships": relationships,

        "measurement_status": "geometric_measurement"

    }
