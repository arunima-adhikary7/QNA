
import re
from difflib import SequenceMatcher


# ============================================================
# 1. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """
    Normalize OCR text before comparing it.

    - Convert to lowercase.
    - Remove punctuation.
    - Normalize whitespace.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Keep letters and numbers from all languages.
    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# 2. TEXT STATISTICS
# ============================================================

def get_text_statistics(text):
    """
    Calculate basic statistics about OCR text.
    """

    normalized = normalize_text(text)
    words = normalized.split()

    return {
        "character_count": len(normalized),
        "word_count": len(words),
        "unique_word_count": len(set(words))
    }


# ============================================================
# 3. TEXT CONTAINMENT
# ============================================================

def calculate_text_containment(
    text_a,
    text_b,
    minimum_characters=12,
    minimum_words=2
):
    """
    Detect meaningful text containment.

    A single common word must not be treated
    as a duplicate.
    """

    normalized_a = normalize_text(text_a)
    normalized_b = normalize_text(text_b)

    if not normalized_a or not normalized_b:
        return "no_text_containment"

    if normalized_a == normalized_b:
        return "equal_text"

    if len(normalized_a) >= len(normalized_b):

        shorter = normalized_b
        longer = normalized_a

        relationship = "first_contains_second"

    else:

        shorter = normalized_a
        longer = normalized_b

        relationship = "second_contains_first"

    shorter_words = shorter.split()

    if (
        len(shorter) >= minimum_characters
        and len(shorter_words) >= minimum_words
        and shorter in longer
    ):
        return relationship

    return "no_text_containment"


# ============================================================
# 4. GET OCR TEXT
# ============================================================

def get_region_text(region):
    """
    Support region records containing OCR text.
    """

    if isinstance(region.get("ocr_text"), str):
        return region["ocr_text"]

    if isinstance(region.get("text"), str):
        return region["text"]

    return ""


# ============================================================
# 5. GET REGION ID
# ============================================================

def get_region_id(region, index):
    """
    Return a stable region identifier.
    """

    return (
        region.get("relationship_id")
        or region.get("region_id")
        or region.get("component_id")
        or index + 1
    )


# ============================================================
# 6. GET BOUNDING BOX
# ============================================================

def get_region_bbox(region):
    """
    Support dictionary and list bounding-box formats.

    Dictionary:
        {"x0": 10, "y0": 20, "x1": 100, "y1": 200}

    List:
        [10, 20, 100, 200]
    """

    bbox = region.get("original_bbox") or region.get("bbox")

    if isinstance(bbox, dict):

        required_keys = ("x0", "y0", "x1", "y1")

        if not all(key in bbox for key in required_keys):
            return None

        return (
            bbox["x0"],
            bbox["y0"],
            bbox["x1"],
            bbox["y1"]
        )

    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return tuple(bbox)

    return None


# ============================================================
# 7. BOUNDING BOX RELATIONSHIP
# ============================================================

def measure_bbox_relationship(region_a, region_b):
    """
    Measure geometric overlap between two regions.

    Calculates:
    - Intersection over smaller region.
    - Intersection over Union (IoU).
    """

    a = get_region_bbox(region_a)
    b = get_region_bbox(region_b)

    if a is None or b is None:

        return {
            "geometry_available": False,
            "intersection_over_smaller": 0.0,
            "iou": 0.0,
            "relationship": "unknown"
        }

    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)

    if area_a == 0 or area_b == 0:

        return {
            "geometry_available": True,
            "intersection_over_smaller": 0.0,
            "iou": 0.0,
            "relationship": "invalid_bbox"
        }

    intersection_width = max(
        0,
        min(ax1, bx1) - max(ax0, bx0)
    )

    intersection_height = max(
        0,
        min(ay1, by1) - max(ay0, by0)
    )

    intersection = intersection_width * intersection_height

    union = area_a + area_b - intersection

    smaller_area = min(area_a, area_b)

    overlap_ratio = intersection / smaller_area

    iou = intersection / union if union > 0 else 0.0

    if overlap_ratio >= 0.95:

        relationship = "geometrically_contained_or_identical"

    elif intersection > 0:

        relationship = "partial_overlap"

    else:

        relationship = "no_overlap"

    return {
        "geometry_available": True,
        "intersection_over_smaller": round(overlap_ratio, 4),
        "iou": round(iou, 4),
        "relationship": relationship
    }


# ============================================================
# 8. TEXT SIMILARITY
# ============================================================

def calculate_text_similarity(text_a, text_b):
    """
    Calculate similarity between two normalized strings.

    Returns a value between 0 and 1.
    """

    normalized_a = normalize_text(text_a)
    normalized_b = normalize_text(text_b)

    if not normalized_a or not normalized_b:
        return 0.0

    return SequenceMatcher(
        None,
        normalized_a,
        normalized_b
    ).ratio()


# ============================================================
# 9. TEXT COVERAGE USING LCS
# ============================================================

def calculate_text_coverage(text_a, text_b):
    """
    Calculate the proportion of tokens in the shorter
    text that appear in the longer text in the same order.

    Uses Longest Common Subsequence (LCS).

    This is diagnostic evidence, not proof of duplication.
    """

    words_a = normalize_text(text_a).split()
    words_b = normalize_text(text_b).split()

    if not words_a or not words_b:
        return 0.0

    shorter, longer = (
        (words_a, words_b)
        if len(words_a) <= len(words_b)
        else (words_b, words_a)
    )

    previous = [0] * (len(longer) + 1)

    for word in shorter:

        current = [0] * (len(longer) + 1)

        for j, other_word in enumerate(longer, start=1):

            if word == other_word:

                current[j] = previous[j - 1] + 1

            else:

                current[j] = max(
                    previous[j],
                    current[j - 1]
                )

        previous = current

    return round(
        previous[-1] / len(shorter),
        4
    )


# ============================================================
# 10. DUPLICATE OCR DETECTION
# ============================================================

def detect_duplicate_ocr(
    regions,
    similarity_threshold=0.85,
    containment_overlap_threshold=0.95,
    duplicate_iou_threshold=0.80
):
    """
    Compare OCR regions using:

    1. Exact text matching.
    2. Text containment.
    3. Text similarity.
    4. Text coverage using LCS.
    5. Bounding-box overlap.
    6. Text statistics.

    The function does not delete or modify OCR records.
    """

    if not 0 < similarity_threshold <= 1:
        raise ValueError(
            "similarity_threshold must be between 0 and 1"
        )

    if not 0 < containment_overlap_threshold <= 1:
        raise ValueError(
            "containment_overlap_threshold must be between 0 and 1"
        )

    if not 0 < duplicate_iou_threshold <= 1:
        raise ValueError(
            "duplicate_iou_threshold must be between 0 and 1"
        )

    comparisons = []

    # Compare every pair of regions.
    for i in range(len(regions)):

        first = regions[i]

        text_a = get_region_text(first)

        for j in range(i + 1, len(regions)):

            second = regions[j]

            text_b = get_region_text(second)

            # Skip regions without usable OCR text.
            if not text_a.strip() or not text_b.strip():
                continue

            # ------------------------------------------------
            # Step 1: Normalize text.
            # ------------------------------------------------

            normalized_a = normalize_text(text_a)
            normalized_b = normalize_text(text_b)

            if not normalized_a or not normalized_b:
                continue

            # ------------------------------------------------
            # Step 2: Calculate text evidence.
            # ------------------------------------------------

            similarity = calculate_text_similarity(
                text_a,
                text_b
            )

            containment = calculate_text_containment(
                text_a,
                text_b
            )

            text_coverage = calculate_text_coverage(
                text_a,
                text_b
            )

            # NEW: Calculate statistics for both regions.
            text_statistics_a = get_text_statistics(text_a)

            text_statistics_b = get_text_statistics(text_b)

            # ------------------------------------------------
            # Step 3: Calculate geometry evidence.
            # ------------------------------------------------

            geometry = measure_bbox_relationship(
                first,
                second
            )

            overlap = geometry["intersection_over_smaller"]

            iou = geometry["iou"]

            geometry_available = geometry["geometry_available"]

            # ------------------------------------------------
            # Step 4: Classify text relationship.
            # ------------------------------------------------

            if normalized_a == normalized_b:

                duplicate_type = "exact_text_match"

            elif containment in (
                "first_contains_second",
                "second_contains_first"
            ):

                duplicate_type = "text_containment"

            elif similarity >= similarity_threshold:

                duplicate_type = "near_duplicate"

            else:

                # No meaningful text relationship found.
                continue

            # ------------------------------------------------
            # Step 5: Combine text and geometry evidence.
            # ------------------------------------------------

            if not geometry_available:

                decision = "needs_geometry_review"

            elif duplicate_type == "exact_text_match":

                if iou >= duplicate_iou_threshold:

                    decision = "strong_duplicate_candidate"

                elif overlap >= containment_overlap_threshold:

                    decision = "nested_region_review"

                else:

                    decision = "repeated_text_different_location"

            elif duplicate_type == "text_containment":

                if iou >= duplicate_iou_threshold:

                    decision = "possible_duplicate_review"

                elif overlap >= containment_overlap_threshold:

                    decision = "parent_child_text_candidate"

                else:

                    decision = "text_containment_different_geometry"

            elif duplicate_type == "near_duplicate":

                if iou >= duplicate_iou_threshold:

                    decision = "possible_duplicate_review"

                else:

                    decision = "similar_text_different_geometry"

            else:

                decision = "manual_review"

            # ------------------------------------------------
            # Step 6: Store comparison results.
            # ------------------------------------------------

            comparisons.append({

                "region_a_id": get_region_id(first, i),

                "region_b_id": get_region_id(second, j),

                "similarity": round(similarity, 4),

                "containment": containment,

                "text_coverage": text_coverage,

                # NEW: Include both text statistics.
                "text_statistics_a": text_statistics_a,

                "text_statistics_b": text_statistics_b,

                "duplicate_type": duplicate_type,

                "geometry": geometry,

                "decision": decision,

                "text_a": text_a,

                "text_b": text_b

            })

    # ========================================================
    # 11. SUMMARY COUNTS
    # ========================================================

    decision_counts = {}

    for item in comparisons:

        decision = item["decision"]

        decision_counts[decision] = (
            decision_counts.get(decision, 0) + 1
        )

    return {

        "total_regions": len(regions),

        "total_comparisons": len(comparisons),

        "decision_counts": decision_counts,

        "strong_duplicate_candidates": decision_counts.get(
            "strong_duplicate_candidate",
            0
        ),

        "parent_child_candidates": decision_counts.get(
            "parent_child_text_candidate",
            0
        ),

        "comparisons": comparisons,

        "detection_status": "combined_text_geometry_analysis"

    }
