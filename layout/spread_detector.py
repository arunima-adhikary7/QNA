
import numpy as np

from layout.layout_detector import analyze_page_image


def find_continuous_regions(mask):
    regions = []
    start = None

    for index, value in enumerate(mask):

        if value and start is None:
            start = index

        elif not value and start is not None:
            regions.append((start, index - 1))
            start = None

    if start is not None:
        regions.append((start, len(mask) - 1))

    return regions


def detect_gutter_candidates(image_path):

    result = analyze_page_image(image_path)

    projection = np.asarray(
        result["vertical_projection"],
        dtype=float
    )

    width = result["image_width"]
    height = result["image_height"]

    density = projection / height

    window_size = max(3, round(width * 0.005))

    if window_size % 2 == 0:
        window_size += 1

    kernel = np.ones(window_size) / window_size

    smoothed_density = np.convolve(
        density,
        kernel,
        mode="same"
    )

    low_density_threshold = 0.015

    low_density_mask = (
        smoothed_density < low_density_threshold
    )

    regions = find_continuous_regions(
        low_density_mask
    )

    candidates = []

    central_start = round(width * 0.20)
    central_end = round(width * 0.80)

    minimum_gap_width = round(width * 0.015)

    for start, end in regions:

        gap_width = end - start + 1

        if start < central_start or end > central_end:
            continue

        if gap_width < minimum_gap_width:
            continue

        left_start = max(
            0, start - round(width * 0.25)
        )

        right_end = min(
            width, end + 1 + round(width * 0.25)
        )

        left_density = density[left_start:start]
        right_density = density[end + 1:right_end]

        if len(left_density) == 0 or len(right_density) == 0:
            continue

        left_content_ratio = float(
            np.mean(left_density > 0.01)
        )

        right_content_ratio = float(
            np.mean(right_density > 0.01)
        )

        if left_content_ratio < 0.15:
            continue

        if right_content_ratio < 0.15:
            continue

        candidates.append({
            "start_x": int(start),
            "end_x": int(end),
            "width_pixels": int(gap_width),
            "width_ratio": round(gap_width / width, 4),
            "left_content_ratio": round(left_content_ratio, 4),
            "right_content_ratio": round(right_content_ratio, 4)
        })

    return {
        "image_path": result["image_path"],
        "image_width": width,
        "image_height": height,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "classification": "needs_further_layout_analysis"
    }




def analyze_gutter_sides(image_path, candidate):
    """
    Analyze the content distribution on the left and right
    sides of a possible gutter.

    This function collects evidence only.
    It does not decide whether the page is a spread.
    """

    result = analyze_page_image(image_path)

    projection = np.asarray(
        result["vertical_projection"],
        dtype=float
    )

    width = result["image_width"]
    height = result["image_height"]

    start_x = candidate["start_x"]
    end_x = candidate["end_x"]

    # Divide the image around the candidate gutter.
    left_projection = projection[:start_x]
    right_projection = projection[end_x + 1:]

    def calculate_side_statistics(side_projection):
        if len(side_projection) == 0:
            return {
                "content_columns": 0,
                "content_ratio": 0.0,
                "first_content_x": None,
                "last_content_x": None
            }

        # A column is considered occupied if it contains
        # foreground pixels.
        occupied = side_projection > 0

        occupied_indices = np.where(occupied)[0]

        if len(occupied_indices) == 0:
            return {
                "content_columns": 0,
                "content_ratio": 0.0,
                "first_content_x": None,
                "last_content_x": None
            }

        return {
            "content_columns": int(len(occupied_indices)),
            "content_ratio": round(
                float(np.mean(occupied)), 4
            ),
            "first_content_x": int(occupied_indices[0]),
            "last_content_x": int(occupied_indices[-1])
        }

    left_stats = calculate_side_statistics(left_projection)
    right_stats = calculate_side_statistics(right_projection)

    return {
        "image_width": width,
        "image_height": height,
        "gutter": {
            "start_x": start_x,
            "end_x": end_x
        },
        "left_side": left_stats,
        "right_side": right_stats,
        "status": "evidence_collected_not_classified"
    }






def analyze_gutter_continuity(image_path, candidate, number_of_bands=10):
    """
    Check whether a candidate gutter remains empty
    across horizontal sections of the page.
    """

    result = analyze_page_image(image_path)

    projection = np.asarray(
        result["vertical_projection"],
        dtype=float
    )

    height = result["image_height"]
    start_x = candidate["start_x"]
    end_x = candidate["end_x"]

    # The vertical projection tells us the total content
    # in each column, so we need the original binary image
    # to examine individual horizontal bands.
    import cv2

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Unable to load image.")

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    band_height = height // number_of_bands
    band_results = []

    for band_index in range(number_of_bands):

        y_start = band_index * band_height

        if band_index == number_of_bands - 1:
            y_end = height
        else:
            y_end = (band_index + 1) * band_height

        gutter_region = binary[
            y_start:y_end,
            start_x:end_x + 1
        ]

        total_pixels = gutter_region.size

        if total_pixels == 0:
            foreground_ratio = 0.0
        else:
            foreground_ratio = (
                np.count_nonzero(gutter_region) / total_pixels
            )

        band_results.append({
            "band": band_index + 1,
            "y_start": y_start,
            "y_end": y_end,
            "foreground_ratio": round(
                float(foreground_ratio), 5
            )
        })

    return {
        "number_of_bands": number_of_bands,
        "gutter": {
            "start_x": start_x,
            "end_x": end_x
        },
        "band_analysis": band_results,
        "status": "continuity_evidence_collected"
    }




def analyze_side_boundaries(image_path, candidate):
    """
    Calculate content boundaries independently for the
    left and right sides of a possible gutter.

    Coordinates are returned in both local and original
    physical-page coordinate systems.
    """

    import cv2

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Unable to load image.")

    height, width = image.shape

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    gutter_start = candidate["start_x"]
    gutter_end = candidate["end_x"]

    def calculate_boundaries(region, global_x_offset):

        if region.size == 0:
            return {"status": "empty_region"}

        # Find rows and columns containing foreground pixels.
        occupied_rows = np.where(
            np.any(region > 0, axis=1)
        )[0]

        occupied_columns = np.where(
            np.any(region > 0, axis=0)
        )[0]

        if len(occupied_rows) == 0 or len(occupied_columns) == 0:
            return {"status": "no_content_detected"}

        top = int(occupied_rows[0])
        bottom = int(occupied_rows[-1]) + 1

        left = int(occupied_columns[0])
        right = int(occupied_columns[-1]) + 1

        return {
            "status": "content_detected",

            "local_boundaries": {
                "left": left,
                "right": right,
                "top": top,
                "bottom": bottom
            },

            "physical_page_boundaries": {
                "left": left + global_x_offset,
                "right": right + global_x_offset,
                "top": top,
                "bottom": bottom
            },

            "whitespace": {
                "top": top,
                "bottom": height - bottom
            }
        }

    # Extract left and right regions without the gutter.
    left_region = binary[:, :gutter_start]

    right_region = binary[:, gutter_end + 1:]

    return {
        "image_width": width,
        "image_height": height,

        "gutter": {
            "start_x": gutter_start,
            "end_x": gutter_end
        },

        "left_side": calculate_boundaries(
            left_region, 0
        ),

        "right_side": calculate_boundaries(
            right_region, gutter_end + 1
        ),

        "status": "boundaries_measured_not_classified"
    }




def split_regions_by_gutter(regions, gutter):
    """
    Assign regions to left or right side of a detected gutter.

    Regions crossing the gutter are kept separately for review.
    """

    left_regions = []
    right_regions = []
    crossing_regions = []

    gutter_start = gutter["start_x"]
    gutter_end = gutter["end_x"]

    for region in regions:

        bbox = region["bbox"]

        x0 = bbox["x0"]
        x1 = bbox["x1"]

        if x1 <= gutter_start:
            left_regions.append(region)

        elif x0 >= gutter_end:
            right_regions.append(region)

        else:
            crossing_regions.append(region)

    # Reading order within each side.
    left_regions.sort(
        key=lambda r: (
            r["bbox"]["y0"],
            r["bbox"]["x0"]
        )
    )

    right_regions.sort(
        key=lambda r: (
            r["bbox"]["y0"],
            r["bbox"]["x0"]
        )
    )

    return {
        "left": left_regions,
        "right": right_regions,
        "crossing": crossing_regions
    }




def arrange_spread_reading_order(left_groups, right_groups):

    ordered = []

    # Sort left side from top to bottom.
    left_sorted = sorted(
        left_groups,
        key=lambda g: g["bbox"]["y0"]
    )

    # Sort right side from top to bottom.
    right_sorted = sorted(
        right_groups,
        key=lambda g: g["bbox"]["y0"]
    )

    # Add all left groups first.
    for group in left_sorted:
        ordered.append({
            **group,
            "logical_page": "left"
        })

    # Then add all right groups.
    for group in right_sorted:
        ordered.append({
            **group,
            "logical_page": "right"
        })

    # Assign numbering only after arranging both sides.
    for number, group in enumerate(ordered, start=1):
        group["reading_order"] = number

    return ordered
