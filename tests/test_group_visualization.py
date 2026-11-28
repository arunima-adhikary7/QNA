
from pathlib import Path
import cv2

from layout.region_detector import (
    detect_content_regions,
    classify_regions,
    group_text_lines
)

from layout.spread_detector import (
    arrange_spread_reading_order,
    detect_gutter_candidates,
    split_regions_by_gutter
)


def print_region(region, index):
    bbox = region["bbox"]

    print(
        f"\nRegion {index}: "
        f"Category={region.get('category', 'unknown')} | "
        f"X={bbox['x0']}-{bbox['x1']} | "
        f"Y={bbox['y0']}-{bbox['y1']} | "
        f"W={region['width']} | "
        f"H={region['height']} | "
        f"Area={region['area']}"
    )


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    # --------------------------------------------------
    # STEP 1: Detect all visual regions.
    # --------------------------------------------------

    result = detect_content_regions(image_path)

    # --------------------------------------------------
    # STEP 2: Classify regions without deleting any.
    # --------------------------------------------------

    classification_result = classify_regions(
        result["regions"],
        result["image_width"],
        result["image_height"]
    )

    all_regions = classification_result["all_regions"]
    categories = classification_result["categories"]

    print("\n========== REGION PRESERVATION ==========")

    print(
        "Detected regions:",
        classification_result["total_detected"]
    )

    print(
        "Preserved regions:",
        classification_result["total_preserved"]
    )

    if (
        classification_result["total_detected"]
        != classification_result["total_preserved"]
    ):
        raise ValueError("Some detected regions were not preserved!")

    # --------------------------------------------------
    # STEP 3: Print category counts.
    # --------------------------------------------------

    print("\n========== CATEGORY COUNTS ==========")

    for category, category_regions in categories.items():

        print(
            category,
            ":",
            len(category_regions)
        )

    # --------------------------------------------------
    # STEP 4: Print all detected and classified regions.
    # --------------------------------------------------

    print("\n========== ALL PRESERVED REGIONS ==========")

    for index, region in enumerate(all_regions, start=1):
        print_region(region, index)

    # --------------------------------------------------
    # STEP 5: Get text-line candidates.
    # Only these are used for line grouping.
    # --------------------------------------------------

    text_line_regions = categories["text_line_candidates"]

    multiline_regions = categories["multiline_text_candidates"]

    print("\n========== TEXT-LINE CANDIDATES ==========")

    print("Text-line candidates:", len(text_line_regions))

    # --------------------------------------------------
    # STEP 6: Print multiline text candidates.
    # These are preserved separately.
    # --------------------------------------------------

    print("\n========== MULTILINE TEXT CANDIDATES ==========")

    for index, region in enumerate(multiline_regions, start=1):
        print_region(region, index)

    # --------------------------------------------------
    # STEP 7: Detect gutter candidates.
    # --------------------------------------------------

    gutter_result = detect_gutter_candidates(image_path)

    if not gutter_result["candidates"]:
        raise ValueError("No gutter candidate found")

    gutter = max(
        gutter_result["candidates"],
        key=lambda item: item["width_pixels"]
    )

    print("\n========== GUTTER DETECTION ==========")
    print("Detected gutter:", gutter)

    # --------------------------------------------------
    # STEP 8: Separate text-line candidates by gutter.
    # Other categories remain preserved separately.
    # --------------------------------------------------

    sides = split_regions_by_gutter(
        text_line_regions,
        gutter
    )

    print("\n========== SIDE SEPARATION ==========")

    print("Left-side lines:", len(sides["left"]))
    print("Right-side lines:", len(sides["right"]))
    print("Crossing lines:", len(sides["crossing"]))

    # --------------------------------------------------
    # STEP 9: Group left-side text lines.
    # --------------------------------------------------

    left_groups = group_text_lines(
        sides["left"],
        result["image_width"],
        result["image_height"]
    )

    # --------------------------------------------------
    # STEP 10: Group right-side text lines.
    # --------------------------------------------------

    right_groups = group_text_lines(
        sides["right"],
        result["image_width"],
        result["image_height"]
    )

    # --------------------------------------------------
    # STEP 11: Arrange reading order.
    # --------------------------------------------------

    groups = arrange_spread_reading_order(
        left_groups,
        right_groups
    )

    print("\n========== GROUPING STATISTICS ==========")

    print("Left groups:", len(left_groups))
    print("Right groups:", len(right_groups))

    grouped_line_count = sum(
        group["line_count"]
        for group in left_groups + right_groups
    )

    print("Grouped lines:", grouped_line_count)
    print("Crossing lines retained:", len(sides["crossing"]))

    # --------------------------------------------------
    # STEP 12: Print reading order.
    # --------------------------------------------------

    print("\n========== READING ORDER ==========")

    for group in groups:

        bbox = group["bbox"]

        print(
            f"\nOrder: {group['reading_order']}"
            f"\nSide: {group['logical_page']}"
            f"\nX: {bbox['x0']} to {bbox['x1']}"
            f"\nY: {bbox['y0']} to {bbox['y1']}"
            f"\nLines: {group['line_count']}"
        )

    # --------------------------------------------------
    # STEP 13: Load original image.
    # --------------------------------------------------

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image")

    # --------------------------------------------------
    # STEP 14: Draw grouped text lines.
    # Green = left side.
    # Blue = right side.
    # --------------------------------------------------

    for group in groups:

        index = group["reading_order"]
        bbox = group["bbox"]

        x0 = bbox["x0"]
        y0 = bbox["y0"]
        x1 = bbox["x1"]
        y1 = bbox["y1"]

        if group["logical_page"] == "left":
            box_color = (0, 255, 0)
        else:
            box_color = (255, 0, 0)

        cv2.rectangle(
            image,
            (x0, y0),
            (x1, y1),
            box_color,
            2
        )

        cv2.putText(
            image,
            f"{index}-{group['logical_page'][0].upper()}",
            (x0, max(15, y0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    # --------------------------------------------------
    # STEP 15: Draw preserved non-line regions.
    #
    # Yellow = multiline text candidates.
    # Magenta = large visual/mixed candidates.
    # Cyan = small fragments.
    # White = uncertain candidates.
    # --------------------------------------------------

    category_colors = {
        "multiline_text_candidates": (0, 255, 255),
        "large_visual_or_mixed_candidates": (255, 0, 255),
        "small_fragment_candidates": (255, 255, 0),
        "uncertain_candidates": (255, 255, 255),
    }

    print("\n========== PRESERVED NON-LINE REGIONS ==========")

    for category, color in category_colors.items():

        for region in categories[category]:

            bbox = region["bbox"]

            x0 = bbox["x0"]
            y0 = bbox["y0"]
            x1 = bbox["x1"]
            y1 = bbox["y1"]

            cv2.rectangle(
                image,
                (x0, y0),
                (x1, y1),
                color,
                2
            )

            cv2.putText(
                image,
                category.replace("_candidates", ""),
                (x0, max(15, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )

            print_region(region, region["component_id"])

    # --------------------------------------------------
    # STEP 16: Draw crossing line regions.
    # Orange = crossing gutter.
    # --------------------------------------------------

    for region in sides["crossing"]:

        bbox = region["bbox"]

        cv2.rectangle(
            image,
            (bbox["x0"], bbox["y0"]),
            (bbox["x1"], bbox["y1"]),
            (0, 165, 255),
            2
        )

    # --------------------------------------------------
    # STEP 17: Save visualization.
    # --------------------------------------------------

    output_dir = Path(
        "parsed_output/group_visualizations"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        (Path(image_path).stem + "_groups.png")
    )

    success = cv2.imwrite(
        str(output_file),
        image
    )

    if not success:
        raise RuntimeError("Unable to save visualization")

    # --------------------------------------------------
    # STEP 18: Final statistics.
    # --------------------------------------------------

    print("\n========== FINAL RESULT ==========")

    print("Total detected:", len(result["regions"]))
    print("Total preserved:", len(all_regions))
    print("Text-line candidates:", len(text_line_regions))
    print("Multiline candidates:", len(multiline_regions))
    print("Left groups:", len(left_groups))
    print("Right groups:", len(right_groups))
    print("Crossing lines:", len(sides["crossing"]))
    print("Total groups:", len(groups))

    print("\nSaved visualization:", output_file.resolve())


if __name__ == "__main__":
    main()
