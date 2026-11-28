
from layout.region_detector import (
    detect_content_regions,
    filter_text_line_regions,
    group_text_lines
)


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    # Step 1: Detect visual regions.
    result = detect_content_regions(image_path)

    # Step 2: Filter likely text-line regions.
    regions = filter_text_line_regions(
        result["regions"],
        result["image_width"],
        result["image_height"]
    )

    # Step 3: Group nearby text lines.
    groups = group_text_lines(
        regions,
        result["image_width"],
        result["image_height"]
    )

    print("\n========== LINE GROUPING ==========")

    print("Original regions:", len(result["regions"]))
    print("Filtered text-line candidates:", len(regions))
    print("Grouped regions:", len(groups))

    for index, group in enumerate(groups, start=1):

        print(f"\nGroup {index}")
        print("Bounding box:", group["bbox"])
        print("Number of lines:", group["line_count"])
        print("Width:", group["width"])
        print("Height:", group["height"])

    print("\nGrouping completed.")


if __name__ == "__main__":
    main()
