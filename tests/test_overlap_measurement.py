
from PIL import Image

from layout.region_detector import (
    detect_content_regions,
    classify_regions,
    detect_region_relationships,
    measure_region_overlaps
)


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    # Read image dimensions.
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    # Detect regions.
    detection = detect_content_regions(image_path)
    detected_regions = detection["regions"]

    # Classify regions.
    classification = classify_regions(
        detected_regions,
        image_width=image_width,
        image_height=image_height
    )

    all_regions = classification["all_regions"]

    # Detect parent-child relationships.
    relationship_result = detect_region_relationships(
        all_regions
    )

    related_regions = relationship_result["regions"]

    # Measure overlap.
    overlap_result = measure_region_overlaps(
        related_regions
    )

    print("\n========== OVERLAP MEASUREMENT ==========")

    print("Total regions:", overlap_result["total_regions"])

    print(
        "Total overlapping pairs:",
        overlap_result["total_overlapping_pairs"]
    )

    for item in overlap_result["relationships"]:

        print("\n--------------------------------")

        print(
            "Region A:",
            item["region_a_id"]
        )

        print(
            "Region B:",
            item["region_b_id"]
        )

        print(
            "Intersection area:",
            item["intersection_area"]
        )

        print(
            "Region A coverage:",
            item["coverage_a_percent"], "%"
        )

        print(
            "Region B coverage:",
            item["coverage_b_percent"], "%"
        )

        print(
            "IoU:",
            item["iou_percent"], "%"
        )

        print(
            "Relationship:",
            item["relationship_type"]
        )


if __name__ == "__main__":
    main()
