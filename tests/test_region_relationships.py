
from PIL import Image

from layout.region_detector import (
    detect_content_regions,
    classify_regions,
    detect_region_relationships
)


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    # Step 1: Read image dimensions.
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    # Step 2: Detect regions.
    detection = detect_content_regions(image_path)

    detected_regions = detection["regions"]

    # Step 3: Classify regions without discarding any.
    classification = classify_regions(
        detected_regions,
        image_width=image_width,
        image_height=image_height
    )

    all_regions = classification["all_regions"]

    # Step 4: Detect parent-child relationships.
    relationship_result = detect_region_relationships(
        all_regions
    )

    print("\n========== REGION RELATIONSHIPS ==========")

    print("Total regions:", relationship_result["total_regions"])

    for region in relationship_result["regions"]:

        print("\n--------------------------------")

        print("Region ID:", region["relationship_id"])
        print("Category:", region.get("category"))

        print(
            "Bounding box:",
            region["bbox"]
        )

        print(
            "Parent region:",
            region["parent_region_id"]
        )

        print(
            "Child regions:",
            region["child_region_ids"]
        )

        print(
            "Overlapping regions:",
            region["overlapping_region_ids"]
        )


if __name__ == "__main__":
    main()
