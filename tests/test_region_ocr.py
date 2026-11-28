
from PIL import Image

from layout.region_detector import (
    detect_content_regions,
    classify_regions
)

from extraction.region_ocr import (
    extract_all_regions_with_ocr
)


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    # Step 1: Read actual image dimensions.
    with Image.open(image_path) as img:
        image_width, image_height = img.size

    print("\nImage dimensions:")
    print("Width:", image_width)
    print("Height:", image_height)

    # Step 2: Detect all visual regions.
    detection_result = detect_content_regions(
        image_path
    )

    # Extract the region list from the detector result.
    detected_regions = detection_result["regions"]

    print("\n========== REGION DETECTION ==========")
    print("Total detected regions:", len(detected_regions))

    # Step 3: Classify without deleting regions.
    classification = classify_regions(
        detected_regions,
        image_width=image_width,
        image_height=image_height
    )

    all_regions = classification["all_regions"]

    print("\n========== REGION CLASSIFICATION ==========")
    print("Total detected:", len(detected_regions))
    print("Total preserved:", len(all_regions))

    if len(detected_regions) != len(all_regions):
        raise RuntimeError(
            "Some detected regions were lost during classification."
        )

    # Step 4: OCR every preserved region.
    result = extract_all_regions_with_ocr(
        image_path=image_path,
        regions=all_regions,
        language="eng"
    )

    print("\n========== REGION OCR RESULTS ==========")

    print("Total regions:", result["total_regions"])
    print("Successful:", result["successful_regions"])
    print("Failed:", result["failed_regions"])

    # Step 5: Display each region's extracted text.
    for index, region in enumerate(
        result["regions"],
        start=1
    ):

        print("\n--------------------------------")
        print("Region:", index)
        print("Region ID:", region["region_id"])
        print("Category:", region["category"])
        print("Status:", region["status"])
        print("Bounding box:", region["original_bbox"])

        print("\nExtracted text:")
        print(region["ocr_text"])

        if region["status"] == "failed":
            print("\nError:", region["error"])

        print("Text status:", region.get("text_status"))


if __name__ == "__main__":
    main()
