
from PIL import Image

from layout.region_detector import (
    detect_content_regions,
    classify_regions
)

from extraction.region_ocr import (
    extract_all_regions_with_ocr
)

from processing.duplicate_detector import (
    detect_duplicate_ocr,
    measure_bbox_relationship
)


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    # ==========================================
    # STEP 1: READ IMAGE DIMENSIONS
    # ==========================================

    with Image.open(image_path) as image:

        image_width, image_height = image.size

    print("\n========== IMAGE INFORMATION ==========")

    print("Image width:", image_width)
    print("Image height:", image_height)

    # ==========================================
    # STEP 2: DETECT VISUAL REGIONS
    # ==========================================

    detection = detect_content_regions(image_path)

    print("\n========== REGION DETECTION ==========")

    print(
        "Total detected regions:",
        len(detection["regions"])
    )

    # ==========================================
    # STEP 3: CLASSIFY REGIONS
    # ==========================================

    classification = classify_regions(
        detection["regions"],
        image_width=image_width,
        image_height=image_height
    )

    all_regions = classification["all_regions"]

    print("\n========== REGION CLASSIFICATION ==========")

    print(
        "Total preserved regions:",
        classification["total_preserved"]
    )

    print(
        "Classification status:",
        classification["classification_status"]
    )

    # ==========================================
    # STEP 4: EXTRACT OCR FROM REGIONS
    # ==========================================

    ocr_result = extract_all_regions_with_ocr(
        image_path=image_path,
        regions=all_regions,
        language="eng"
    )

    ocr_regions = ocr_result["regions"]

    print("\n========== OCR EXTRACTION ==========")

    print("Total OCR regions:", len(ocr_regions))

    # ==========================================
    # STEP 5: INSPECT ACTUAL REGION STRUCTURE
    # ==========================================

    print("\n========== REGION STRUCTURE ==========")

    for region in ocr_regions[:3]:

        print("\n--------------------------------")

        print("Available keys:")
        print(list(region.keys()))

        print("\nRegion information:")

        print({
            "region_id": region.get("region_id"),
            "component_id": region.get("component_id"),
            "relationship_id": region.get("relationship_id"),
            "bbox": region.get("bbox"),
            "original_bbox": region.get("original_bbox"),
            "ocr_text": region.get("ocr_text", "")[:80],
            "text": region.get("text", "")[:80],
            "status": region.get("status")
        })

    # ==========================================
    # STEP 6: CHECK BOUNDING-BOX GEOMETRY
    # ==========================================

    print("\n========== GEOMETRY CHECK ==========")

    target_pairs = {
        (1, 5),
        (5, 16)
    }

    for i in range(len(ocr_regions)):

        for j in range(i + 1, len(ocr_regions)):

            first = ocr_regions[i]
            second = ocr_regions[j]

            first_id = (
                first.get("relationship_id")
                or first.get("region_id")
                or first.get("component_id")
            )

            second_id = (
                second.get("relationship_id")
                or second.get("region_id")
                or second.get("component_id")
            )

            pair = (first_id, second_id)

            if pair in target_pairs or pair[::-1] in target_pairs:

                geometry = measure_bbox_relationship(
                    first,
                    second
                )

                print("\nRegion A:", first_id)
                print("Region B:", second_id)

                print("Geometry:", geometry)

    # ==========================================
    # STEP 7: DETECT DUPLICATE OCR
    # ==========================================

    duplicate_result = detect_duplicate_ocr(
        ocr_regions,
        similarity_threshold=0.85
    )

    print("\n========== DUPLICATE OCR ANALYSIS ==========")

    print(
        "Total OCR regions:",
        len(ocr_regions)
    )

    print(
        "Total candidate relationships:",
        duplicate_result["total_comparisons"]
    )

    for item in duplicate_result["comparisons"]:

        print("\n--------------------------------")

        print("Region A:", item["region_a_id"])
        print("Region B:", item["region_b_id"])

        print("Similarity:", item["similarity"])

        print("Geometry:", item["geometry"])

        print("Decision:", item["decision"])

        print("Containment:", item["containment"])

        print("Duplicate type:", item["duplicate_type"])

        print("Text A:", item["text_a"])

        print("Text B:", item["text_b"])

        print("Text coverage:", item["text_coverage"])

        print(
            "Text statistics A:",
            item["text_statistics_a"]
        )

        print(
            "Text statistics B:",
            item["text_statistics_b"]
        )

    # ==========================================
    # STEP 8: PRINT SUMMARY
    # ==========================================

    print("\n========== SUMMARY ==========")

    print(
        "Strong duplicate candidates:",
        duplicate_result["strong_duplicate_candidates"]
    )

    print(
        "Parent-child candidates:",
        duplicate_result["parent_child_candidates"]
    )

    print(
        "Total comparisons:",
        duplicate_result["total_comparisons"]
    )


if __name__ == "__main__":

    main()
