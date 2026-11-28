
import json

from layout.region_detector import detect_content_regions


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    result = detect_content_regions(image_path)

    print("\n========== REGION DETECTION ==========")

    print("Image:", result["image_path"])
    print("Dimensions:", result["image_width"], "x", result["image_height"])

    print("Total components:", result["total_components"])
    print("Detected regions:", result["detected_region_count"])

    print("\n========== DETECTED REGIONS ==========")

    for index, region in enumerate(result["regions"], start=1):

        print(f"\nRegion {index}")
        print(json.dumps(region, indent=4))


if __name__ == "__main__":
    main()
