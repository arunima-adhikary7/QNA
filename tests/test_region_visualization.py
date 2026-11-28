
from pathlib import Path
import cv2

from layout.region_detector import detect_content_regions


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    result = detect_content_regions(image_path)

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to load image.")

    for index, region in enumerate(result["regions"], start=1):

        bbox = region["bbox"]

        x0 = bbox["x0"]
        y0 = bbox["y0"]
        x1 = bbox["x1"]
        y1 = bbox["y1"]

        # Draw bounding box around each detected region.
        cv2.rectangle(
            image,
            (x0, y0),
            (x1, y1),
            (0, 255, 0),
            2
        )

        # Display region number.
        cv2.putText(
            image,
            str(index),
            (x0, max(15, y0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1
        )

    output_dir = Path("parsed_output/region_visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / (
        Path(image_path).stem + "_regions.png"
    )

    cv2.imwrite(str(output_file), image)

    print("\nTotal detected regions:", result["detected_region_count"])
    print("Visualization saved:", output_file.resolve())


if __name__ == "__main__":
    main()
