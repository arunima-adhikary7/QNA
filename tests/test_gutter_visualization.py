
from pathlib import Path

import cv2

from layout.spread_detector import detect_gutter_candidates


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    result = detect_gutter_candidates(image_path)

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to load rendered image.")

    for candidate in result["candidates"]:

        start_x = candidate["start_x"]
        end_x = candidate["end_x"]

        # Draw a rectangle around the candidate gutter.
        cv2.rectangle(
            image,
            (start_x, 0),
            (end_x, image.shape[0] - 1),
            (0, 0, 255),
            3
        )

        # Draw candidate boundaries.
        cv2.putText(
            image,
            "Possible gutter",
            (start_x, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    output_path = Path(
        "parsed_output/gutter_visualizations"
    )

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = output_path / "page_1_gutter.png"

    cv2.imwrite(str(output_file), image)

    print("\nVisualization saved:")
    print(output_file.resolve())


if __name__ == "__main__":
    main()
