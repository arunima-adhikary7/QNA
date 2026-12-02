
import cv2
import numpy as np

from layout.layout_detector import analyze_page_image


def find_ranges(mask):
    """Find continuous True ranges."""

    ranges = []
    start = None

    for index, value in enumerate(mask):

        if value and start is None:
            start = index

        elif not value and start is not None:
            ranges.append((start, index - 1))
            start = None

    if start is not None:
        ranges.append((start, len(mask) - 1))

    return ranges


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    result = analyze_page_image(image_path)

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to load image.")

    height, width = image.shape[:2]

    vertical = np.array(result["vertical_projection"])

    nonzero_columns = np.flatnonzero(vertical > 0)

    if len(nonzero_columns) == 0:
        print("No foreground content detected.")
        return

    x_start = int(nonzero_columns[0])
    x_end = int(nonzero_columns[-1])

    # Existing low-density detection logic
    content_projection = vertical[x_start:x_end + 1]

    positive_values = content_projection[
        content_projection > 0
    ]

    threshold = np.percentile(positive_values, 10)

    low_density_mask = content_projection <= threshold

    ranges = find_ranges(low_density_mask)

    print("\n========== VISUALIZATION ==========")

    # Draw outer content boundary
    cv2.rectangle(
        image,
        (x_start, 20),
        (x_end, height - 20),
        (255, 0, 0),
        3
    )

    # Draw low-density regions
    for index, (start, end) in enumerate(ranges, start=1):

        actual_start = x_start + start
        actual_end = x_start + end

        center_x = (actual_start + actual_end) // 2

        cv2.line(
            image,
            (center_x, 0),
            (center_x, height),
            (0, 0, 255),
            2
        )

        label = f"GAP {index}: {actual_start}-{actual_end}"

        cv2.putText(
            image,
            label,
            (max(5, actual_start - 40), 70 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    # Mark the page center as a reference only
    center_x = width // 2

    cv2.line(
        image,
        (center_x, 0),
        (center_x, height),
        (0, 255, 255),
        2
    )

    cv2.putText(
        image,
        "PAGE CENTER",
        (center_x + 5, height - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 150, 150),
        2
    )

    # Display the result
    display_width = 1200

    scale = display_width / width

    display_height = int(height * scale)

    resized = cv2.resize(
        image,
        (display_width, display_height)
    )

    cv2.imshow(
        "OpenCV Layout Detection - Red: Low Density, Blue: Content Boundary",
        resized
    )

    output_path = "layout_detection_debug.png"

    cv2.imwrite(output_path, image)

    print("Image width:", width)
    print("Image height:", height)
    print("Page center X:", center_x)
    print("Low-density regions:", len(ranges))
    print("Saved visualization:", output_path)

    for index, (start, end) in enumerate(ranges, start=1):

        print(
            f"GAP {index}: "
            f"X={x_start + start} to {x_start + end}"
        )

    print("\nPress any key to close the OpenCV window.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
