
import json
import numpy as np

from layout.layout_detector import analyze_page_image


def find_ranges(mask):
    """Find continuous True ranges in a boolean array."""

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

    try:
        result = analyze_page_image(image_path)

        vertical = np.array(
            result["vertical_projection"]
        )

        horizontal = np.array(
            result["horizontal_projection"]
        )

        # Find actual content boundaries.
        nonzero_columns = np.flatnonzero(vertical > 0)
        nonzero_rows = np.flatnonzero(horizontal > 0)

        if len(nonzero_columns) == 0:
            print("No foreground content detected.")
            return

        x_start = int(nonzero_columns[0])
        x_end = int(nonzero_columns[-1])

        y_start = int(nonzero_rows[0])
        y_end = int(nonzero_rows[-1])

        # Ignore outer margins for this diagnostic.
        content_projection = vertical[x_start:x_end + 1]

        # Identify unusually low-density columns.
        # This is exploratory, not a final spread classifier.
        positive_values = content_projection[
            content_projection > 0
        ]

        threshold = np.percentile(
            positive_values, 10
        )

        low_density_mask = (
            content_projection <= threshold
        )

        ranges = find_ranges(low_density_mask)

        print("\n========== CONTENT BOUNDARIES ==========")

        print(f"Content starts at X: {x_start}")
        print(f"Content ends at X: {x_end}")
        print(f"Content starts at Y: {y_start}")
        print(f"Content ends at Y: {y_end}")

        print("\n========== VERTICAL PROJECTION ==========")

        print(f"Minimum: {vertical.min()}")
        print(f"Maximum: {vertical.max()}")
        print(f"Mean: {vertical.mean():.2f}")

        print("\n========== HORIZONTAL PROJECTION ==========")

        print(f"Minimum: {horizontal.min()}")
        print(f"Maximum: {horizontal.max()}")
        print(f"Mean: {horizontal.mean():.2f}")

        print("\n========== LOW-DENSITY REGIONS ==========")

        for start, end in ranges:
            actual_start = x_start + start
            actual_end = x_start + end

            print(
                f"X: {actual_start} to {actual_end}, "
                f"width: {actual_end - actual_start + 1} pixels"
            )

    except Exception as error:
        print(f"ANALYSIS FAILED: {error}")


if __name__ == "__main__":
    main()
