
import json

from layout.spread_detector import (
    detect_gutter_candidates,
    analyze_side_boundaries
)


def main():

    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    result = detect_gutter_candidates(image_path)

    print("\n========== SIDE BOUNDARY ANALYSIS ==========")

    if not result["candidates"]:
        print("No gutter candidates found.")
        return

    for index, candidate in enumerate(result["candidates"]):

        print(f"\nCandidate {index + 1}")

        boundaries = analyze_side_boundaries(
            image_path,
            candidate
        )

        print(json.dumps(boundaries, indent=4))


if __name__ == "__main__":
    main()
