
import json

from layout.spread_detector import (
    detect_gutter_candidates,
    analyze_gutter_sides,
    analyze_gutter_continuity
)


def main():
    image_path = input(
        "Enter rendered image path: "
    ).strip().strip('"')

    result = detect_gutter_candidates(image_path)

    print("\n========== GUTTER DETECTION ==========")
    print(json.dumps(result, indent=4))

    for index, candidate in enumerate(result["candidates"]):

        print(f"\n========== CANDIDATE {index + 1} ==========")

        # Analyze left and right content
        side_analysis = analyze_gutter_sides(
            image_path,
            candidate
        )

        print("\nLEFT / RIGHT ANALYSIS")
        print(json.dumps(side_analysis, indent=4))

        # Analyze gutter continuity
        continuity = analyze_gutter_continuity(
            image_path,
            candidate,
            number_of_bands=10
        )

        print("\nGUTTER CONTINUITY")
        print(json.dumps(continuity, indent=4))


if __name__ == "__main__":
    main()
