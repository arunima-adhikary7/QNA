
from layout.column_detector import (
    analyze_group_geometry,
    group_regions_horizontally,
    summarize_horizontal_groups
)


def main():

    # ==========================================
    # TEST 1: BASIC GEOMETRY
    # ==========================================

    sample_regions = [
        {
            "region_id": 1,
            "bbox": {
                "x0": 100, "y0": 100,
                "x1": 400, "y1": 140
            }
        },
        {
            "region_id": 2,
            "bbox": {
                "x0": 110, "y0": 160,
                "x1": 410, "y1": 200
            }
        },
        {
            "region_id": 3,
            "bbox": {
                "x0": 850, "y0": 100,
                "x1": 1150, "y1": 140
            }
        },
        {
            "region_id": 4,
            "bbox": {
                "x0": 860, "y0": 160,
                "x1": 1160, "y1": 200
            }
        }
    ]

    result = analyze_group_geometry(sample_regions)

    print("\n========== GROUP GEOMETRY ==========")
    print("Total regions:", result["total_regions"])
    print("Valid regions:", result["valid_regions"])

    for region in result["regions"]:
        print("\nRegion ID:", region["region_id"])
        print("X0:", region["x0"])
        print("X1:", region["x1"])
        print("Center X:", region["center_x"])
        print("Center Y:", region["center_y"])

    assert result["total_regions"] == 4
    assert result["valid_regions"] == 4

    # ==========================================
    # TEST 2: HORIZONTAL GROUPING
    # ==========================================

    print("\n========== HORIZONTAL GROUPING ==========")

    grouping_result = group_regions_horizontally(
        result["regions"],
        overlap_threshold=0.30
    )

    print("Total groups:", grouping_result["total_groups"])

    for index, group in enumerate(
        grouping_result["groups"],
        start=1
    ):
        print("\nGroup:", index)
        print(
            "Region IDs:",
            [region["region_id"] for region in group]
        )

    assert grouping_result["total_groups"] == 2

    # ==========================================
    # TEST 3: GROUP STATISTICS
    # ==========================================

    print("\n========== GROUP STATISTICS ==========")

    sample_texts = {
        1: "First paragraph of the left column",
        2: "Second paragraph of the left column",
        3: "First paragraph of the right column",
        4: ""
    }

    for region in result["regions"]:
        region["text"] = sample_texts[region["region_id"]]

    summary = summarize_horizontal_groups(grouping_result)

    print("Total groups:", summary["total_groups"])

    for group in summary["groups"]:

        print("\nGroup ID:", group["group_id"])
        print("Region IDs:", group["region_ids"])
        print("Region count:", group["region_count"])
        print("Text regions:", group["text_region_count"])
        print("Empty text regions:", group["empty_text_region_count"])
        print("Bounding box:", group["bbox"])
        print("Group width:", group["group_width"])
        print("Group height:", group["group_height"])
        print("Average region width:", group["average_region_width"])
        print("Average region height:", group["average_region_height"])

    assert summary["total_groups"] == 2
    assert summary["summarized_groups"] == 2

    # ==========================================
    # TEST 4: TRANSITIVE GROUPING BEHAVIOR
    # ==========================================

    print("\n========== OVERLAP THRESHOLD TEST ==========")

    chain_regions = [
        {
            "region_id": 1,
            "x0": 100,
            "x1": 300,
            "width": 200,
            "y0": 100
        },
        {
            "region_id": 2,
            "x0": 250,
            "x1": 450,
            "width": 200,
            "y0": 150
        },
        {
            "region_id": 3,
            "x0": 400,
            "x1": 600,
            "width": 200,
            "y0": 200
        }
    ]

    chain_result = group_regions_horizontally(
        chain_regions,
        overlap_threshold=0.30
    )

    print("Total groups:", chain_result["total_groups"])

    for index, group in enumerate(
        chain_result["groups"],
        start=1
    ):
        print(
            "Group",
            index,
            [region["region_id"] for region in group]
        )

    # Each pair overlaps by 50 / 200 = 0.25.
    # The required threshold is 0.30.
    # Therefore, all three regions form separate groups.

    assert chain_result["total_groups"] == 3

    actual_group_ids = [
        [region["region_id"] for region in group]
        for group in chain_result["groups"]
    ]

    assert actual_group_ids == [
        [1],
        [2],
        [3]
    ]

    print("\nOVERLAP THRESHOLD TEST PASSED")
    print("\nGROUP STATISTICS TEST PASSED")
    print("\nHORIZONTAL GROUPING TEST PASSED")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
