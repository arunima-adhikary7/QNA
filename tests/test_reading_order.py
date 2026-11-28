
from layout.reading_order import sort_regions_top_to_bottom


def main():

    # Deliberately provide regions in the wrong order.
    regions = [
        {
            "region_id": 4,
            "bbox": {"x0": 500, "y0": 300, "x1": 700, "y1": 350},
            "text": "Fourth region"
        },
        {
            "region_id": 2,
            "bbox": {"x0": 500, "y0": 100, "x1": 700, "y1": 150},
            "text": "Second region"
        },
        {
            "region_id": 3,
            "bbox": {"x0": 100, "y0": 300, "x1": 300, "y1": 350},
            "text": "Third region"
        },
        {
            "region_id": 1,
            "bbox": {"x0": 100, "y0": 100, "x1": 300, "y1": 150},
            "text": "First region"
        },
        {
            "region_id": 5,
            "text": "Region without bounding box"
        }
    ]

    print("\n========== READING ORDER TEST ==========")

    result = sort_regions_top_to_bottom(regions)

    print("Total regions:", result["total_regions"])
    print("Total ordered:", result["total_ordered"])
    print("Valid geometry:", result["valid_geometry_regions"])
    print("Invalid geometry:", result["invalid_geometry_regions"])

    for region in result["regions"]:

        print("\n------------------------")

        print("Region ID:", region["region_id"])
        print("Reading order:", region["reading_order"])
        print("Status:", region["reading_order_status"])
        print("Text:", region.get("text", ""))

    # Verify the expected sequence.
    actual_order = [
        region["region_id"]
        for region in result["regions"]
    ]

    expected_order = [1, 2, 3, 4, 5]

    assert actual_order == expected_order, (
        f"Expected {expected_order}, got {actual_order}"
    )

    # Verify original data was not modified.
    assert "reading_order" not in regions[0]

    print("\nTEST PASSED")


if __name__ == "__main__":
    main()
