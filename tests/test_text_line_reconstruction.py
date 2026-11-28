
from layout.reading_order import reconstruct_text_lines


def main():

    sample_regions = [

        {
            "region_id": 1,
            "bbox": {
                "x0": 100,
                "y0": 100,
                "x1": 250,
                "y1": 130
            },
            "text": "Transit by"
        },

        {
            "region_id": 2,
            "bbox": {
                "x0": 270,
                "y0": 101,
                "x1": 400,
                "y1": 131
            },
            "text": "Rail/Road"
        },

        {
            "region_id": 3,
            "bbox": {
                "x0": 420,
                "y0": 102,
                "x1": 520,
                "y1": 132
            },
            "text": "Inland"
        },

        {
            "region_id": 4,
            "bbox": {
                "x0": 100,
                "y0": 180,
                "x1": 300,
                "y1": 210
            },
            "text": "Second visual line"
        }
    ]

    result = reconstruct_text_lines(sample_regions)

    print("\n========== TEXT LINE RECONSTRUCTION ==========")

    print("Input regions:", result["total_input_regions"])
    print("Valid regions:", result["valid_geometry_regions"])
    print("Invalid regions:", result["invalid_geometry_regions"])
    print("Total lines:", result["total_lines"])

    for line in result["lines"]:

        print("\nLine:", line["line_number"])
        print("Region IDs:", line["region_ids"])
        print("Reconstructed text:", line["text"])

    assert result["total_input_regions"] == 4
    assert result["valid_geometry_regions"] == 4
    assert result["total_lines"] == 2

    assert result["lines"][0]["region_ids"] == [1, 2, 3]

    assert result["lines"][0]["text"] == (
        "Transit by Rail/Road Inland"
    )

    assert result["lines"][1]["region_ids"] == [4]

    print("\nTEXT LINE RECONSTRUCTION TEST PASSED")


if __name__ == "__main__":
    main()
