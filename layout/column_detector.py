
def analyze_group_geometry(regions):
    """
    Analyze horizontal and vertical positions
    of regions belonging to one content group.
    """

    if not regions:
        return {
            "total_regions": 0,
            "valid_regions": 0,
            "regions": [],
            "analysis_status": "geometry_analysis_only"
        }

    analyzed_regions = []

    for region in regions:

        bbox = region.get("bbox")

        if not isinstance(bbox, dict):
            continue

        try:
            x0 = float(bbox["x0"])
            y0 = float(bbox["y0"])
            x1 = float(bbox["x1"])
            y1 = float(bbox["y1"])

        except (KeyError, TypeError, ValueError):
            continue

        if x1 <= x0 or y1 <= y0:
            continue

        analyzed_regions.append({
            "region_id": region.get("region_id"),
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "width": x1 - x0,
            "height": y1 - y0,
            "center_x": (x0 + x1) / 2,
            "center_y": (y0 + y1) / 2,
            "text": region.get("text", ""),
            "category": region.get("category")
        })

    return {
        "total_regions": len(regions),
        "valid_regions": len(analyzed_regions),
        "regions": analyzed_regions,
        "analysis_status": "geometry_analysis_only"
    }


def group_regions_horizontally(regions, overlap_threshold=0.30):
    """
    Group regions using horizontal overlap
    with individual members of existing groups.

    This is a geometric grouping heuristic,
    not a confirmed column detector.
    """

    if not 0 < overlap_threshold <= 1:
        raise ValueError(
            "overlap_threshold must be between 0 and 1"
        )

    sorted_regions = sorted(
        regions,
        key=lambda region: (
            region["x0"],
            region["y0"]
        )
    )

    groups = []

    for region in sorted_regions:

        best_group = None
        best_overlap = 0

        for group in groups:

            for item in group:

                overlap = max(
                    0,
                    min(region["x1"], item["x1"])
                    - max(region["x0"], item["x0"])
                )

                smaller_width = min(
                    region["width"],
                    item["width"]
                )

                if smaller_width <= 0:
                    continue

                overlap_ratio = overlap / smaller_width

                if overlap_ratio >= overlap_threshold:

                    if overlap_ratio > best_overlap:
                        best_overlap = overlap_ratio
                        best_group = group

        if best_group is None:
            groups.append([region])
        else:
            best_group.append(region)

    return {
        "total_groups": len(groups),
        "groups": groups,
        "grouping_status": "individual_region_overlap_heuristic"
    }


def summarize_horizontal_groups(grouping_result):
    """
    Calculate geometric and text statistics
    for every horizontal group.

    Does not remove or modify any regions.
    """

    summaries = []

    for index, group in enumerate(
        grouping_result["groups"],
        start=1
    ):

        if not group:
            continue

        x0_values = [region["x0"] for region in group]
        y0_values = [region["y0"] for region in group]
        x1_values = [region["x1"] for region in group]
        y1_values = [region["y1"] for region in group]

        widths = [region["width"] for region in group]
        heights = [region["height"] for region in group]

        group_x0 = min(x0_values)
        group_y0 = min(y0_values)
        group_x1 = max(x1_values)
        group_y1 = max(y1_values)

        text_regions = [
            region for region in group
            if str(region.get("text", "")).strip()
        ]

        empty_text_regions = [
            region for region in group
            if not str(region.get("text", "")).strip()
        ]

        summaries.append({
            "group_id": index,

            "region_ids": [
                region.get("region_id")
                for region in group
            ],

            "region_count": len(group),
            "text_region_count": len(text_regions),
            "empty_text_region_count": len(empty_text_regions),

            "bbox": {
                "x0": group_x0,
                "y0": group_y0,
                "x1": group_x1,
                "y1": group_y1
            },

            "group_width": group_x1 - group_x0,
            "group_height": group_y1 - group_y0,

            "average_region_width": sum(widths) / len(widths),
            "average_region_height": sum(heights) / len(heights),

            "analysis_status": "geometric_statistics_only"
        })

    return {
        "total_groups": len(grouping_result["groups"]),
        "summarized_groups": len(summaries),
        "groups": summaries,
        "status": "all_group_statistics_calculated"
    }
