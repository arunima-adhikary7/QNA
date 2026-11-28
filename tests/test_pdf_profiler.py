
import json
from pathlib import Path

from extraction.pdf_profiler import make_json_safe, profile_pdf


PDF_PATH = input("Enter PDF path: ").strip().strip('"')

result = profile_pdf(PDF_PATH)

print("\n========== PDF PROFILE ==========")

print("File:", result["file_name"])

print(
    "Physical pages:",
    result["total_physical_pages"]
)

print("\nClassification summary:")

print(
    json.dumps(
        result["page_classification_counts"],
        indent=4
    )
)

for page in result["page_profiles"]:

    print("\n" + "=" * 60)

    print(
        "PHYSICAL PAGE:",
        page["physical_page_number"]
    )

    print(
        "CLASSIFICATION:",
        page["classification"]["likely_type"]
    )

    print(
        "REASON:",
        page["classification"]["reason"]
    )

    print(
        "GEOMETRY:",
        page["page_geometry"]
    )

    print(
        "STATISTICS:",
        page["content_statistics"]
    )

    print(
        "COVERAGE:",
        page["coverage_estimates"]
    )

# Save complete profiling result
output_dir = Path("parsed_output")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "pdf_profile.json"

output_file.write_text(
    json.dumps(
        make_json_safe(result),
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nProfile saved to:", output_file.resolve())
