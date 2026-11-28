
from pathlib import Path
from extraction.document_parser import parse_pdf

# PDF location
PDF_PATH = Path(
    r"C:\Users\arunima\Downloads\redba_internshipcommencementimportantguidelinessch\Motor Insurance Handbook (English).pdf"
)

# Output folder
OUTPUT_DIR = Path("page_extraction_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Extract PDF
print("Starting PDF extraction...")

document = parse_pdf(PDF_PATH)

print("\nTotal pages:", len(document["pages"]))

# Extract and save every page separately
for page in document["pages"]:

    page_number = page["page_number"]
    text = page["text"]

    print("\n" + "=" * 80)
    print(f"PAGE {page_number}")
    print("=" * 80)

    print(text)

    print("\n" + "-" * 80)
    print("Characters:", len(text))
    print("Words:", len(text.split()))
    print("Blocks:", len(page["blocks"]))
    print("Tables:", len(page["tables"]))
    print("Images:", len(page["images"]))
    print("-" * 80)

    # Save each page into a separate text file
    output_file = OUTPUT_DIR / f"page_{page_number}.txt"
    output_file.write_text(text, encoding="utf-8")

print("\nExtraction completed.")
print("Individual page files saved in:", OUTPUT_DIR.resolve())
