
from extraction.document_parser import parse_pdf


pdf_path = input("Enter PDF path: ").strip().strip('"')

try:
    result = parse_pdf(pdf_path)

    print("\n========== DOCUMENT INFORMATION ==========")

    print("File:", result["file_name"])
    print("Total pages:", result["page_count"])

    print("\n========== EXTRACTION STATISTICS ==========")

    for key, value in result["statistics"].items():
        print(f"{key}: {value}")

    print("\n========== PAGE CONTENT ==========")

    for page in result["pages"]:

        print(f"\n--- PAGE {page['page_number']} ---")

        print("Characters:", page["character_count"])
        print("Words:", page["word_count"])
        print("Needs OCR:", page["needs_ocr"])

        print("\nExtracted text:")
        print(page["text"][:1500])

except Exception as error:
    print("\nPARSING FAILED")
    print(error)
