
from pathlib import Path

from extraction.document_parser import parse_pdf
from extraction.ocr_service import (
    verify_tesseract,
    extract_page_with_ocr
)
from extraction.extraction_validator import validate_extraction


# ============================================================
# CONFIGURATION
# ============================================================

PDF_PATH = Path(
    r"C:\Users\arunima\Downloads\redba_internshipcommencementimportantguidelinessch\Motor Insurance Handbook (English).pdf"
)

OCR_TEST_PAGE = 10


# ============================================================
# TEST 1: DIGITAL PDF EXTRACTION
# ============================================================

print("\n========== TEST 1: DIGITAL EXTRACTION ==========")

parsed_document = parse_pdf(PDF_PATH)

print("File:", parsed_document["file_name"])
print("Statistics:", parsed_document["statistics"])

for page in parsed_document["pages"][:2]:

    print(f"\nPage: {page['page_number']}")

    print("Text characters:", page["statistics"]["character_count"])
    print("Words:", page["statistics"]["word_count"])
    print("Blocks:", page["statistics"]["block_count"])
    print("Tables:", page["statistics"]["table_count"])
    print("Images:", page["statistics"]["image_count"])

    print("\nFirst 5 words:")

    for word in page["words"][:5]:
        print(word)

print("\nFirst text block:")

text_blocks = [
    block
    for block in page["blocks"]
    if block.get("type") == "text" and block.get("text")
]

if text_blocks:
    print(text_blocks[0]["text"][:300])
else:
    print("No text block found.")


# ============================================================
# TEST 2: EXTRACTION VALIDATION
# ============================================================

print("\n========== TEST 2: VALIDATION ==========")

validation = validate_extraction(parsed_document)

print("Total pages:", validation["total_pages"])
print("Pages passed:", validation["pages_passed"])
print("Pages with warnings:", validation["pages_with_warnings"])

for report in validation["page_reports"]:

    print(
        f"\nPage {report['page_number']}: "
        f"{report['quality_check']}"
    )

    for warning in report["warnings"]:
        print("WARNING:", warning)


# ============================================================
# TEST 3: TESSERACT VERIFICATION
# ============================================================

print("\n========== TEST 3: TESSERACT ==========")

try:
    version = verify_tesseract()
    print("Tesseract working:", version)

except Exception as error:
    print("Tesseract test failed:", error)
    raise


# ============================================================
# TEST 4: OCR ON ONE PDF PAGE
# ============================================================

print("\n========== TEST 4: OCR EXTRACTION ==========")

ocr_result = extract_page_with_ocr(
    pdf_path=PDF_PATH,
    page_number=OCR_TEST_PAGE,
    dpi=300,
    language="eng"
)

print("Page:", ocr_result["page_number"])
print("OCR statistics:", ocr_result["statistics"])

print("\nOCR extracted text:")
print(ocr_result["text"][:1500])

print("\nFirst 5 OCR words:")

for word in ocr_result["words"][:5]:
    print(word)

print("\nFirst 5 OCR lines:")

for line in ocr_result["lines"][:5]:
    print(line["text"])
    print("PDF coordinates:", line["page_bbox"])


# ============================================================
# TEST 5: COMPARE DIGITAL TEXT AND OCR TEXT
# ============================================================

print("\n========== TEST 5: COMPARISON ==========")

digital_page = parsed_document["pages"][OCR_TEST_PAGE - 1]

print(
    "Digital extraction characters:",
    len(digital_page["text"])
)

print(
    "OCR extraction characters:",
    len(ocr_result["text"])
)

print("\nDigital extraction preview:")
print(digital_page["text"][:500])

print("\nOCR extraction preview:")
print(ocr_result["text"][:500])


print("\n========== ALL TESTS COMPLETED ==========")
