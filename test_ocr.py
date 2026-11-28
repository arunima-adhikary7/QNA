
from extraction.ocr_service import extract_page_with_ocr


pdf_path = input("Enter PDF path: ").strip().strip('"')

page_number = int(input("Enter page number: "))

try:
    result = extract_page_with_ocr(
        pdf_path=pdf_path,
        page_number=page_number,
        dpi=300,
        language="eng"
    )

    print("\n========== OCR RESULT ==========")

    print("Page:", result["page_number"])
    print("Characters:", result["character_count"])
    print("Words:", result["word_count"])

    print("\nExtracted text:")
    print(result["text"])

except Exception as error:
    print("\nOCR FAILED")
    print(error)
