
import logging
import os
from pathlib import Path
from collections import defaultdict

import pymupdf
import pytesseract

from PIL import Image


logger = logging.getLogger(__name__)


# ============================================================
# 1. TESSERACT CONFIGURATION
# ============================================================

DEFAULT_TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD",
    DEFAULT_TESSERACT_PATH
)

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def verify_tesseract() -> str:
    """
    Verify that Python can communicate with Tesseract.
    """

    if not Path(TESSERACT_CMD).is_file():
        raise RuntimeError(
            f"Tesseract executable not found: {TESSERACT_CMD}"
        )

    try:
        version = pytesseract.get_tesseract_version()

        logger.info("Tesseract version: %s", version)

        return str(version)

    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError(
            f"Tesseract executable not found: {TESSERACT_CMD}"
        ) from error

    except Exception as error:
        logger.exception("Unable to verify Tesseract.")

        raise RuntimeError(
            f"Tesseract verification failed: {error}"
        ) from error


# ============================================================
# 2. VALIDATE OCR INPUT
# ============================================================

def validate_ocr_input(
    image: Image.Image,
    language: str,
    config: str
):
    if image is None:
        raise ValueError("Image cannot be empty.")

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    if image.width <= 0 or image.height <= 0:
        raise ValueError("Image dimensions must be positive.")

    if not isinstance(language, str) or not language.strip():
        raise ValueError("OCR language must be a non-empty string.")

    if not isinstance(config, str):
        raise TypeError("OCR configuration must be a string.")


# ============================================================
# 3. RUN TESSERACT STRUCTURED OCR
# ============================================================

def run_structured_ocr(
    image: Image.Image,
    language: str = "eng",
    config: str = "--psm 3",
    timeout: int = 120
) -> dict:
    """
    Extract OCR information using Tesseract.

    Returns:
        - Full text
        - Individual words
        - Word coordinates
        - Confidence scores
        - Line information
        - Block information
    """

    validate_ocr_input(image, language, config)

    if not isinstance(timeout, int) or isinstance(timeout, bool):
        raise TypeError("Timeout must be an integer.")

    if timeout <= 0:
        raise ValueError("Timeout must be greater than zero.")

    # Tesseract works with a normalized RGB image.
    processed_image = image.convert("RGB")

    try:

        # ----------------------------------------------------
        # Get structured OCR data
        # ----------------------------------------------------

        data = pytesseract.image_to_data(
            processed_image,
            lang=language,
            config=config,
            output_type=pytesseract.Output.DICT,
            timeout=timeout
        )

        words = []
        line_groups = defaultdict(list)
        block_groups = defaultdict(list)

        total_items = len(data["text"])

        # ----------------------------------------------------
        # Process individual OCR words
        # ----------------------------------------------------

        for index in range(total_items):

            text = data["text"][index].strip()

            if not text:
                continue

            try:
                confidence = float(data["conf"][index])
            except (ValueError, TypeError):
                confidence = -1.0

            # Ignore invalid hierarchy entries.
            if confidence < 0:
                continue

            left = int(data["left"][index])
            top = int(data["top"][index])
            width = int(data["width"][index])
            height = int(data["height"][index])

            bbox = [
                left,
                top,
                left + width,
                top + height
            ]

            block_number = int(data["block_num"][index])
            paragraph_number = int(data["par_num"][index])
            line_number = int(data["line_num"][index])
            word_number = int(data["word_num"][index])

            word = {
                "text": text,
                "bbox": bbox,
                "confidence": round(confidence, 2),
                "block_number": block_number,
                "paragraph_number": paragraph_number,
                "line_number": line_number,
                "word_number": word_number,
            }

            words.append(word)

            # Group words into lines.
            line_key = (
                block_number,
                paragraph_number,
                line_number
            )

            line_groups[line_key].append(word)

            # Group words into blocks.
            block_key = block_number

            block_groups[block_key].append(word)

        # ----------------------------------------------------
        # Reconstruct lines
        # ----------------------------------------------------

        lines = []

        for line_key, line_words in sorted(line_groups.items()):

            ordered_words = sorted(
                line_words,
                key=lambda word: word["bbox"][0]
            )

            line_text = " ".join(
                word["text"] for word in ordered_words
            )

            x0 = min(word["bbox"][0] for word in ordered_words)
            y0 = min(word["bbox"][1] for word in ordered_words)
            x1 = max(word["bbox"][2] for word in ordered_words)
            y1 = max(word["bbox"][3] for word in ordered_words)

            lines.append({
                "block_number": line_key[0],
                "paragraph_number": line_key[1],
                "line_number": line_key[2],
                "text": line_text,
                "bbox": [x0, y0, x1, y1],
                "words": ordered_words,
            })

        # ----------------------------------------------------
        # Reconstruct blocks
        # ----------------------------------------------------

        blocks = []

        for block_number, block_words in sorted(block_groups.items()):

            block_lines = [
                line for line in lines
                if line["block_number"] == block_number
            ]

            block_lines.sort(
                key=lambda line: (
                    line["paragraph_number"],
                    line["line_number"]
                )
            )

            block_text = "\n".join(
                line["text"] for line in block_lines
            )

            x0 = min(word["bbox"][0] for word in block_words)
            y0 = min(word["bbox"][1] for word in block_words)
            x1 = max(word["bbox"][2] for word in block_words)
            y1 = max(word["bbox"][3] for word in block_words)

            blocks.append({
                "block_number": block_number,
                "text": block_text,
                "bbox": [x0, y0, x1, y1],
                "lines": block_lines,
            })

        # ----------------------------------------------------
        # Reconstruct complete text
        # ----------------------------------------------------

        full_text = "\n".join(
            line["text"] for line in lines
        )

        # ----------------------------------------------------
        # Calculate confidence statistics
        # ----------------------------------------------------

        confidence_values = [
            word["confidence"] for word in words
        ]

        average_confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else 0.0
        )

        return {
            "text": full_text,
            "words": words,
            "lines": lines,
            "blocks": blocks,

            "statistics": {
                "word_count": len(words),
                "line_count": len(lines),
                "block_count": len(blocks),
                "character_count": len(full_text),
                "average_confidence": round(
                    average_confidence, 2
                ),
            },

            "image_information": {
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
            },

            "ocr_configuration": {
                "language": language,
                "config": config,
            },
        }

    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError(
            "Tesseract executable not found. Check TESSERACT_CMD."
        ) from error

    except pytesseract.TesseractError as error:
        logger.exception("Tesseract OCR engine failed.")

        raise RuntimeError(
            f"Tesseract OCR failed: {error}"
        ) from error

    except RuntimeError:
        raise

    except Exception as error:
        logger.exception("Structured OCR failed.")

        raise RuntimeError(
            f"Unable to perform structured OCR: {error}"
        ) from error


# ============================================================
# 4. EXTRACT TEXT FROM AN IMAGE
# ============================================================

def extract_text_from_image(
    image: Image.Image,
    language: str = "eng"
) -> str:
    """
    Extract plain text from an image.

    This maintains compatibility with the previous function.
    """

    result = run_structured_ocr(
        image=image,
        language=language
    )

    return result["text"]


# ============================================================
# 5. EXTRACT STRUCTURED DATA FROM AN IMAGE
# ============================================================

def extract_structured_from_image(
    image: Image.Image,
    language: str = "eng",
    config: str = "--psm 3"
) -> dict:
    """
    Extract words, lines, blocks, coordinates and confidence
    from an image.
    """

    return run_structured_ocr(
        image=image,
        language=language,
        config=config
    )


# ============================================================
# 6. CONVERT IMAGE COORDINATES TO PDF PAGE COORDINATES
# ============================================================

def convert_bbox_to_page_coordinates(
    bbox,
    scale_x: float,
    scale_y: float
):
    """
    Convert rendered-image pixel coordinates into PDF page points.
    """

    x0, y0, x1, y1 = bbox

    return [
        round(x0 * scale_x, 2),
        round(y0 * scale_y, 2),
        round(x1 * scale_x, 2),
        round(y1 * scale_y, 2),
    ]


def add_pdf_coordinates(
    ocr_result: dict,
    scale_x: float,
    scale_y: float
):
    """
    Add PDF-coordinate bounding boxes without removing
    original image-pixel coordinates.
    """

    for word in ocr_result["words"]:

        word["page_bbox"] = convert_bbox_to_page_coordinates(
            word["bbox"],
            scale_x,
            scale_y
        )

    for line in ocr_result["lines"]:

        line["page_bbox"] = convert_bbox_to_page_coordinates(
            line["bbox"],
            scale_x,
            scale_y
        )

    for block in ocr_result["blocks"]:

        block["page_bbox"] = convert_bbox_to_page_coordinates(
            block["bbox"],
            scale_x,
            scale_y
        )

        for line in block["lines"]:
            line["page_bbox"] = convert_bbox_to_page_coordinates(
                line["bbox"],
                scale_x,
                scale_y
            )

            for word in line["words"]:
                word["page_bbox"] = convert_bbox_to_page_coordinates(
                    word["bbox"],
                    scale_x,
                    scale_y
                )

    return ocr_result


# ============================================================
# 7. EXTRACT TEXT FROM A PDF PAGE USING OCR
# ============================================================

def extract_page_with_ocr(
    pdf_path: str | Path,
    page_number: int,
    dpi: int = 300,
    language: str = "eng",
    config: str = "--psm 3"
) -> dict:
    """
    Render one PDF page and perform structured OCR.

    Page number is 1-based.

    Returns:
        - OCR text
        - Words and coordinates
        - Lines and blocks
        - Confidence scores
        - Image and PDF page dimensions
    """

    path = Path(pdf_path)

    # --------------------------------------------------------
    # Validate PDF path
    # --------------------------------------------------------

    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Path is not a file: {path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

    if not isinstance(page_number, int) or isinstance(page_number, bool):
        raise TypeError("Page number must be an integer.")

    if page_number < 1:
        raise ValueError("Page number must be at least 1.")

    if not isinstance(dpi, int) or isinstance(dpi, bool):
        raise TypeError("DPI must be an integer.")

    if dpi < 72 or dpi > 600:
        raise ValueError("DPI must be between 72 and 600.")

    document = None

    try:

        # ----------------------------------------------------
        # Open PDF
        # ----------------------------------------------------

        document = pymupdf.open(path)

        if not document.is_pdf:
            raise ValueError("The supplied file is not a valid PDF.")

        if document.needs_pass:
            raise PermissionError(
                "PDF is password-protected."
            )

        if page_number > document.page_count:
            raise ValueError(
                f"Page {page_number} does not exist. "
                f"PDF has {document.page_count} pages."
            )

        # ----------------------------------------------------
        # Load page
        # ----------------------------------------------------

        page = document.load_page(page_number - 1)

        # ----------------------------------------------------
        # Render PDF page into image
        # ----------------------------------------------------

        pixmap = page.get_pixmap(
            dpi=dpi,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pixmap.width, pixmap.height],
            pixmap.samples
        )

        # ----------------------------------------------------
        # Perform structured OCR
        # ----------------------------------------------------

        ocr_result = run_structured_ocr(
            image=image,
            language=language,
            config=config
        )

        # ----------------------------------------------------
        # Convert image coordinates to PDF page coordinates
        # ----------------------------------------------------

        scale_x = page.rect.width / pixmap.width
        scale_y = page.rect.height / pixmap.height

        ocr_result = add_pdf_coordinates(
            ocr_result,
            scale_x,
            scale_y
        )

        # ----------------------------------------------------
        # Final result
        # ----------------------------------------------------

        result = {
            "page_number": page_number,

            "text": ocr_result["text"],

            "words": ocr_result["words"],

            "lines": ocr_result["lines"],

            "blocks": ocr_result["blocks"],

            "statistics": ocr_result["statistics"],

            "page_information": {
                "width": round(page.rect.width, 2),
                "height": round(page.rect.height, 2),
                "rotation": page.rotation,
                "image_width": pixmap.width,
                "image_height": pixmap.height,
                "dpi": dpi,
            },

            "ocr_used": True,

            "language": language,

            "config": config,
        }

        logger.info(
            "OCR completed | Page: %s | Words: %s | Confidence: %s",
            page_number,
            result["statistics"]["word_count"],
            result["statistics"]["average_confidence"]
        )

        return result

    except (
        FileNotFoundError,
        ValueError,
        TypeError,
        PermissionError,
        RuntimeError
    ):
        raise

    except Exception as error:

        logger.exception(
            "OCR processing failed for page %s.",
            page_number
        )

        raise RuntimeError(
            f"Unable to process page {page_number}: {error}"
        ) from error

    finally:

        if document is not None:
            document.close()
