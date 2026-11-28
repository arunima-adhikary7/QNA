
import logging
from pathlib import Path

import pymupdf


logger = logging.getLogger(__name__)


def validate_pdf(pdf_path: str | Path) -> dict:
    """
    Validate a PDF file before processing.

    Checks:
    1. File exists.
    2. File is actually a PDF.
    3. PDF can be opened.
    4. PDF contains at least one page.
    5. PDF is not password-protected.

    Returns validation details.
    """

    path = Path(pdf_path)

    # 1. Check whether the file exists
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    # 2. Check whether the path points to a file
    if not path.is_file():
        raise ValueError("The provided path is not a file.")

    # 3. Check file extension
    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    # 4. Check whether the file is empty
    if path.stat().st_size == 0:
        raise ValueError("The PDF file is empty.")

    document = None

    try:
        # 5. Attempt to open the PDF
        document = pymupdf.open(path)

        # 6. Check whether it is actually a PDF
        if not document.is_pdf:
            raise ValueError("The uploaded file is not a valid PDF.")

        # 7. Check password protection
        if document.needs_pass:
            raise PermissionError(
                "The PDF is password-protected. Please provide an unlocked PDF."
            )

        # 8. Check whether the PDF contains pages
        page_count = document.page_count

        if page_count == 0:
            raise ValueError("The PDF contains no pages.")

        # 9. Return useful metadata
        result = {
            "valid": True,
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
            "page_count": page_count,
            "metadata": document.metadata,
        }

        logger.info(
            "PDF validation successful: %s (%s pages)",
            path.name,
            page_count,
        )

        return result

    except (FileNotFoundError, ValueError, PermissionError):
        raise

    except Exception as error:
        logger.exception("Unable to validate PDF: %s", path.name)

        raise ValueError(
            f"Unable to read PDF file: {error}"
        ) from error

    finally:
        if document is not None:
            document.close()
