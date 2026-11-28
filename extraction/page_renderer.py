
from pathlib import Path
import fitz


def render_page(
    pdf_path: str,
    page_number: int,
    output_dir: str = "parsed_output/rendered_pages",
    dpi: int = 200
) -> dict:

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)

    # 1. Validate PDF path
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Input file must be a PDF.")

    # 2. Validate rendering resolution
    if dpi <= 0:
        raise ValueError("DPI must be greater than zero.")

    # 3. Open PDF
    document = fitz.open(pdf_path)

    try:
        total_pages = len(document)

        # Page numbers supplied by the user start from 1.
        if page_number < 1 or page_number > total_pages:
            raise ValueError(
                f"Page number must be between 1 and {total_pages}."
            )

        # 4. Get the requested physical page
        page = document[page_number - 1]

        # 5. Convert DPI into a rendering scale.
        scale = dpi / 72

        matrix = fitz.Matrix(scale, scale)

        # 6. Render page into pixels
        pixmap = page.get_pixmap(
            matrix=matrix,
            colorspace=fitz.csRGB,
            alpha=False
        )

        # 7. Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # 8. Save rendered image
        image_path = output_dir / f"physical_page_{page_number}.png"
        pixmap.save(str(image_path))

        # 9. Return rendering information
        return {
            "pdf_name": pdf_path.name,
            "physical_page_number": page_number,
            "page_width_points": round(page.rect.width, 2),
            "page_height_points": round(page.rect.height, 2),
            "rotation": page.rotation,
            "dpi": dpi,
            "image_width_pixels": pixmap.width,
            "image_height_pixels": pixmap.height,
            "image_path": str(image_path.resolve()),
            "status": "success"
        }

    finally:
        document.close()
