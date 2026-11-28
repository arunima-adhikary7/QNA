
import json
from extraction.page_renderer import render_page


def main():
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    page_input = input(
        "Enter physical page number to render: "
    ).strip()

    try:
        page_number = int(page_input)

        result = render_page(
            pdf_path=pdf_path,
            page_number=page_number,
            dpi=200
        )

        print("\n========== PAGE RENDERING RESULT ==========")
        print(json.dumps(result, indent=4))

        print("\nImage successfully generated.")
        print("Open this image to inspect the actual page.")

    except Exception as error:
        print(f"\nRENDERING FAILED: {error}")


if __name__ == "__main__":
    main()
