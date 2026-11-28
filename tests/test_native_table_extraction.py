
import fitz


def main():

    pdf_path = input(
        "Enter PDF path: "
    ).strip().strip('"')

    page_number = int(
        input("Enter physical page number: ")
    )

    document = fitz.open(pdf_path)

    try:

        page = document[page_number - 1]

        print("\n========== NATIVE TABLE EXTRACTION ==========")

        finder = page.find_tables()

        print("Tables detected:", len(finder.tables))

        for table_index, table in enumerate(
            finder.tables,
            start=1
        ):

            print(f"\nTABLE {table_index}")
            print("Bounding box:", table.bbox)

            rows = table.extract()

            print("Rows:", len(rows))

            for row_index, row in enumerate(
                rows,
                start=1
            ):
                print(f"Row {row_index}: {row}")

    except Exception as error:

        print("Table extraction error:")
        print(type(error).__name__, error)

    finally:
        document.close()


if __name__ == "__main__":
    main()
