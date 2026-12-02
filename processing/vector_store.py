
import argparse
import hashlib
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 300

VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"
CHUNK_OUTPUT_DIR = PROJECT_ROOT / "parsed_output" / "chunks"

COLLECTION_NAME = "pdf_documents"

BATCH_SIZE = 32


# ---------------------------------------------------------
# 1. LOAD CLEANED DOCUMENT
# ---------------------------------------------------------

def load_cleaned_document(json_path: str) -> dict:

    input_path = Path(json_path)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned JSON file not found: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as file:
        document = json.load(file)

    if not isinstance(document, dict):
        raise ValueError(
            "Input JSON must contain a JSON object."
        )

    logical_pages = document.get("logical_pages")
    physical_pages = document.get("pages")

    if not isinstance(logical_pages, list):
        logical_pages = []

    if not isinstance(physical_pages, list):
        physical_pages = []

    if not logical_pages and not physical_pages:
        raise ValueError(
            "Input JSON must contain either "
            "'logical_pages' or 'pages'."
        )

    return document


# ---------------------------------------------------------
# 2. GET PAGE TEXT
# ---------------------------------------------------------

def get_page_text(page: dict) -> str:

    """
    Return the best available text representation.

    Cleaned text is preferred when available.
    """

    for key in (
        "cleaned_text",
        "text",
        "original_text",
        "full_text",
        "extracted_text",
        "plain_text",
    ):

        value = page.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


# ---------------------------------------------------------
# 3. SELECT PAGE SOURCE
# ---------------------------------------------------------

def get_document_pages(document: dict) -> tuple[list, str]:

    """
    Prefer logical pages because they represent the
    separated reading order of two-page spreads.

    Fall back to physical pages if logical pages
    are unavailable.
    """

    logical_pages = document.get("logical_pages", [])

    if isinstance(logical_pages, list) and logical_pages:

        print(
            f"Using {len(logical_pages)} logical pages."
        )

        return logical_pages, "logical"

    physical_pages = document.get("pages", [])

    if isinstance(physical_pages, list) and physical_pages:

        print(
            "WARNING: Logical pages are unavailable. "
            "Using physical pages instead."
        )

        return physical_pages, "physical"

    raise ValueError(
        "No usable pages found in the document."
    )


# ---------------------------------------------------------
# 4. PREPARE COMPLETE DOCUMENT TEXT
# ---------------------------------------------------------

def prepare_document_text(
    document: dict
) -> tuple[str, list[dict]]:

    """
    Combine pages into one continuous document.

    Logical pages are preferred.

    Each page's character positions are recorded so that
    every chunk can retain its source-page metadata.

    Cross-page paragraphs can therefore remain together
    inside a chunk.
    """

    document_pages, page_type = get_document_pages(
        document
    )

    combined_parts = []
    page_positions = []

    current_position = 0

    for page_index, page in enumerate(document_pages):

        if not isinstance(page, dict):
            continue

        page_text = get_page_text(page)

        if not page_text:
            continue

        physical_page_number = page.get(
            "physical_page_number",
            page.get("page_number", page_index + 1)
        )

        logical_page_number = page.get(
            "logical_page_number"
        )

        side = page.get("side")

        separator = "\n\n" if combined_parts else ""

        current_position += len(separator)

        start_position = current_position
        end_position = start_position + len(page_text)

        combined_parts.append(page_text)

        page_positions.append({

            "physical_page_number": (
                int(physical_page_number)
                if physical_page_number is not None
                else None
            ),

            "logical_page_number": (
                int(logical_page_number)
                if logical_page_number is not None
                else None
            ),

            "side": (
                str(side)
                if side is not None
                else None
            ),

            "start": start_position,
            "end": end_position

        })

        current_position = end_position

    complete_text = "\n\n".join(combined_parts)

    if page_type == "logical":
        print("Document preparation: logical-page order")
    else:
        print("Document preparation: physical-page order")

    return complete_text, page_positions


# ---------------------------------------------------------
# 5. SPLIT COMPLETE DOCUMENT INTO OVERLAPPING CHUNKS
# ---------------------------------------------------------

def split_document_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[dict]:

    if not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than zero."
        )

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size."
        )

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(
            start + chunk_size,
            text_length
        )

        if end < text_length:

            search_start = (
                start + int(chunk_size * 0.65)
            )

            newline_position = text.rfind(
                "\n",
                search_start,
                end
            )

            space_position = text.rfind(
                " ",
                search_start,
                end
            )

            boundary = max(
                newline_position,
                space_position
            )

            if boundary > start:
                end = boundary

        chunk_text = text[start:end].strip()

        if chunk_text:

            chunks.append({

                "start": start,
                "end": end,
                "text": chunk_text

            })

        if end >= text_length:
            break

        next_start = max(
            start + 1,
            end - overlap
        )

        # Avoid beginning in the middle of a word.
        while (
            next_start < end
            and not text[next_start - 1].isspace()
            and not text[next_start].isspace()
        ):
            next_start += 1

        start = next_start

    return chunks


# ---------------------------------------------------------
# 6. FIND PAGE REFERENCES COVERED BY EACH CHUNK
# ---------------------------------------------------------

def get_chunk_page_references(
    chunk_start: int,
    chunk_end: int,
    page_positions: list[dict]
) -> list[dict]:

    references = []

    for page in page_positions:

        if (
            chunk_start < page["end"]
            and chunk_end > page["start"]
        ):

            references.append({

                "physical_page_number": (
                    page["physical_page_number"]
                ),

                "logical_page_number": (
                    page["logical_page_number"]
                ),

                "side": page["side"]

            })

    return references


# ---------------------------------------------------------
# 7. CREATE DOCUMENT CHUNKS
# ---------------------------------------------------------

def create_document_chunks(
    document: dict,
    source_name: str
) -> list[dict]:

    document_id = hashlib.sha256(
        source_name.encode("utf-8")
    ).hexdigest()[:16]

    complete_text, page_positions = prepare_document_text(
        document
    )

    if not complete_text:
        return []

    text_chunks = split_document_text(
        complete_text
    )

    chunks = []

    for chunk_index, chunk in enumerate(text_chunks):

        page_references = get_chunk_page_references(
            chunk["start"],
            chunk["end"],
            page_positions
        )

        if not page_references:
            continue

        physical_page_numbers = list(dict.fromkeys(
            reference["physical_page_number"]
            for reference in page_references
            if reference["physical_page_number"] is not None
        ))

        logical_page_numbers = list(dict.fromkeys(
            reference["logical_page_number"]
            for reference in page_references
            if reference["logical_page_number"] is not None
        ))

        sides = list(dict.fromkeys(
            reference["side"]
            for reference in page_references
            if reference["side"] is not None
        ))

        chunk_text = chunk["text"]

        chunk_id_source = (
            f"{document_id}|{chunk_index}|{chunk_text}"
        )

        chunk_id = hashlib.sha256(
            chunk_id_source.encode("utf-8")
        ).hexdigest()

        chunks.append({

            "chunk_id": chunk_id,

            "document_id": document_id,

            "source_file": source_name,

            # Backward-compatible physical page metadata.
            "physical_page_number": (
                physical_page_numbers[0]
                if physical_page_numbers
                else None
            ),

            "start_page": (
                physical_page_numbers[0]
                if physical_page_numbers
                else None
            ),

            "end_page": (
                physical_page_numbers[-1]
                if physical_page_numbers
                else None
            ),

            "page_numbers": physical_page_numbers,

            # New logical page metadata.
            "logical_page_numbers": logical_page_numbers,

            "sides": sides,

            "page_references": page_references,

            "chunk_index": chunk_index,

            "text": chunk_text,

            "character_count": len(chunk_text)

        })

    return chunks


# ---------------------------------------------------------
# 8. SAVE CHUNKS AS JSON
# ---------------------------------------------------------

def save_chunks(
    chunks: list[dict],
    source_name: str
) -> Path:

    CHUNK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        CHUNK_OUTPUT_DIR /
        f"{Path(source_name).stem}_chunks.json"
    )

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(

            {
                "source_file": source_name,

                "total_chunks": len(chunks),

                "chunk_size": CHUNK_SIZE,

                "chunk_overlap": CHUNK_OVERLAP,

                "chunking_strategy": (
                    "logical_document_level_cross_page"
                ),

                "chunks": chunks
            },

            file,

            ensure_ascii=False,

            indent=2

        )

    return output_path


# ---------------------------------------------------------
# 9. GENERATE EMBEDDINGS AND STORE IN CHROMADB
# ---------------------------------------------------------

def store_embeddings(
    chunks: list[dict],
    batch_size: int = BATCH_SIZE
) -> dict:

    if not chunks:
        raise ValueError(
            "No chunks available for embedding."
        )

    VECTOR_DB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        f"Loading embedding model: {MODEL_NAME}"
    )

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        metadata={
            "hnsw:space": "cosine"
        }

    )

    document_id = chunks[0]["document_id"]

    collection.delete(
        where={
            "document_id": document_id
        }
    )

    print(
        f"Removed previous vectors for document: {document_id}"
    )

    total_stored = 0

    for start in range(
        0,
        len(chunks),
        batch_size
    ):

        batch = chunks[
            start:start + batch_size
        ]

        texts = [
            item["text"]
            for item in batch
        ]

        embeddings = model.encode(

            texts,

            convert_to_numpy=True,

            normalize_embeddings=True,

            show_progress_bar=False

        )

        ids = [
            item["chunk_id"]
            for item in batch
        ]

        metadatas = []

        for item in batch:

            metadatas.append({

                "document_id": item["document_id"],

                "source_file": item["source_file"],

                "physical_page_number": (
                    item["physical_page_number"]
                    if item["physical_page_number"] is not None
                    else -1
                ),

                "start_page": (
                    item["start_page"]
                    if item["start_page"] is not None
                    else -1
                ),

                "end_page": (
                    item["end_page"]
                    if item["end_page"] is not None
                    else -1
                ),

                "page_numbers": ",".join(
                    str(page)
                    for page in item["page_numbers"]
                ),

                "logical_page_numbers": ",".join(
                    str(page)
                    for page in item["logical_page_numbers"]
                ),

                "sides": ",".join(
                    str(side)
                    for side in item["sides"]
                ),

                "chunk_index": item["chunk_index"],

                "character_count": item["character_count"]

            })

        collection.upsert(

            ids=ids,

            documents=texts,

            embeddings=embeddings.tolist(),

            metadatas=metadatas

        )

        total_stored += len(batch)

        print(
            f"Stored {total_stored}/{len(chunks)} chunks"
        )

    return {

        "collection": COLLECTION_NAME,

        "vector_database": str(VECTOR_DB_DIR),

        "total_chunks_stored": total_stored,

        "embedding_model": MODEL_NAME,

        "embedding_dimension": (
            model.get_sentence_embedding_dimension()
        )

    }


# ---------------------------------------------------------
# 10. RUN COMPLETE CHUNKING + EMBEDDING PIPELINE
# ---------------------------------------------------------

def run_vector_pipeline(json_path: str) -> dict:

    print("\n1. Loading cleaned document...")

    document = load_cleaned_document(
        json_path
    )

    source_name = (
        document.get("source_file")
        or document.get("filename")
        or document.get("document")
        or Path(json_path).stem
    )

    if not isinstance(source_name, str):
        source_name = Path(json_path).stem

    print("\n2. Preparing document text...")

    complete_text, page_positions = prepare_document_text(
        document
    )

    print(
        f"Combined text length: {len(complete_text)} characters"
    )

    print(
        f"Pages with text: {len(page_positions)}"
    )

    print("\n3. Creating cross-page chunks...")

    chunks = create_document_chunks(
        document,
        source_name
    )

    if not chunks:
        raise ValueError(
            "No chunks were created. "
            "Check the cleaned page text."
        )

    print(
        f"Created {len(chunks)} chunks."
    )

    print("\n4. Saving chunks for inspection...")

    chunks_path = save_chunks(
        chunks,
        source_name
    )

    print(
        f"Chunks saved to: {chunks_path}"
    )

    print("\n5. Generating embeddings and storing vectors...")

    storage_result = store_embeddings(
        chunks
    )

    _, page_type = get_document_pages(document)

    return {

        "source_file": source_name,

        "page_type_used": page_type,

        "total_pages": len(
            get_document_pages(document)[0]
        ),

        "pages_with_text": len(page_positions),

        "total_characters": len(complete_text),

        "total_chunks": len(chunks),

        "chunking_strategy": (
            "logical_document_level_cross_page"
            if page_type == "logical"
            else "physical_document_level_cross_page"
        ),

        "chunks_json": str(chunks_path),

        "storage": storage_result,

        "status": "completed"

    }


# ---------------------------------------------------------
# COMMAND LINE ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(
            "Create cross-page chunks, generate embeddings "
            "and store them in ChromaDB."
        )

    )

    parser.add_argument(

        "input_json",

        help="Path to the cleaned JSON document."

    )

    args = parser.parse_args()

    result = run_vector_pipeline(
        args.input_json
    )

    print("\n========== PIPELINE RESULT ==========")

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )
