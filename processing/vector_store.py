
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
        raise ValueError("Input JSON must contain a JSON object.")

    pages = document.get("pages")

    if not isinstance(pages, list):
        raise ValueError(
            "Input JSON must contain a 'pages' list."
        )

    return document


# ---------------------------------------------------------
# 2. PREPARE COMPLETE DOCUMENT TEXT
# ---------------------------------------------------------

def prepare_document_text(document: dict) -> tuple[str, list[dict]]:

    """
    Combines all page text into one continuous document.

    Also records the character positions belonging to each
    physical page so that chunks can retain page metadata.
    """

    combined_parts = []
    page_positions = []

    current_position = 0

    for page_index, page in enumerate(document["pages"]):

        page_number = page.get(
            "physical_page_number",
            page.get("page_number", page_index + 1)
        )

        page_text = page.get("cleaned_text")

        if page_text is None:
            page_text = page.get("text", "")

        if not isinstance(page_text, str):
            continue

        page_text = page_text.strip()

        if not page_text:
            continue

        # Separate pages without losing their text.
        separator = "\n\n" if combined_parts else ""

        current_position += len(separator)

        start_position = current_position
        end_position = start_position + len(page_text)

        combined_parts.append(page_text)

        page_positions.append({
            "page_number": int(page_number),
            "start": start_position,
            "end": end_position
        })

        current_position = end_position

    combined_text = "\n\n".join(combined_parts)

    return combined_text, page_positions


# ---------------------------------------------------------
# 3. SPLIT COMPLETE DOCUMENT INTO OVERLAPPING CHUNKS
# ---------------------------------------------------------

def split_document_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[dict]:

    if not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size."
        )

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        if end < text_length:

            # Prefer a paragraph or word boundary.
            search_start = start + int(chunk_size * 0.65)

            newline_position = text.rfind(
                "\n", search_start, end
            )

            space_position = text.rfind(
                " ", search_start, end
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
# 4. FIND PHYSICAL PAGES COVERED BY EACH CHUNK
# ---------------------------------------------------------

def get_chunk_page_numbers(
    chunk_start: int,
    chunk_end: int,
    page_positions: list[dict]
) -> list[int]:

    page_numbers = []

    for page in page_positions:

        # Check whether the chunk overlaps this page's text.
        if (
            chunk_start < page["end"]
            and chunk_end > page["start"]
        ):
            page_numbers.append(page["page_number"])

    return page_numbers


# ---------------------------------------------------------
# 5. CREATE DOCUMENT CHUNKS WITH PAGE METADATA
# ---------------------------------------------------------

def create_document_chunks(
    document: dict,
    source_name: str
) -> list[dict]:

    document_id = hashlib.sha256(
        source_name.encode("utf-8")
    ).hexdigest()[:16]

    # Combine all physical pages first.
    complete_text, page_positions = prepare_document_text(
        document
    )

    if not complete_text:
        return []

    # Split the complete document, not individual pages.
    text_chunks = split_document_text(complete_text)

    chunks = []

    for chunk_index, chunk in enumerate(text_chunks):

        page_numbers = get_chunk_page_numbers(
            chunk["start"],
            chunk["end"],
            page_positions
        )

        if not page_numbers:
            continue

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

            # Backward-compatible field:
            # The first physical page represented in this chunk.
            "physical_page_number": page_numbers[0],

            "start_page": page_numbers[0],

            "end_page": page_numbers[-1],

            "page_numbers": page_numbers,

            "chunk_index": chunk_index,

            "text": chunk_text,

            "character_count": len(chunk_text)

        })

    return chunks


# ---------------------------------------------------------
# 6. SAVE CHUNKS AS JSON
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
                "chunking_strategy": "document_level_cross_page",
                "chunks": chunks
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    return output_path


# ---------------------------------------------------------
# 7. GENERATE EMBEDDINGS AND STORE IN CHROMADB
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

    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # All chunks in this run belong to one document.
    document_id = chunks[0]["document_id"]

    # Remove previous chunks for this document.
    # This prevents outdated vectors remaining after re-vectorization.
    collection.delete(
        where={"document_id": document_id}
    )

    print(
        f"Removed previous vectors for document: {document_id}"
    )

    total_stored = 0

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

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

        metadatas = [

            {
                "document_id": item["document_id"],

                "source_file": item["source_file"],

                "physical_page_number": item["physical_page_number"],

                "start_page": item["start_page"],

                "end_page": item["end_page"],

                # Store as a string for simple Chroma metadata compatibility.
                "page_numbers": ",".join(
                    str(page)
                    for page in item["page_numbers"]
                ),

                "chunk_index": item["chunk_index"],

                "character_count": item["character_count"]
            }

            for item in batch
        ]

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
# 8. RUN COMPLETE CHUNKING + EMBEDDING PIPELINE
# ---------------------------------------------------------

def run_vector_pipeline(json_path: str) -> dict:

    print("\n1. Loading cleaned document...")

    document = load_cleaned_document(json_path)

    source_name = document.get(
        "document",
        Path(json_path).stem
    )

    if not isinstance(source_name, str):
        source_name = Path(json_path).stem

    print("\n2. Combining physical pages...")

    complete_text, page_positions = prepare_document_text(
        document
    )

    print(
        f"Combined text length: {len(complete_text)} characters"
    )

    print(
        f"Physical pages with text: {len(page_positions)}"
    )

    print("\n3. Creating cross-page chunks...")

    chunks = create_document_chunks(
        document,
        source_name
    )

    if not chunks:
        raise ValueError(
            "No chunks were created. Check the cleaned page text."
        )

    print(f"Created {len(chunks)} chunks.")

    print("\n4. Saving chunks for inspection...")

    chunks_path = save_chunks(
        chunks,
        source_name
    )

    print(f"Chunks saved to: {chunks_path}")

    print("\n5. Generating embeddings and storing vectors...")

    storage_result = store_embeddings(chunks)

    return {

        "source_file": source_name,

        "total_pages": len(document["pages"]),

        "pages_with_text": len(page_positions),

        "total_characters": len(complete_text),

        "total_chunks": len(chunks),

        "chunking_strategy": "document_level_cross_page",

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
