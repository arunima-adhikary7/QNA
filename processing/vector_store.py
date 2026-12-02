
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import redis

from redis.commands.search.field import (
    TextField,
    TagField,
    NumericField,
    VectorField,
)
from redis.commands.search.index_definition import (
    IndexDefinition,
    IndexType,
)
from redis.exceptions import ResponseError

from processing.embedding_model import encode_texts


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIMENSION = 384

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 300

VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"
CHUNK_OUTPUT_DIR = PROJECT_ROOT / "parsed_output" / "chunks"

REDIS_HOST = "localhost"
REDIS_PORT = 6380

INDEX_NAME = "idx:pdf_chunks"
KEY_PREFIX = "pdf:chunk:"

BATCH_SIZE = 32

HNSW_M = 16
EF_CONSTRUCTION = 200


# ---------------------------------------------------------
# REDIS CONNECTION
# ---------------------------------------------------------

_redis_client = None


def get_redis_client():

    global _redis_client

    if _redis_client is None:

        client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            decode_responses=False,
            socket_connect_timeout=5,
            socket_timeout=10,
            health_check_interval=30,
        )

        client.ping()

        _redis_client = client

    return _redis_client


# ---------------------------------------------------------
# CREATE VECTOR INDEX
# ---------------------------------------------------------

def ensure_vector_index():

    client = get_redis_client()

    schema = [

        TextField("text"),

        TagField("document_id"),
        TagField("source_file"),

        NumericField("physical_page_number"),
        NumericField("start_page"),
        NumericField("end_page"),

        TagField("page_numbers"),
        TagField("logical_page_numbers"),
        TagField("sides"),

        NumericField("chunk_index"),
        NumericField("character_count"),

        VectorField(
            "embedding",
            "HNSW",
            {
                "TYPE": "FLOAT32",
                "DIM": MODEL_DIMENSION,
                "DISTANCE_METRIC": "COSINE",
                "M": HNSW_M,
                "EF_CONSTRUCTION": EF_CONSTRUCTION,
            },
        ),
    ]

    try:

        client.ft(INDEX_NAME).create_index(
            schema,
            definition=IndexDefinition(
                prefix=[KEY_PREFIX],
                index_type=IndexType.HASH,
            ),
        )

        print("Redis vector index created.")

    except ResponseError as error:

        if "already exists" in str(error).lower():
            print("Redis vector index already exists.")
        else:
            raise


# ---------------------------------------------------------
# LOAD CLEANED DOCUMENT
# ---------------------------------------------------------

def load_cleaned_document(json_path):

    json_path = Path(json_path)

    if not json_path.exists():
        raise FileNotFoundError(
            f"Cleaned JSON not found: {json_path}"
        )

    with open(json_path, "r", encoding="utf-8") as file:
        document = json.load(file)

    if not isinstance(document, dict):
        raise ValueError("Invalid cleaned document format.")

    return document


# ---------------------------------------------------------
# GET PAGE TEXT
# ---------------------------------------------------------

def get_page_text(page):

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
# GET DOCUMENT PAGES
# ---------------------------------------------------------

def get_document_pages(document):

    logical_pages = document.get("logical_pages")

    if isinstance(logical_pages, list) and logical_pages:
        return logical_pages

    physical_pages = document.get("pages")

    if isinstance(physical_pages, list):
        return physical_pages

    return []


# ---------------------------------------------------------
# PREPARE DOCUMENT TEXT
# ---------------------------------------------------------

def prepare_document_text(document):

    pages = get_document_pages(document)

    combined_text = []
    page_references = []

    current_position = 0

    for page in pages:

        page_text = get_page_text(page)

        if not page_text:
            continue

        if combined_text:

            combined_text.append("\n\n")
            current_position += 2

        start = current_position

        combined_text.append(page_text)

        current_position += len(page_text)

        end = current_position

        physical_page = page.get(
            "physical_page_number",
            page.get("page_number")
        )

        logical_page = page.get(
            "logical_page_number",
            page.get("logical_page")
        )

        side = page.get("side")

        page_references.append({

            "start": start,
            "end": end,

            "physical_page_number": physical_page,
            "logical_page_number": logical_page,
            "side": side,

        })

    return "".join(combined_text), page_references


# ---------------------------------------------------------
# SPLIT DOCUMENT INTO CHUNKS
# ---------------------------------------------------------

def split_document_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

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

            boundary = max(
                text.rfind("\n", start, end),
                text.rfind(" ", start, end),
            )

            if boundary > start + chunk_size // 2:
                end = boundary

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "start": start,
                "end": end,
            })

        if end >= text_length:
            break

        next_start = end - overlap

        # Avoid starting in the middle of a word.
        while (
            next_start < text_length
            and next_start > 0
            and not text[next_start - 1].isspace()
            and not text[next_start].isspace()
        ):
            next_start += 1

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


# ---------------------------------------------------------
# GET PAGE REFERENCES FOR A CHUNK
# ---------------------------------------------------------

def get_chunk_page_references(
    chunk_start,
    chunk_end,
    page_references
):

    matched = []

    for page in page_references:

        overlaps = (
            chunk_start < page["end"]
            and chunk_end > page["start"]
        )

        if overlaps:
            matched.append(page.copy())

    return matched


# ---------------------------------------------------------
# CREATE DOCUMENT CHUNKS
# ---------------------------------------------------------

def create_document_chunks(
    document,
    source_file
):

    text, page_references = prepare_document_text(document)

    if not text.strip():
        return []

    raw_chunks = split_document_text(text)

    document_id = hashlib.sha256(
        str(source_file).lower().encode("utf-8")
    ).hexdigest()[:20]

    chunks = []

    for index, raw_chunk in enumerate(raw_chunks):

        references = get_chunk_page_references(
            raw_chunk["start"],
            raw_chunk["end"],
            page_references,
        )

        physical_pages = list(dict.fromkeys(
            reference["physical_page_number"]
            for reference in references
            if reference["physical_page_number"] is not None
        ))

        logical_pages = list(dict.fromkeys(
            reference["logical_page_number"]
            for reference in references
            if reference["logical_page_number"] is not None
        ))

        sides = list(dict.fromkeys(
            reference["side"]
            for reference in references
            if reference["side"] is not None
        ))

        chunk_id = f"{document_id}_{index}"

        chunks.append({

            "chunk_id": chunk_id,

            "document_id": document_id,

            "source_file": str(source_file),

            "physical_page_number": (
                physical_pages[0] if physical_pages else None
            ),

            "start_page": (
                min(physical_pages) if physical_pages else None
            ),

            "end_page": (
                max(physical_pages) if physical_pages else None
            ),

            "page_numbers": physical_pages,

            "logical_page_numbers": logical_pages,

            "sides": sides,

            "page_references": references,

            "chunk_index": index,

            "text": raw_chunk["text"],

            "character_count": len(raw_chunk["text"]),

        })

    return chunks


# ---------------------------------------------------------
# SAVE CHUNKS AS JSON
# ---------------------------------------------------------

def save_chunks(chunks, source_file):

    CHUNK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    safe_name = Path(source_file).stem

    output_path = (
        CHUNK_OUTPUT_DIR
        / f"{safe_name}_chunks.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return output_path


# ---------------------------------------------------------
# REDIS KEY HELPERS
# ---------------------------------------------------------

def get_document_key_prefix(document_id):

    safe_document_id = hashlib.sha256(
        str(document_id).encode("utf-8")
    ).hexdigest()[:20]

    return f"{KEY_PREFIX}{safe_document_id}:"


def delete_document_vectors(document_id):

    client = get_redis_client()

    prefix = get_document_key_prefix(document_id)

    keys = list(
        client.scan_iter(
            match=f"{prefix}*",
            count=500,
        )
    )

    if keys:
        client.delete(*keys)

    return len(keys)


# ---------------------------------------------------------
# METADATA CONVERSION
# ---------------------------------------------------------

def metadata_to_redis(chunk):

    metadata = {

        "chunk_id": str(chunk["chunk_id"]),

        "document_id": str(chunk["document_id"]),

        "source_file": str(chunk["source_file"]),

        "text": str(chunk["text"]),

        "page_numbers": ",".join(
            str(value)
            for value in chunk.get("page_numbers", [])
            if value is not None
        ),

        "logical_page_numbers": ",".join(
            str(value)
            for value in chunk.get("logical_page_numbers", [])
            if value is not None
        ),

        "sides": ",".join(
            str(value)
            for value in chunk.get("sides", [])
            if value is not None
        ),

        "chunk_index": int(chunk["chunk_index"]),

        "character_count": int(chunk["character_count"]),

    }

    for field in (
        "physical_page_number",
        "start_page",
        "end_page",
    ):

        value = chunk.get(field)

        if value is not None:
            metadata[field] = int(value)

    return metadata


# ---------------------------------------------------------
# STORE EMBEDDINGS IN REDIS
# ---------------------------------------------------------

def store_embeddings(chunks, batch_size=BATCH_SIZE):

    if not chunks:
        return 0

    client = get_redis_client()

    ensure_vector_index()

    document_id = chunks[0]["document_id"]

    # Remove old vectors belonging to this document.
    deleted_count = delete_document_vectors(document_id)

    print(
        f"Deleted {deleted_count} previous vectors "
        f"for document {document_id}."
    )

    stored_count = 0

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        embeddings = encode_texts(texts)

        pipeline = client.pipeline(transaction=False)

        for chunk, embedding in zip(batch, embeddings):

            key_prefix = get_document_key_prefix(
                chunk["document_id"]
            )

            redis_key = (
                key_prefix + chunk["chunk_id"]
            )

            metadata = metadata_to_redis(chunk)

            metadata["embedding"] = (
                np.asarray(
                    embedding,
                    dtype=np.float32
                ).tobytes()
            )

            pipeline.hset(
                redis_key,
                mapping=metadata
            )

        pipeline.execute()

        stored_count += len(batch)

        print(
            f"Stored {stored_count}/{len(chunks)} chunks."
        )

    return stored_count


# ---------------------------------------------------------
# COMPLETE VECTOR PIPELINE
# ---------------------------------------------------------

def run_vector_pipeline(json_path):

    json_path = Path(json_path)

    document = load_cleaned_document(json_path)

    source_file = document.get(
        "filename",
        json_path.stem
    )

    chunks = create_document_chunks(
        document,
        source_file
    )

    if not chunks:

        return {
            "status": "failed",
            "message": "No usable text chunks found.",
            "chunks_created": 0,
            "vectors_stored": 0,
        }

    chunk_file = save_chunks(
        chunks,
        source_file
    )

    stored_count = store_embeddings(chunks)

    return {

        "status": "success",

        "source_file": str(source_file),

        "document_id": chunks[0]["document_id"],

        "chunks_created": len(chunks),

        "vectors_stored": stored_count,

        "chunk_output": str(chunk_file),

        "vector_database": "Redis Stack",

        "index_name": INDEX_NAME,

    }


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "json_path",
        help="Path to cleaned document JSON"
    )

    args = parser.parse_args()

    result = run_vector_pipeline(args.json_path)

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )
