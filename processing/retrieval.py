
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"

COLLECTION_NAME = "pdf_documents"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_TOP_K = 5


# ---------------------------------------------------------
# LAZY INITIALIZATION
# ---------------------------------------------------------

_embedding_model = None
_chroma_client = None
_collection = None


def get_embedding_model():

    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(MODEL_NAME)

    return _embedding_model


def get_collection():

    global _chroma_client, _collection

    if _collection is None:

        _chroma_client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR)
        )

        _collection = _chroma_client.get_collection(
            name=COLLECTION_NAME
        )

    return _collection


# ---------------------------------------------------------
# CREATE QUERY EMBEDDING
# ---------------------------------------------------------

def create_query_embedding(query: str) -> list:

    model = get_embedding_model()

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.tolist()


# ---------------------------------------------------------
# NORMALIZE TEXT FOR DUPLICATE DETECTION
# ---------------------------------------------------------

def normalize_text(text: str) -> str:

    return " ".join(text.lower().split())


# ---------------------------------------------------------
# REMOVE FULLY DUPLICATED PASSAGES
# ---------------------------------------------------------

def remove_duplicate_chunks(chunks: list[dict]) -> list[dict]:

    """
    Removes a chunk when its complete text is already
    contained in a stronger retrieved chunk.

    Does not remove partially overlapping chunks.
    """

    kept = []

    for current in chunks:

        current_text = normalize_text(current["text"])

        if not current_text:
            continue

        duplicate = False

        for existing in chunks:

            if current["chunk_id"] == existing["chunk_id"]:
                continue

            existing_text = normalize_text(existing["text"])

            # Only discard if another result contains
            # the complete current passage and is stronger.
            if (
                current_text in existing_text
                and existing["distance"] <= current["distance"]
                and len(existing_text) > len(current_text)
            ):
                duplicate = True
                break

        if not duplicate:
            kept.append(current)

    return kept


# ---------------------------------------------------------
# MERGE OVERLAPPING ADJACENT CHUNKS
# ---------------------------------------------------------

def merge_chunk_text(first_text: str, second_text: str) -> str:

    """
    Merges two adjacent chunks without repeating their
    overlapping text.
    """

    first = first_text.rstrip()
    second = second_text.lstrip()

    max_overlap = min(len(first), len(second))

    # Search for the longest suffix/prefix overlap.
    for overlap_length in range(max_overlap, 39, -1):

        if first[-overlap_length:] == second[:overlap_length]:

            return (
                first + second[overlap_length:]
            ).strip()

    # If no meaningful overlap is found, preserve both.
    return first + "\n\n" + second


def merge_adjacent_chunks(chunks: list[dict]) -> list[dict]:

    """
    Merges adjacent chunk indices from the same document.

    For example:
    chunk 4 + chunk 5 -> one combined context passage.
    """

    if not chunks:
        return []

    ordered = sorted(
        chunks,
        key=lambda item: (
            item.get("document_id") or "",
            item.get("source_file") or "",
            item.get("chunk_index", 0)
        )
    )

    merged = []

    for current in ordered:

        if not merged:
            merged.append(current.copy())
            continue

        previous = merged[-1]

        same_document = (
            previous.get("document_id")
            == current.get("document_id")
        )

        adjacent_chunks = (
            current.get("chunk_index")
            == previous.get("chunk_index") + 1
        )

        if same_document and adjacent_chunks:

            previous["text"] = merge_chunk_text(
                previous["text"],
                current["text"]
            )

            previous["chunk_index_end"] = (
                current.get("chunk_index")
            )

            previous_pages = previous.get(
                "page_numbers",
                [previous.get("physical_page_number")]
            )

            current_pages = current.get(
                "page_numbers",
                [current.get("physical_page_number")]
            )

            all_pages = list(dict.fromkeys(
                previous_pages + current_pages
            ))

            previous["page_numbers"] = [
                page for page in all_pages if page is not None
            ]

            previous["start_page"] = min(
                previous["page_numbers"]
            )

            previous["end_page"] = max(
                previous["page_numbers"]
            )

            previous["distance"] = min(
                previous["distance"],
                current["distance"]
            )

        else:
            merged.append(current.copy())

    return merged


# ---------------------------------------------------------
# SEMANTIC SEARCH
# ---------------------------------------------------------

def semantic_search(
    query: str,
    top_k: int = DEFAULT_TOP_K
) -> list[dict]:

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if top_k < 1 or top_k > 20:
        raise ValueError("top_k must be between 1 and 20.")

    collection = get_collection()

    total_vectors = collection.count()

    if total_vectors == 0:
        return []

    query_embedding = create_query_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_vectors),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    retrieved_chunks = []

    for chunk_id, document, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances
    ):

        if not document:
            continue

        metadata = metadata or {}

        page_numbers = metadata.get("page_numbers", "")

        if isinstance(page_numbers, str):
            page_numbers = [
                int(page)
                for page in page_numbers.split(",")
                if page.strip().isdigit()
            ]

        if not page_numbers:

            page = metadata.get("physical_page_number")

            page_numbers = [page] if page is not None else []

        retrieved_chunks.append({

            "chunk_id": chunk_id,

            "document_id": metadata.get("document_id"),

            "text": document,

            "source_file": metadata.get("source_file"),

            "physical_page_number": metadata.get(
                "physical_page_number"
            ),

            "page_numbers": page_numbers,

            "start_page": metadata.get(
                "start_page",
                min(page_numbers) if page_numbers else None
            ),

            "end_page": metadata.get(
                "end_page",
                max(page_numbers) if page_numbers else None
            ),

            "chunk_index": metadata.get("chunk_index"),

            "distance": float(distance),

            "matched_by_semantic": True

        })

    # Lower cosine distance means a stronger match.
    retrieved_chunks.sort(
        key=lambda item: item["distance"]
    )

    # Remove completely duplicated passages.
    unique_chunks = remove_duplicate_chunks(
        retrieved_chunks
    )

    # Merge adjacent chunks while preserving their text.
    final_chunks = merge_adjacent_chunks(
        unique_chunks
    )

    return final_chunks


# ---------------------------------------------------------
# BACKWARD-COMPATIBLE FUNCTION NAME
# ---------------------------------------------------------

def search_similar_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K
) -> list[dict]:

    return semantic_search(
        query=query,
        top_k=top_k
    )
