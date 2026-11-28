
from pathlib import Path
from collections import Counter
import math
import re

import chromadb
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"

COLLECTION_NAME = "pdf_documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_TOP_K = 10
SEMANTIC_MULTIPLIER = 4
RRF_K = 60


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
# QUERY EMBEDDING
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
# TEXT TOKENIZATION
# ---------------------------------------------------------

def tokenize(text: str) -> list:

    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    stopwords = {
        "the", "is", "a", "an", "of", "to", "and",
        "in", "on", "for", "under", "with", "what",
        "how", "does", "do", "are", "was", "were",
        "be", "by", "it", "this", "that"
    }

    words = [
        word for word in words
        if word not in stopwords
    ]

    # Include adjacent word pairs.
    # Example: ["sum", "insured"] -> "sum_insured"
    bigrams = [
        words[i] + "_" + words[i + 1]
        for i in range(len(words) - 1)
    ]

    return words + bigrams


# ---------------------------------------------------------
# BM25 KEYWORD SEARCH
# ---------------------------------------------------------

def keyword_search(query: str, documents: list[dict]) -> list[dict]:

    query_terms = tokenize(query)

    if not query_terms or not documents:
        return []

    total_docs = len(documents)

    tokenized_documents = [
        tokenize(item["text"])
        for item in documents
    ]

    document_lengths = [
        len(tokens) for tokens in tokenized_documents
    ]

    average_length = (
        sum(document_lengths) / total_docs
        if total_docs else 0
    )

    document_frequency = Counter()

    for tokens in tokenized_documents:
        document_frequency.update(set(tokens))

    k1 = 1.5
    b = 0.75

    scored_documents = []

    for index, item in enumerate(documents):

        frequencies = Counter(tokenized_documents[index])
        document_length = document_lengths[index]

        score = 0.0

        for term in query_terms:

            frequency = frequencies.get(term, 0)

            if frequency == 0:
                continue

            df = document_frequency.get(term, 0)

            idf = math.log(
                1 + (
                    total_docs - df + 0.5
                ) / (df + 0.5)
            )

            denominator = frequency + k1 * (
                1 - b + b * document_length /
                max(average_length, 1)
            )

            score += idf * (
                frequency * (k1 + 1)
            ) / denominator

        if score > 0:

            result = item.copy()
            result["keyword_score"] = score

            scored_documents.append(result)

    scored_documents.sort(
        key=lambda item: item["keyword_score"],
        reverse=True
    )

    return scored_documents


# ---------------------------------------------------------
# METADATA CONVERSION
# ---------------------------------------------------------

def build_chunk(
    chunk_id,
    document,
    metadata,
    distance=None
):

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

    return {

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

        "distance": (
            float(distance)
            if distance is not None
            else 1.0
        ),

        "matched_by_semantic": False,
        "matched_by_keyword": False

    }


# ---------------------------------------------------------
# REMOVE FULLY DUPLICATED PASSAGES
# ---------------------------------------------------------

def normalize_text(text: str) -> str:

    return " ".join(text.lower().split())


def remove_duplicate_chunks(chunks: list[dict]) -> list[dict]:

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

            if (
                current_text in existing_text
                and existing["retrieval_score"]
                >= current["retrieval_score"]
                and len(existing_text) > len(current_text)
            ):
                duplicate = True
                break

        if not duplicate:
            kept.append(current)

    return kept


# ---------------------------------------------------------
# MERGE ADJACENT CHUNKS
# ---------------------------------------------------------

def merge_chunk_text(first_text: str, second_text: str) -> str:

    first = first_text.rstrip()
    second = second_text.lstrip()

    max_overlap = min(len(first), len(second))

    for overlap_length in range(max_overlap, 39, -1):

        if first[-overlap_length:] == second[:overlap_length]:

            return (
                first + second[overlap_length:]
            ).strip()

    return first + "\n\n" + second


def merge_adjacent_chunks(chunks: list[dict]) -> list[dict]:

    if not chunks:
        return []

    ordered = sorted(
        chunks,
        key=lambda item: (
            item.get("document_id") or "",
            item.get("source_file") or "",
            item.get("chunk_index")
            if item.get("chunk_index") is not None
            else -1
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
            previous.get("chunk_index") is not None
            and current.get("chunk_index")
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

            all_pages = list(dict.fromkeys(
                previous.get("page_numbers", [])
                + current.get("page_numbers", [])
            ))

            previous["page_numbers"] = [
                page for page in all_pages
                if page is not None
            ]

            if previous["page_numbers"]:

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

            previous["retrieval_score"] = max(
                previous["retrieval_score"],
                current["retrieval_score"]
            )

            previous["matched_by_semantic"] = (
                previous["matched_by_semantic"]
                or current["matched_by_semantic"]
            )

            previous["matched_by_keyword"] = (
                previous["matched_by_keyword"]
                or current["matched_by_keyword"]
            )

        else:
            merged.append(current.copy())

    return merged


# ---------------------------------------------------------
# HYBRID RETRIEVAL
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

    # ---------------------------------------------
    # 1. SEMANTIC SEARCH
    # ---------------------------------------------

    query_embedding = create_query_embedding(query)

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(
            top_k * SEMANTIC_MULTIPLIER,
            total_vectors
        ),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    semantic_documents = (
        semantic_results.get("documents", [[]])[0]
    )

    semantic_metadatas = (
        semantic_results.get("metadatas", [[]])[0]
    )

    semantic_distances = (
        semantic_results.get("distances", [[]])[0]
    )

    semantic_ids = semantic_results.get("ids", [[]])[0]

    semantic_chunks = []

    for rank, values in enumerate(
        zip(
            semantic_ids,
            semantic_documents,
            semantic_metadatas,
            semantic_distances
        ),
        start=1
    ):

        chunk_id, document, metadata, distance = values

        if not document:
            continue

        chunk = build_chunk(
            chunk_id,
            document,
            metadata,
            distance
        )

        chunk["matched_by_semantic"] = True

        chunk["semantic_rank"] = rank

        chunk["retrieval_score"] = (
            1.0 / (RRF_K + rank)
        )

        semantic_chunks.append(chunk)

    # ---------------------------------------------
    # 2. GET ALL CHUNKS FOR KEYWORD SEARCH
    # ---------------------------------------------

    all_results = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    all_ids = all_results.get("ids", [])
    all_documents = all_results.get("documents", [])
    all_metadatas = all_results.get("metadatas", [])

    all_chunks = []

    for chunk_id, document, metadata in zip(
        all_ids,
        all_documents,
        all_metadatas
    ):

        if not document:
            continue

        all_chunks.append(
            build_chunk(
                chunk_id,
                document,
                metadata
            )
        )

    # ---------------------------------------------
    # 3. KEYWORD SEARCH
    # ---------------------------------------------

    keyword_chunks = keyword_search(
        query,
        all_chunks
    )

    keyword_chunks = keyword_chunks[
        :min(top_k * SEMANTIC_MULTIPLIER, total_vectors)
    ]

    # ---------------------------------------------
    # 4. RECIPROCAL RANK FUSION
    # ---------------------------------------------

    combined = {}

    for chunk in semantic_chunks:

        chunk_id = chunk["chunk_id"]

        combined[chunk_id] = chunk

    for rank, keyword_chunk in enumerate(
        keyword_chunks,
        start=1
    ):

        chunk_id = keyword_chunk["chunk_id"]

        keyword_score = (
            1.0 / (RRF_K + rank)
        )

        if chunk_id in combined:

            combined[chunk_id]["retrieval_score"] += (
                keyword_score
            )

            combined[chunk_id]["matched_by_keyword"] = True

            combined[chunk_id]["keyword_score"] = (
                keyword_chunk["keyword_score"]
            )

        else:

            keyword_chunk["matched_by_keyword"] = True

            keyword_chunk["keyword_rank"] = rank

            keyword_chunk["retrieval_score"] = keyword_score

            combined[chunk_id] = keyword_chunk

    retrieved_chunks = list(combined.values())

    # ---------------------------------------------
    # 5. SORT COMBINED RESULTS
    # ---------------------------------------------

    retrieved_chunks.sort(
        key=lambda item: item["retrieval_score"],
        reverse=True
    )

    # ---------------------------------------------
    # 6. REMOVE DUPLICATES
    # ---------------------------------------------

    unique_chunks = remove_duplicate_chunks(
        retrieved_chunks
    )

    # ---------------------------------------------
    # 7. MERGE ADJACENT CHUNKS
    # ---------------------------------------------

    final_chunks = merge_adjacent_chunks(
        unique_chunks
    )

    final_chunks.sort(
        key=lambda item: item["retrieval_score"],
        reverse=True
    )

    return final_chunks[:top_k]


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
