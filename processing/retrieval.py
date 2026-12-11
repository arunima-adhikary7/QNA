
import hashlib
import re
import time
from collections import defaultdict

import numpy as np

from redis.commands.search.query import Query

from processing.vector_store import (
    get_redis_client,
    ensure_vector_index,
    INDEX_NAME,
)

from processing.embedding_model import encode_texts


# =========================================================
# CONFIGURATION
# =========================================================

DEFAULT_TOP_K = 8

SEMANTIC_MULTIPLIER = 8
BM25_MULTIPLIER = 8

MAX_CANDIDATES = 60
MIN_CANDIDATES = 20

RRF_K = 60

CHUNK_KEY_PREFIX = "pdf:chunk:"

MAX_ADJACENT_CHUNKS = 0

# Generic ranking weights. These are algorithm parameters,
# not document-specific keywords or answer rules.
TEXT_OVERLAP_WEIGHT = 0.015
PHRASE_MATCH_WEIGHT = 0.025


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    text = str(text or "").casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    """
    Generic tokenization.

    No manually maintained stopword list.
    No domain-specific vocabulary.
    """

    return re.findall(
        r"\b[a-z0-9]+(?:[-'][a-z0-9]+)*\b",
        normalize_text(text),
    )


def unique_tokens(text):
    return list(dict.fromkeys(tokenize(text)))


def text_overlap_score(query, document):
    """
    Calculate generic query-term coverage.

    This is only a small reranking signal. Semantic search
    and BM25 remain the primary retrieval methods.
    """

    query_terms = set(tokenize(query))
    document_terms = set(tokenize(document))

    if not query_terms or not document_terms:
        return 0.0

    matched = query_terms.intersection(document_terms)

    return len(matched) / len(query_terms)


def phrase_match_score(query, document):
    query = normalize_text(query)
    document = normalize_text(document)

    if len(query) < 4:
        return 0.0

    return 1.0 if query in document else 0.0


# =========================================================
# QUERY EMBEDDING
# =========================================================

def create_query_embedding(query):
    embeddings = encode_texts([query])

    # Safely handle None and empty embedding results.
    if embeddings is None or len(embeddings) == 0:
        raise ValueError(
            "The embedding model returned no query embedding."
        )

    embedding = np.asarray(
        embeddings[0],
        dtype=np.float32,
    )

    if embedding.ndim != 1:
        raise ValueError(
            "Query embedding must be one-dimensional."
        )

    if embedding.size == 0:
        raise ValueError(
            "Query embedding is empty."
        )

    if not np.all(np.isfinite(embedding)):
        raise ValueError(
            "Query embedding contains invalid values."
        )

    return embedding

# =========================================================
# REDIS VALUE HELPERS
# =========================================================

def decode_value(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace",
        )

    return value


def safe_float(value):
    value = decode_value(value)

    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def parse_number_list(value):
    value = decode_value(value)

    if not value:
        return []

    if isinstance(value, (list, tuple)):
        items = value
    else:
        items = str(value).split(",")

    result = []

    for item in items:
        try:
            result.append(int(float(item)))
        except (ValueError, TypeError):
            continue

    return list(dict.fromkeys(result))


def optional_int(value):
    value = decode_value(value)

    if value is None:
        return None

    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


# =========================================================
# CHUNK CONSTRUCTION
# =========================================================

def build_chunk(
    chunk_id,
    document,
    metadata,
    distance=None,
    bm25_score=None,
):
    metadata = metadata or {}

    sides_value = decode_value(
        metadata.get("sides", "")
    )

    if isinstance(sides_value, (list, tuple)):
        sides = [
            str(item).strip()
            for item in sides_value
            if str(item).strip()
        ]
    elif sides_value:
        sides = [
            item.strip()
            for item in str(sides_value).split(",")
            if item.strip()
        ]
    else:
        sides = []

    return {
        "chunk_id": decode_value(chunk_id),

        "document_id": decode_value(
            metadata.get("document_id")
        ),

        "text": decode_value(document) or "",

        "source_file": decode_value(
            metadata.get("source_file")
        ),

        "physical_page_number": optional_int(
            metadata.get("physical_page_number")
        ),

        "page_numbers": parse_number_list(
            metadata.get("page_numbers", "")
        ),

        "logical_page_numbers": parse_number_list(
            metadata.get("logical_page_numbers", "")
        ),

        "sides": sides,

        "start_page": optional_int(
            metadata.get("start_page")
        ),

        "end_page": optional_int(
            metadata.get("end_page")
        ),

        "chunk_index": optional_int(
            metadata.get("chunk_index")
        ),

        "character_count": optional_int(
            metadata.get("character_count")
        ),

        "distance": safe_float(distance),

        "bm25_score": safe_float(bm25_score),

        "matched_by_semantic": False,
        "matched_by_bm25": False,
        "matched_by_adjacent": False,

        "match_score": 0.0,
        "rrf_score": 0.0,
    }


def redis_document_to_chunk(
    doc,
    distance=None,
    bm25_score=None,
):
    metadata = {
        "document_id": getattr(
            doc, "document_id", None
        ),

        "source_file": getattr(
            doc, "source_file", None
        ),

        "physical_page_number": getattr(
            doc, "physical_page_number", None
        ),

        "page_numbers": getattr(
            doc, "page_numbers", ""
        ),

        "logical_page_numbers": getattr(
            doc, "logical_page_numbers", ""
        ),

        "sides": getattr(
            doc, "sides", ""
        ),

        "start_page": getattr(
            doc, "start_page", None
        ),

        "end_page": getattr(
            doc, "end_page", None
        ),

        "chunk_index": getattr(
            doc, "chunk_index", None
        ),

        "character_count": getattr(
            doc, "character_count", None
        ),
    }

    return build_chunk(
        chunk_id=getattr(doc, "id", None),
        document=getattr(doc, "text", ""),
        metadata=metadata,
        distance=distance,
        bm25_score=bm25_score,
    )


# =========================================================
# REDIS RETURN FIELDS
# =========================================================

def get_return_fields():
    return [
        "text",
        "document_id",
        "source_file",
        "physical_page_number",
        "page_numbers",
        "logical_page_numbers",
        "sides",
        "start_page",
        "end_page",
        "chunk_index",
        "character_count",
    ]


# =========================================================
# SEMANTIC VECTOR SEARCH
# =========================================================

def semantic_vector_search(query, top_k):
    start = time.perf_counter()

    client = get_redis_client()

    query_embedding = create_query_embedding(query)

    vector_bytes = query_embedding.tobytes()

    search_expression = (
        f"*=>[KNN {top_k} @embedding "
        f"$vector AS vector_distance]"
    )

    redis_query = (
        Query(search_expression)
        .sort_by("vector_distance")
        .return_fields(
            *get_return_fields(),
            "vector_distance",
        )
        .paging(0, top_k)
        .dialect(2)
    )

    results = client.ft(INDEX_NAME).search(
        redis_query,
        query_params={
            "vector": vector_bytes,
        },
    )

    chunks = []

    for doc in results.docs:
        chunk = redis_document_to_chunk(
            doc,
            distance=getattr(
                doc,
                "vector_distance",
                None,
            ),
        )

        if chunk["text"].strip():
            chunk["matched_by_semantic"] = True
            chunks.append(chunk)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"[RETRIEVAL] Semantic search: "
        f"{elapsed:.2f} ms | Results: {len(chunks)}"
    )

    return chunks


# =========================================================
# GENERIC BM25 QUERY
# =========================================================

def build_bm25_query(query):
    """
    Build a Redis full-text query from the user's actual
    query terms.

    Terms are extracted algorithmically. There is no
    domain-specific vocabulary or stopword list.
    """

    terms = unique_tokens(query)

    if not terms:
        return None

    # Tokenization has already restricted terms to
    # alphanumeric words, avoiding Redis query operators.
    terms = [
        term
        for term in terms
        if len(term) > 1
    ]

    if not terms:
        return None

    return "@text:(" + "|".join(terms) + ")"


# =========================================================
# BM25 TEXT SEARCH
# =========================================================

def bm25_text_search(query, top_k):
    start = time.perf_counter()

    client = get_redis_client()

    bm25_query_string = build_bm25_query(query)

    if not bm25_query_string:
        print(
            "[RETRIEVAL] BM25 skipped: "
            "query contains no searchable terms."
        )
        return []

    redis_query = (
        Query(bm25_query_string)
        .with_scores()
        .return_fields(
            *get_return_fields(),
        )
        .paging(0, top_k)
        .dialect(2)
    )

    try:
        results = client.ft(INDEX_NAME).search(
            redis_query
        )
    except Exception as exc:
        # Semantic retrieval can still work if the
        # full-text query fails.
        print(
            "[RETRIEVAL] BM25 search failed: "
            f"{exc}"
        )
        return []

    chunks = []

    for doc in results.docs:
        chunk = redis_document_to_chunk(
            doc,
            bm25_score=getattr(
                doc,
                "score",
                None,
            ),
        )

        if chunk["text"].strip():
            chunk["matched_by_bm25"] = True
            chunks.append(chunk)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"[RETRIEVAL] BM25 search: "
        f"{elapsed:.2f} ms | Results: {len(chunks)}"
    )

    return chunks


# =========================================================
# DUPLICATE REMOVAL
# =========================================================

def remove_duplicate_chunks(chunks):
    unique_chunks = {}

    for chunk in chunks:
        text = normalize_text(
            chunk.get("text", "")
        )

        if not text:
            continue

        document_id = (
            chunk.get("document_id")
            or chunk.get("source_file")
            or ""
        )

        key = (document_id, text)

        if key not in unique_chunks:
            unique_chunks[key] = chunk.copy()
            continue

        existing = unique_chunks[key]

        existing["matched_by_semantic"] = (
            existing.get("matched_by_semantic", False)
            or chunk.get("matched_by_semantic", False)
        )

        existing["matched_by_bm25"] = (
            existing.get("matched_by_bm25", False)
            or chunk.get("matched_by_bm25", False)
        )

        old_distance = existing.get("distance")
        new_distance = chunk.get("distance")

        if new_distance is not None:
            if (
                old_distance is None
                or new_distance < old_distance
            ):
                existing["distance"] = new_distance

        old_bm25 = existing.get("bm25_score")
        new_bm25 = chunk.get("bm25_score")

        if new_bm25 is not None:
            if (
                old_bm25 is None
                or new_bm25 > old_bm25
            ):
                existing["bm25_score"] = new_bm25

    return list(unique_chunks.values())


# =========================================================
# RECIPROCAL RANK FUSION
# =========================================================

def reciprocal_rank_fusion(result_lists):
    """
    Combine independently ranked search results.

    A chunk appearing in both semantic and BM25 results
    receives a stronger combined ranking.
    """

    fused_scores = defaultdict(float)
    chunks_by_id = {}

    for result_list in result_lists:
        for rank, chunk in enumerate(
            result_list,
            start=1,
        ):
            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                continue

            fused_scores[chunk_id] += (
                1.0 / (RRF_K + rank)
            )

            if chunk_id not in chunks_by_id:
                chunks_by_id[chunk_id] = chunk.copy()
            else:
                existing = chunks_by_id[chunk_id]

                existing["matched_by_semantic"] = (
                    existing.get("matched_by_semantic", False)
                    or chunk.get("matched_by_semantic", False)
                )

                existing["matched_by_bm25"] = (
                    existing.get("matched_by_bm25", False)
                    or chunk.get("matched_by_bm25", False)
                )

                old_distance = existing.get("distance")
                new_distance = chunk.get("distance")

                if new_distance is not None:
                    if (
                        old_distance is None
                        or new_distance < old_distance
                    ):
                        existing["distance"] = new_distance

                old_bm25 = existing.get("bm25_score")
                new_bm25 = chunk.get("bm25_score")

                if new_bm25 is not None:
                    if (
                        old_bm25 is None
                        or new_bm25 > old_bm25
                    ):
                        existing["bm25_score"] = new_bm25

    ranked = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    results = []

    for chunk_id, score in ranked:
        chunk = chunks_by_id[chunk_id].copy()

        chunk["rrf_score"] = score
        chunk["match_score"] = score

        results.append(chunk)

    return results


# =========================================================
# GENERIC HYBRID RERANKING
# =========================================================

def hybrid_rerank(query, chunks):
    """
    Rerank using generic text overlap and exact phrase
    matching, while preserving the hybrid RRF score.

    Semantic similarity and BM25 remain the main signals.
    """

    start = time.perf_counter()

    for chunk in chunks:
        text = chunk.get("text", "")

        overlap = text_overlap_score(
            query,
            text,
        )

        phrase = phrase_match_score(
            query,
            text,
        )

        bonus = (
            overlap * TEXT_OVERLAP_WEIGHT
            + phrase * PHRASE_MATCH_WEIGHT
        )

        rrf_score = float(
            chunk.get("rrf_score", 0.0)
        )

        chunk["text_overlap_score"] = overlap
        chunk["phrase_match_score"] = phrase
        chunk["text_bonus"] = bonus

        chunk["match_score"] = (
            rrf_score + bonus
        )

    chunks.sort(
        key=lambda item: item.get(
            "match_score", 0.0
        ),
        reverse=True,
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"[RETRIEVAL] Generic reranking: "
        f"{elapsed:.2f} ms"
    )

    return chunks


# =========================================================
# ADJACENT CHUNK RETRIEVAL
# =========================================================

def get_document_key_prefix(document_id):
    safe_document_id = hashlib.sha256(
        str(document_id).encode("utf-8")
    ).hexdigest()[:20]

    return f"{CHUNK_KEY_PREFIX}{safe_document_id}:"


def get_adjacent_chunk(
    client,
    document_id,
    chunk_index,
):
    prefix = get_document_key_prefix(document_id)

    chunk_id = f"{document_id}_{chunk_index}"

    redis_key = prefix + chunk_id

    metadata = client.hgetall(redis_key)

    if not metadata:
        return None

    decoded = {
        decode_value(field): decode_value(value)
        for field, value in metadata.items()
    }

    text = decoded.get("text", "")

    if not text or not str(text).strip():
        return None

    chunk = build_chunk(
        chunk_id=redis_key,
        document=text,
        metadata=decoded,
    )

    chunk["matched_by_adjacent"] = True

    return chunk


def include_adjacent_chunks(chunks):
    """
    Retrieve neighbouring chunks from the same document.

    This helps when an answer crosses a chunk boundary.
    """

    if not chunks:
        return chunks

    client = get_redis_client()

    result = []
    added_ids = set()

    for chunk in chunks:
        chunk_id = str(
            chunk.get("chunk_id")
        )

        if chunk_id not in added_ids:
            result.append(chunk)
            added_ids.add(chunk_id)

        document_id = chunk.get("document_id")
        chunk_index = chunk.get("chunk_index")

        if document_id is None or chunk_index is None:
            continue

        try:
            chunk_index = int(chunk_index)
        except (ValueError, TypeError):
            continue

        for offset in range(
            -MAX_ADJACENT_CHUNKS,
            MAX_ADJACENT_CHUNKS + 1,
        ):
            if offset == 0:
                continue

            adjacent_index = chunk_index + offset

            if adjacent_index < 0:
                continue

            adjacent = get_adjacent_chunk(
                client=client,
                document_id=document_id,
                chunk_index=adjacent_index,
            )

            if not adjacent:
                continue

            adjacent_id = str(
                adjacent.get("chunk_id")
            )

            if adjacent_id in added_ids:
                continue

            result.append(adjacent)
            added_ids.add(adjacent_id)

            print(
                "[RETRIEVAL] Added adjacent chunk: "
                f"{adjacent_index}"
            )

    return result


# =========================================================
# MAIN HYBRID SEARCH
# =========================================================

def hybrid_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:

    total_start = time.perf_counter()

    query = str(query or "").strip()

    if not query:
        raise ValueError(
            "Search query cannot be empty."
        )

    if top_k < 1 or top_k > 20:
        raise ValueError(
            "top_k must be between 1 and 20."
        )

    # -----------------------------------------------------
    # 1. Ensure the existing Redis index is available
    # -----------------------------------------------------

    index_start = time.perf_counter()

    ensure_vector_index()

    index_time = (
        time.perf_counter() - index_start
    ) * 1000

    # -----------------------------------------------------
    # 2. Determine candidate pool
    # -----------------------------------------------------

    candidate_k = min(
        max(
            top_k * SEMANTIC_MULTIPLIER,
            MIN_CANDIDATES,
        ),
        MAX_CANDIDATES,
    )

    bm25_candidate_k = min(
        max(
            top_k * BM25_MULTIPLIER,
            MIN_CANDIDATES,
        ),
        MAX_CANDIDATES,
    )

    # -----------------------------------------------------
    # 3. Semantic retrieval
    # -----------------------------------------------------

    semantic_chunks = semantic_vector_search(
        query=query,
        top_k=candidate_k,
    )

    # -----------------------------------------------------
    # 4. BM25 retrieval
    # -----------------------------------------------------

    bm25_chunks = bm25_text_search(
        query=query,
        top_k=bm25_candidate_k,
    )

    # -----------------------------------------------------
    # 5. Reciprocal Rank Fusion
    # -----------------------------------------------------

    fusion_start = time.perf_counter()

    fused_chunks = reciprocal_rank_fusion(
        [
            semantic_chunks,
            bm25_chunks,
        ]
    )

    fusion_time = (
        time.perf_counter() - fusion_start
    ) * 1000

    # -----------------------------------------------------
    # 6. Remove duplicates
    # -----------------------------------------------------

    unique_chunks = remove_duplicate_chunks(
        fused_chunks
    )

    # -----------------------------------------------------
    # 7. Generic reranking
    # -----------------------------------------------------

    ranked_chunks = hybrid_rerank(
        query=query,
        chunks=unique_chunks,
    )

    # -----------------------------------------------------
    # 8. Select final results
    # -----------------------------------------------------

    final_chunks = ranked_chunks[:top_k]

    # -----------------------------------------------------
    # 9. Recover neighbouring chunks
    # -----------------------------------------------------

    if final_chunks:
        final_chunks = include_adjacent_chunks(
            final_chunks
        )

        final_chunks = remove_duplicate_chunks(
            final_chunks
        )

    # -----------------------------------------------------
    # 10. Performance summary
    # -----------------------------------------------------

    total_time = (
        time.perf_counter() - total_start
    ) * 1000

    print(
        "\n========== HYBRID SEARCH SUMMARY =========="
    )

    print(
        f"[RETRIEVAL] Index check: "
        f"{index_time:.2f} ms"
    )

    print(
        f"[RETRIEVAL] Semantic candidates: "
        f"{len(semantic_chunks)}"
    )

    print(
        f"[RETRIEVAL] BM25 candidates: "
        f"{len(bm25_chunks)}"
    )

    print(
        f"[RETRIEVAL] Fused candidates: "
        f"{len(fused_chunks)}"
    )

    print(
        f"[RETRIEVAL] Unique candidates: "
        f"{len(unique_chunks)}"
    )

    print(
        f"[RETRIEVAL] Final chunks: "
        f"{len(final_chunks)}"
    )

    print(
        f"[RETRIEVAL] RRF fusion: "
        f"{fusion_time:.2f} ms"
    )

    print(
        f"[RETRIEVAL] Total retrieval: "
        f"{total_time:.2f} ms"
    )

    print("\n[RETRIEVAL] Final ranking:")

    for rank, chunk in enumerate(
        final_chunks,
        start=1,
    ):
        print(
            f"{rank}. "
            f"chunk={chunk.get('chunk_id')} | "
            f"score={chunk.get('match_score', 0):.5f} | "
            f"overlap={chunk.get('text_overlap_score', 0):.3f} | "
            f"semantic={chunk.get('matched_by_semantic')} | "
            f"bm25={chunk.get('matched_by_bm25')} | "
            f"pages={chunk.get('page_numbers', [])}"
        )

    print(
        "============================================\n"
    )

    return final_chunks


# =========================================================
# BACKWARD-COMPATIBLE FUNCTION NAMES
# =========================================================

def semantic_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:

    return hybrid_search(
        query=query,
        top_k=top_k,
    )


def search_similar_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:

    return hybrid_search(
        query=query,
        top_k=top_k,
    )
