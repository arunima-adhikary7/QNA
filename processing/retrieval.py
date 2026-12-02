
import re
import time
import numpy as np

from collections import defaultdict
from difflib import SequenceMatcher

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

DEFAULT_TOP_K = 5

# Retrieve more candidates than the number finally returned.
SEMANTIC_MULTIPLIER = 4
BM25_MULTIPLIER = 4

MAX_CANDIDATES = 40

# Reciprocal Rank Fusion constant.
RRF_K = 60

MIN_FUZZY_RATIO = 0.88

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "to", "of", "for",
    "in", "on", "at", "by", "with", "and", "or",
    "as", "what", "which", "who", "when", "where",
    "how", "can", "could", "should", "would",
    "i", "we", "you", "they", "it", "this", "that",
    "all", "give", "list", "show", "tell", "explain",
    "please", "me", "my", "your", "their",
}


# =========================================================
# QUERY NORMALIZATION
# =========================================================

def normalize_text(text):
    """
    Convert text into a consistent format for comparison.
    """

    text = str(text or "").casefold()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text):
    """
    Extract words and numbers from text.

    Examples:
        "Policyholder servicing" -> ["policyholder", "servicing"]
        "15 days"                -> ["15", "days"]
        "non-claim related"      -> ["non-claim", "related"]
    """

    normalized = normalize_text(text)

    return re.findall(
        r"\b[a-z0-9]+(?:[-'][a-z0-9]+)*\b",
        normalized,
    )


def meaningful_terms(text):
    """
    Remove common stopwords while retaining meaningful
    words and numbers.
    """

    return {
        token
        for token in tokenize(text)
        if token not in STOPWORDS and len(token) > 1
    }


def ordered_meaningful_terms(text):
    """
    Like meaningful_terms(), but preserves the original
    order and removes repeated terms.
    """

    result = []

    seen = set()

    for token in tokenize(text):

        if token in STOPWORDS or len(token) <= 1:
            continue

        if token not in seen:
            seen.add(token)
            result.append(token)

    return result


# =========================================================
# QUERY EMBEDDING
# =========================================================

def create_query_embedding(query):
    """
    Generate an embedding for the user's question.

    PDF chunk embeddings are already stored in Redis.
    Only the incoming question needs a new embedding.
    """

    embedding = encode_texts([query])[0]

    return np.asarray(
        embedding,
        dtype=np.float32,
    )


# =========================================================
# REDIS VALUE CONVERSION
# =========================================================

def decode_value(value):
    """
    Redis may return bytes or normal Python values.
    Convert bytes into strings.
    """

    if isinstance(value, bytes):

        return value.decode(
            "utf-8",
            errors="replace",
        )

    return value


def safe_float(value):
    """
    Safely convert a value into float.
    """

    value = decode_value(value)

    try:
        return float(value)

    except (ValueError, TypeError):
        return None


def parse_number_list(value):
    """
    Convert a comma-separated Redis metadata field
    into a list of integers.
    """

    value = decode_value(value)

    if not value:
        return []

    result = []

    for item in str(value).split(","):

        try:
            result.append(
                int(item.strip())
            )

        except (ValueError, TypeError):
            continue

    return result


# =========================================================
# METADATA CONVERSION
# =========================================================

def build_chunk(
    chunk_id,
    document,
    metadata,
    distance=None,
    bm25_score=None,
):
    """
    Convert Redis search results into a consistent
    Python dictionary.
    """

    metadata = metadata or {}

    def optional_int(field):

        value = decode_value(
            metadata.get(field)
        )

        if value is None:
            return None

        try:
            return int(float(value))

        except (ValueError, TypeError):
            return None

    sides_value = decode_value(
        metadata.get("sides", "")
    )

    sides = (
        [
            item.strip()
            for item in str(sides_value).split(",")
            if item.strip()
        ]
        if sides_value
        else []
    )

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
            "physical_page_number"
        ),

        "page_numbers": parse_number_list(
            metadata.get("page_numbers", "")
        ),

        "logical_page_numbers": parse_number_list(
            metadata.get("logical_page_numbers", "")
        ),

        "sides": sides,

        "start_page": optional_int("start_page"),

        "end_page": optional_int("end_page"),

        "chunk_index": optional_int("chunk_index"),

        "distance": safe_float(distance),

        "bm25_score": safe_float(bm25_score),

        "matched_by_semantic": False,

        "matched_by_bm25": False,

        "matched_by_keyword": False,

        "matched_by_phrase": False,

        "matched_by_numeric": False,

        "matched_by_fuzzy": False,

        "match_score": 0.0,
    }


# =========================================================
# REDIS DOCUMENT CONVERSION
# =========================================================

def redis_document_to_chunk(
    doc,
    distance=None,
    bm25_score=None,
):
    """
    Convert a Redis Search document into our chunk format.
    """

    chunk_id = getattr(
        doc,
        "id",
        None,
    )

    document = getattr(
        doc,
        "text",
        "",
    )

    metadata = {
        "document_id": getattr(
            doc,
            "document_id",
            None,
        ),

        "source_file": getattr(
            doc,
            "source_file",
            None,
        ),

        "physical_page_number": getattr(
            doc,
            "physical_page_number",
            None,
        ),

        "page_numbers": getattr(
            doc,
            "page_numbers",
            "",
        ),

        "logical_page_numbers": getattr(
            doc,
            "logical_page_numbers",
            "",
        ),

        "sides": getattr(
            doc,
            "sides",
            "",
        ),

        "start_page": getattr(
            doc,
            "start_page",
            None,
        ),

        "end_page": getattr(
            doc,
            "end_page",
            None,
        ),

        "chunk_index": getattr(
            doc,
            "chunk_index",
            None,
        ),
    }

    return build_chunk(
        chunk_id=chunk_id,
        document=document,
        metadata=metadata,
        distance=distance,
        bm25_score=bm25_score,
    )


# =========================================================
# REDIS SEARCH FIELD SELECTION
# =========================================================

def get_return_fields():
    """
    These fields must exist in the Redis index schema.
    """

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
    ]


# =========================================================
# SEMANTIC VECTOR SEARCH
# =========================================================

def semantic_vector_search(query, top_k):
    """
    Independent semantic retrieval.

    Redis compares the question embedding with the
    embeddings stored for PDF chunks.
    """

    start = time.perf_counter()

    client = get_redis_client()

    query_embedding = create_query_embedding(query)

    vector_bytes = query_embedding.tobytes()

    search_query = (
        f"*=>[KNN {top_k} @embedding "
        f"$vector AS vector_distance]"
    )

    redis_query = (
        Query(search_query)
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

        distance = getattr(
            doc,
            "vector_distance",
            None,
        )

        chunk = redis_document_to_chunk(
            doc,
            distance=distance,
        )

        if chunk["text"].strip():

            chunk["matched_by_semantic"] = True

            chunks.append(chunk)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"[RETRIEVAL] Semantic search: "
        f"{elapsed:.2f} ms | "
        f"Results: {len(chunks)}"
    )

    return chunks


# =========================================================
# BM25 QUERY CONSTRUCTION
# =========================================================

def build_bm25_query(query):
    """
    Build an independent Redis full-text search query.

    Only alphanumeric tokens are used. This avoids
    inserting Redis query operators or special
    punctuation from the user's question.

    Example:

        "Policyholder servicing turnaround times"

    becomes approximately:

        @text:(policyholder|servicing|turnaround|times)

    Redis uses its full-text relevance scoring for
    this search.
    """

    terms = ordered_meaningful_terms(query)

    if not terms:
        return None

    # The terms are extracted using our alphanumeric
    # tokenizer, so query operators cannot be injected.
    term_expression = "|".join(terms)

    return f"@text:({term_expression})"


# =========================================================
# INDEPENDENT BM25 SEARCH
# =========================================================

def bm25_text_search(query, top_k):
    """
    Independent lexical retrieval using Redis Search.

    Unlike reranking, this search can retrieve chunks
    that semantic vector search did not return.
    """

    start = time.perf_counter()

    client = get_redis_client()

    bm25_query_string = build_bm25_query(query)

    if not bm25_query_string:

        print(
            "[RETRIEVAL] BM25 skipped: "
            "no meaningful query terms."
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

    results = client.ft(INDEX_NAME).search(
        redis_query
    )

    chunks = []

    for doc in results.docs:

        bm25_score = getattr(
            doc,
            "score",
            None,
        )

        chunk = redis_document_to_chunk(
            doc,
            bm25_score=bm25_score,
        )

        if chunk["text"].strip():

            chunk["matched_by_bm25"] = True

            chunks.append(chunk)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"[RETRIEVAL] BM25 search: "
        f"{elapsed:.2f} ms | "
        f"Results: {len(chunks)}"
    )

    return chunks


# =========================================================
# EXACT DUPLICATE REMOVAL
# =========================================================

def remove_duplicate_chunks(chunks):
    """
    Remove identical text chunks from the same document.

    If duplicate entries have different retrieval flags,
    preserve those flags.
    """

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

        key = (
            document_id,
            text,
        )

        if key not in unique_chunks:

            unique_chunks[key] = chunk.copy()

            continue

        existing = unique_chunks[key]

        # Preserve retrieval information from both entries.
        for flag in (
            "matched_by_semantic",
            "matched_by_bm25",
            "matched_by_keyword",
            "matched_by_phrase",
            "matched_by_numeric",
            "matched_by_fuzzy",
        ):

            existing[flag] = (
                existing.get(flag, False)
                or chunk.get(flag, False)
            )

        # Keep the best available semantic distance.
        old_distance = existing.get("distance")
        new_distance = chunk.get("distance")

        if new_distance is not None:

            if (
                old_distance is None
                or new_distance < old_distance
            ):

                existing["distance"] = new_distance

        # Keep the best available BM25 score.
        old_bm25 = existing.get("bm25_score")
        new_bm25 = chunk.get("bm25_score")

        if new_bm25 is not None:

            if (
                old_bm25 is None
                or new_bm25 > old_bm25
            ):

                existing["bm25_score"] = new_bm25

    return list(
        unique_chunks.values()
    )


# =========================================================
# EXACT PHRASE MATCHING
# =========================================================

def phrase_match_score(query, text):
    """
    Check whether the complete normalized query
    occurs inside the chunk.
    """

    query = normalize_text(query)

    text = normalize_text(text)

    if len(query) < 4:
        return 0.0

    if query in text:
        return 1.0

    return 0.0


# =========================================================
# KEYWORD MATCHING
# =========================================================

def keyword_match_score(query, text):
    """
    Calculate the fraction of meaningful query terms
    found in the chunk.
    """

    query_terms = meaningful_terms(query)

    text_terms = set(
        tokenize(text)
    )

    if not query_terms:
        return 0.0

    matched = query_terms.intersection(
        text_terms
    )

    return (
        len(matched) / len(query_terms)
    )


# =========================================================
# NUMERIC AND DURATION MATCHING
# =========================================================

def extract_numeric_terms(text):
    """
    Extract numbers with optional units.

    Examples:
        15 days
        6 months
        30
        12.5%
        24 hours
    """

    pattern = (
        r"\b\d+(?:\.\d+)?"
        r"\s*(?:days?|months?|years?|hours?|minutes?|%)?"
        r"(?=\s|$|[.,;:])"
    )

    matches = re.findall(
        pattern,
        normalize_text(text),
    )

    return {
        re.sub(r"\s+", " ", item).strip()
        for item in matches
    }


def numeric_match_score(query, text):
    """
    Check whether numbers and durations from the
    question are also present in the chunk.
    """

    query_numbers = extract_numeric_terms(query)

    if not query_numbers:
        return 0.0

    text_numbers = extract_numeric_terms(text)

    matched = query_numbers.intersection(
        text_numbers
    )

    return (
        len(matched) / len(query_numbers)
    )


# =========================================================
# FUZZY MATCHING
# =========================================================

def fuzzy_match_score(query, text):
    """
    Allow small spelling differences between query
    terms and chunk terms.

    This is applied only to retrieved candidates,
    not to every chunk in Redis.
    """

    query_terms = meaningful_terms(query)

    text_terms = meaningful_terms(text)

    if not query_terms or not text_terms:
        return 0.0

    total_score = 0.0

    for query_term in query_terms:

        if query_term in text_terms:

            total_score += 1.0

            continue

        best_ratio = max(
            (
                SequenceMatcher(
                    None,
                    query_term,
                    text_term,
                ).ratio()
                for text_term in text_terms
            ),
            default=0.0,
        )

        if best_ratio >= MIN_FUZZY_RATIO:

            total_score += best_ratio

    return (
        total_score / len(query_terms)
    )


# =========================================================
# RECIPROCAL RANK FUSION
# =========================================================

def reciprocal_rank_fusion(result_lists):
    """
    Combine independent ranked result lists.

    Formula:

        RRF score = 1 / (RRF_K + rank)

    A chunk appearing in both semantic and BM25
    results receives contributions from both lists.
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

                for flag in (
                    "matched_by_semantic",
                    "matched_by_bm25",
                ):

                    existing[flag] = (
                        existing.get(flag, False)
                        or chunk.get(flag, False)
                    )

                # Preserve the best available distances.
                old_distance = existing.get("distance")
                new_distance = chunk.get("distance")

                if new_distance is not None:

                    if (
                        old_distance is None
                        or new_distance < old_distance
                    ):

                        existing["distance"] = new_distance

                # Preserve the best available BM25 score.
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
# HYBRID TEXT RERANKING
# =========================================================

def hybrid_rerank(query, chunks):
    """
    Rerank the fused candidate pool using additional
    text matching signals.

    RRF remains the primary retrieval score.

    Text matching adds smaller bonuses. These values
    are ranking heuristics, not probabilities.
    """

    start = time.perf_counter()

    ranked = []

    for chunk in chunks:

        text = chunk.get("text", "")

        phrase_score = phrase_match_score(
            query,
            text,
        )

        keyword_score = keyword_match_score(
            query,
            text,
        )

        numeric_score = numeric_match_score(
            query,
            text,
        )

        fuzzy_score = fuzzy_match_score(
            query,
            text,
        )

        chunk["matched_by_phrase"] = (
            phrase_score > 0
        )

        chunk["matched_by_keyword"] = (
            keyword_score > 0
        )

        chunk["matched_by_numeric"] = (
            numeric_score > 0
        )

        chunk["matched_by_fuzzy"] = (
            fuzzy_score > 0
        )

        # RRF is the main score.
        rrf_score = chunk.get(
            "rrf_score",
            0.0,
        )

        # Small text-matching bonuses.
        text_bonus = (
            phrase_score * 0.020
            + keyword_score * 0.015
            + numeric_score * 0.010
            + fuzzy_score * 0.005
        )

        final_score = (
            rrf_score + text_bonus
        )

        chunk["text_bonus"] = text_bonus

        chunk["match_score"] = final_score

        ranked.append(chunk)

    ranked.sort(
        key=lambda item: (
            item["match_score"],
            item.get("rrf_score", 0.0),
        ),
        reverse=True,
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"[RETRIEVAL] Text reranking: "
        f"{elapsed:.2f} ms"
    )

    return ranked


# =========================================================
# MAIN HYBRID SEARCH
# =========================================================

def hybrid_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """
    Complete retrieval pipeline:

        1. Check Redis index.
        2. Semantic vector search.
        3. Independent BM25 text search.
        4. Reciprocal Rank Fusion.
        5. Remove duplicate chunks.
        6. Phrase, keyword, numeric and fuzzy reranking.
        7. Return the best top_k chunks.
    """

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
    # 1. Ensure Redis index exists
    # -----------------------------------------------------

    index_start = time.perf_counter()

    ensure_vector_index()

    index_time = (
        time.perf_counter() - index_start
    ) * 1000

    # -----------------------------------------------------
    # 2. Determine candidate pool size
    # -----------------------------------------------------

    candidate_k = min(
        max(
            top_k * SEMANTIC_MULTIPLIER,
            top_k,
        ),
        MAX_CANDIDATES,
    )

    bm25_candidate_k = min(
        max(
            top_k * BM25_MULTIPLIER,
            top_k,
        ),
        MAX_CANDIDATES,
    )

    # -----------------------------------------------------
    # 3. Independent semantic retrieval
    # -----------------------------------------------------

    semantic_chunks = semantic_vector_search(
        query=query,
        top_k=candidate_k,
    )

    # -----------------------------------------------------
    # 4. Independent BM25 retrieval
    # -----------------------------------------------------

    bm25_chunks = bm25_text_search(
        query=query,
        top_k=bm25_candidate_k,
    )

    # -----------------------------------------------------
    # 5. Combine semantic and BM25 using RRF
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
    # 6. Remove duplicate text chunks
    # -----------------------------------------------------

    dedup_start = time.perf_counter()

    unique_chunks = remove_duplicate_chunks(
        fused_chunks
    )

    dedup_time = (
        time.perf_counter() - dedup_start
    ) * 1000

    # -----------------------------------------------------
    # 7. Text-based reranking
    # -----------------------------------------------------

    ranked_chunks = hybrid_rerank(
        query=query,
        chunks=unique_chunks,
    )

    # -----------------------------------------------------
    # 8. Return final results
    # -----------------------------------------------------

    final_chunks = ranked_chunks[:top_k]

    total_time = (
        time.perf_counter() - total_start
    ) * 1000

    # -----------------------------------------------------
    # 9. Performance information
    # -----------------------------------------------------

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
        f"[RETRIEVAL] Unique chunks: "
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
        f"[RETRIEVAL] Duplicate removal: "
        f"{dedup_time:.2f} ms"
    )

    print(
        f"[RETRIEVAL] Total retrieval: "
        f"{total_time:.2f} ms"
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
    """
    Kept for compatibility with existing API imports.

    This now runs the complete hybrid pipeline.
    """

    return hybrid_search(
        query=query,
        top_k=top_k,
    )


def search_similar_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """
    Backward-compatible function for api.py.
    """

    return hybrid_search(
        query=query,
        top_k=top_k,
    )
