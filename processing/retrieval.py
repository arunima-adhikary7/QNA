
import hashlib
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

DEFAULT_TOP_K = 8

SEMANTIC_MULTIPLIER = 8
BM25_MULTIPLIER = 8

MAX_CANDIDATES = 60

RRF_K = 60

MIN_FUZZY_RATIO = 0.88

COMPREHENSIVE_TOP_K = 10

CHUNK_KEY_PREFIX = "pdf:chunk:"

MAX_ADJACENT_CHUNKS = 1

# Extra candidates are retained during reranking so that
# answer-bearing chunks are not lost too early.
MIN_RERANK_CANDIDATES = 20

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "to", "of", "for",
    "in", "on", "at", "by", "with", "and", "or",
    "as", "what", "which", "who", "when", "where",
    "how", "can", "could", "should", "would",
    "i", "we", "you", "they", "it", "this", "that",
    "all", "give", "list", "show", "tell", "explain",
    "please", "me", "my", "your", "their",
    "do", "does", "did", "will", "shall",
    "from", "into", "about", "after", "before",
    "if", "then", "than", "also", "any", "there",
    "here", "have", "has", "had", "not",
}

COMPREHENSIVE_PHRASES = (
    "full table",
    "complete table",
    "entire table",
    "whole table",
    "all rows",
    "every row",
    "all services",
    "every service",
    "all items",
    "all categories",
    "all entries",
    "complete list",
    "full list",
    "entire list",
    "all turnaround times",
    "all turn around times",
    "all tat",
    "complete turnaround time",
    "complete turn around time",
    "all the details",
    "all the information",
    "everything in the table",
    "all information in the table",
)

ANSWER_MARKER_PATTERN = re.compile(
    r"(?im)^\s*(?:Ans(?:wer)?\.?\s*[:.]?\s*)"
)

QUESTION_MARKER_PATTERN = re.compile(
    r"(?im)^\s*(?:Q(?:uestion)?\.?\s*[:.]?\s*)"
)


# =========================================================
# QUERY NORMALIZATION
# =========================================================

def normalize_text(text):
    text = str(text or "").casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    normalized = normalize_text(text)

    return re.findall(
        r"\b[a-z0-9]+(?:[-'][a-z0-9]+)*\b",
        normalized,
    )


def meaningful_terms(text):
    return {
        token
        for token in tokenize(text)
        if token not in STOPWORDS and len(token) > 1
    }


def ordered_meaningful_terms(text):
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
# COMPREHENSIVE QUERY DETECTION
# =========================================================

def is_comprehensive_query(query: str) -> bool:
    query = normalize_text(query)

    if not query:
        return False

    for phrase in COMPREHENSIVE_PHRASES:
        if phrase in query:
            return True

    patterns = [
        r"\bshow\s+me\s+all\b",
        r"\blist\s+all\b",
        r"\bprovide\s+all\b",
        r"\bgive\s+me\s+all\b",
        r"\binclude\s+every\s+row\b",
        r"\binclude\s+all\s+rows\b",
        r"\bcomplete\s+breakdown\b",
    ]

    return any(
        re.search(pattern, query)
        for pattern in patterns
    )


# =========================================================
# QUERY EMBEDDING
# =========================================================

def create_query_embedding(query):
    embedding = encode_texts([query])[0]

    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )

    if embedding.ndim != 1:
        raise ValueError(
            "Query embedding must be a one-dimensional vector."
        )

    if not np.all(np.isfinite(embedding)):
        raise ValueError(
            "Query embedding contains invalid numeric values."
        )

    return embedding


# =========================================================
# REDIS VALUE CONVERSION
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
            number = int(float(item))
            result.append(number)
        except (ValueError, TypeError):
            continue

    return list(dict.fromkeys(result))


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
    metadata = metadata or {}

    def optional_int(field):
        value = decode_value(metadata.get(field))

        if value is None:
            return None

        try:
            return int(float(value))
        except (ValueError, TypeError):
            return None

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

        "character_count": optional_int("character_count"),

        "distance": safe_float(distance),

        "bm25_score": safe_float(bm25_score),

        "matched_by_semantic": False,
        "matched_by_bm25": False,
        "matched_by_keyword": False,
        "matched_by_phrase": False,
        "matched_by_numeric": False,
        "matched_by_fuzzy": False,
        "matched_by_adjacent": False,

        "matched_by_faq": False,
        "has_answer_marker": False,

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
    chunk_id = getattr(doc, "id", None)

    document = getattr(doc, "text", "")

    metadata = {
        "document_id": getattr(doc, "document_id", None),
        "source_file": getattr(doc, "source_file", None),
        "physical_page_number": getattr(
            doc, "physical_page_number", None
        ),
        "page_numbers": getattr(doc, "page_numbers", ""),
        "logical_page_numbers": getattr(
            doc, "logical_page_numbers", ""
        ),
        "sides": getattr(doc, "sides", ""),
        "start_page": getattr(doc, "start_page", None),
        "end_page": getattr(doc, "end_page", None),
        "chunk_index": getattr(doc, "chunk_index", None),
        "character_count": getattr(
            doc, "character_count", None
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
# FAQ STRUCTURE DETECTION
# =========================================================

def extract_faq_sections(text):
    """
    Extract question and answer sections from a chunk.

    Some PDF layouts produce incomplete question lines.
    Therefore, the entire text is also retained for
    matching when a formal Q. marker is missing.
    """

    text = str(text or "")

    sections = []

    question_matches = list(
        QUESTION_MARKER_PATTERN.finditer(text)
    )

    answer_matches = list(
        ANSWER_MARKER_PATTERN.finditer(text)
    )

    for index, answer_match in enumerate(answer_matches):
        previous_questions = [
            match
            for match in question_matches
            if match.start() < answer_match.start()
        ]

        if previous_questions:
            question_match = previous_questions[-1]

            # Use the last question before this answer.
            question_text = text[
                question_match.start():answer_match.start()
            ].strip()
        else:
            # PDF reading order may have removed the Q. marker.
            # Keep the text immediately before the answer.
            question_text = text[
                max(0, answer_match.start() - 700):
                answer_match.start()
            ].strip()

        next_answer = (
            answer_matches[index + 1].start()
            if index + 1 < len(answer_matches)
            else len(text)
        )

        answer_text = text[
            answer_match.start():next_answer
        ].strip()

        sections.append({
            "question": question_text,
            "answer": answer_text,
        })

    return sections


def faq_match_score(query, text):
    """
    Score how closely a chunk's FAQ question and answer
    relate to the user's query.

    Question similarity receives more weight than general
    document similarity.
    """

    query_terms = meaningful_terms(query)

    if not query_terms:
        return 0.0

    sections = extract_faq_sections(text)

    if not sections:
        return 0.0

    best_score = 0.0

    for section in sections:
        question = section["question"]
        answer = section["answer"]

        question_terms = meaningful_terms(question)
        answer_terms = meaningful_terms(answer)

        question_overlap = (
            len(query_terms.intersection(question_terms))
            / len(query_terms)
        )

        answer_overlap = (
            len(query_terms.intersection(answer_terms))
            / len(query_terms)
        )

        # The question is the strongest signal.
        score = (
            question_overlap * 0.75
            + answer_overlap * 0.25
        )

        best_score = max(best_score, score)

    return min(best_score, 1.0)


def has_answer_marker(text):
    return bool(
        ANSWER_MARKER_PATTERN.search(
            str(text or "")
        )
    )


# =========================================================
# TABLE-LIKE CHUNK DETECTION
# =========================================================

def is_table_like_chunk(text):
    if not text:
        return False

    lines = [
        line.strip()
        for line in str(text).splitlines()
        if line.strip()
    ]

    if len(lines) < 2:
        return False

    pipe_rows = sum(
        1 for line in lines
        if line.count("|") >= 2
    )

    if pipe_rows >= 2:
        return True

    tab_rows = sum(
        1 for line in lines
        if "\t" in line
    )

    if tab_rows >= 2:
        return True

    spaced_rows = sum(
        1 for line in lines
        if len(re.split(r"\s{2,}", line)) >= 2
    )

    return spaced_rows >= 3


# =========================================================
# REDIS DOCUMENT KEY HELPERS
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


# =========================================================
# ADJACENT TABLE-CHUNK RETRIEVAL
# =========================================================

def include_table_continuations(chunks):
    if not chunks:
        return chunks

    client = get_redis_client()

    result = []
    added_ids = set()

    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id"))

        if chunk_id not in added_ids:
            result.append(chunk)
            added_ids.add(chunk_id)

        if not is_table_like_chunk(
            chunk.get("text", "")
        ):
            continue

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
# ADJACENT FAQ-CHUNK RETRIEVAL
# =========================================================

def include_faq_continuations(chunks):
    """
    Retrieve neighbouring chunks for relevant FAQ results.

    This helps recover answers that are split across
    consecutive chunks.

    Only retrieves chunks from the same document.
    """

    if not chunks:
        return chunks

    client = get_redis_client()

    result = []
    added_ids = set()

    for chunk in chunks:

        chunk_id = str(chunk.get("chunk_id"))

        if chunk_id not in added_ids:
            result.append(chunk)
            added_ids.add(chunk_id)

        faq_score = float(
            chunk.get("faq_score", 0.0) or 0.0
        )

        answer_marker = chunk.get(
            "has_answer_marker",
            False,
        )

        # Expand only chunks that appear relevant to an FAQ.
        if faq_score < 0.15 and not answer_marker:
            continue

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
                "[RETRIEVAL] Added FAQ adjacent chunk: "
                f"{adjacent_index} "
                f"(source chunk: {chunk_index})"
            )

    print(
        "[RETRIEVAL] FAQ adjacent expansion: "
        f"{len(chunks)} -> {len(result)} chunks"
    )

    return result
# =========================================================
# REDIS SEARCH FIELD SELECTION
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
        f"{elapsed:.2f} ms | Results: {len(chunks)}"
    )

    return chunks


# =========================================================
# BM25 QUERY CONSTRUCTION
# =========================================================

def build_bm25_query(query):
    terms = ordered_meaningful_terms(query)

    if not terms:
        return None

    safe_terms = []

    for term in terms:
        tokens = re.findall(
            r"[a-z0-9]+",
            term.casefold(),
        )

        for token in tokens:
            if (
                token not in STOPWORDS
                and len(token) > 1
                and token not in safe_terms
            ):
                safe_terms.append(token)

    if not safe_terms:
        return None

    term_expression = "|".join(safe_terms)

    return f"@text:({term_expression})"


# =========================================================
# INDEPENDENT BM25 SEARCH
# =========================================================

def bm25_text_search(query, top_k):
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
        f"{elapsed:.2f} ms | Results: {len(chunks)}"
    )

    return chunks


# =========================================================
# EXACT DUPLICATE REMOVAL
# =========================================================

def remove_duplicate_chunks(chunks):
    unique_chunks = {}

    flags = (
        "matched_by_semantic",
        "matched_by_bm25",
        "matched_by_keyword",
        "matched_by_phrase",
        "matched_by_numeric",
        "matched_by_fuzzy",
        "matched_by_adjacent",
        "matched_by_faq",
        "has_answer_marker",
    )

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

        for flag in flags:
            existing[flag] = (
                existing.get(flag, False)
                or chunk.get(flag, False)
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
# EXACT PHRASE MATCHING
# =========================================================

def phrase_match_score(query, text):
    query = normalize_text(query)
    text = normalize_text(text)

    if len(query) < 4:
        return 0.0

    return 1.0 if query in text else 0.0


# =========================================================
# KEYWORD MATCHING
# =========================================================

def keyword_match_score(query, text):
    query_terms = meaningful_terms(query)
    text_terms = set(tokenize(text))

    if not query_terms:
        return 0.0

    matched = query_terms.intersection(text_terms)

    return len(matched) / len(query_terms)


# =========================================================
# NUMERIC AND DURATION MATCHING
# =========================================================

def extract_numeric_terms(text):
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
    query_numbers = extract_numeric_terms(query)

    if not query_numbers:
        return 0.0

    text_numbers = extract_numeric_terms(text)

    matched = query_numbers.intersection(text_numbers)

    return len(matched) / len(query_numbers)


# =========================================================
# FUZZY MATCHING
# =========================================================

def fuzzy_match_score(query, text):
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

    return total_score / len(query_terms)


# =========================================================
# RECIPROCAL RANK FUSION
# =========================================================

def reciprocal_rank_fusion(result_lists):
    fused_scores = defaultdict(float)
    chunks_by_id = {}

    flags = (
        "matched_by_semantic",
        "matched_by_bm25",
        "matched_by_keyword",
        "matched_by_phrase",
        "matched_by_numeric",
        "matched_by_fuzzy",
        "matched_by_adjacent",
        "matched_by_faq",
        "has_answer_marker",
    )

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

                for flag in flags:
                    existing[flag] = (
                        existing.get(flag, False)
                        or chunk.get(flag, False)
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
# FAQ-AWARE RERANKING
# =========================================================

def hybrid_rerank(query, chunks):
    """
    Rank candidates using:

      - Reciprocal rank fusion
      - Exact phrase match
      - Query keyword coverage
      - Numeric match
      - Fuzzy match
      - FAQ question similarity
      - Presence of an answer marker

    FAQ question similarity is important because two FAQs
    can discuss the same broad topic but have different
    answers.
    """

    start = time.perf_counter()

    ranked = []

    query_terms = meaningful_terms(query)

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

        faq_score = faq_match_score(
            query,
            text,
        )

        answer_marker = has_answer_marker(text)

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

        chunk["matched_by_faq"] = (
            faq_score > 0
        )

        chunk["has_answer_marker"] = answer_marker

        rrf_score = float(
            chunk.get("rrf_score", 0.0)
        )

        # Keep RRF as the base score, but use larger
        # text bonuses to distinguish similar FAQs.
        text_bonus = (
            phrase_score * 0.035
            + keyword_score * 0.025
            + numeric_score * 0.010
            + fuzzy_score * 0.010
            + faq_score * 0.060
        )

        # A matching FAQ with its answer is more useful
        # than a question-only chunk.
        if answer_marker and faq_score >= 0.20:
            text_bonus += 0.025

        # Small bonus for answer-bearing text that has
        # meaningful overlap with the query.
        if answer_marker and keyword_score >= 0.25:
            text_bonus += 0.010

        final_score = rrf_score + text_bonus

        chunk["faq_score"] = faq_score
        chunk["text_bonus"] = text_bonus
        chunk["match_score"] = final_score

        ranked.append(chunk)

    ranked.sort(
        key=lambda item: (
            item["match_score"],
            item.get("faq_score", 0.0),
            item.get("rrf_score", 0.0),
        ),
        reverse=True,
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"[RETRIEVAL] FAQ-aware reranking: "
        f"{elapsed:.2f} ms"
    )

    return ranked


# =========================================================
# SELECT USEFUL ANSWER-BEARING CANDIDATES
# =========================================================

def prioritize_answer_bearing_chunks(
    query,
    chunks,
    limit,
):
    """
    Ensure a matching answer-bearing chunk is not
    discarded merely because a question-only chunk
    received a high semantic score.

    This does not force every answer-bearing chunk to
    the top. It only retains relevant FAQ answers.
    """

    if not chunks:
        return []

    selected = []
    selected_ids = set()

    # First preserve the highest-ranked results.
    for chunk in chunks[:limit]:
        chunk_id = chunk.get("chunk_id")

        if chunk_id in selected_ids:
            continue

        selected.append(chunk)
        selected_ids.add(chunk_id)

    # Find relevant FAQ answers not already selected.
    relevant_answers = [
        chunk
        for chunk in chunks
        if (
            chunk.get("has_answer_marker")
            and chunk.get("faq_score", 0.0) >= 0.20
            and chunk.get("match_score", 0.0) > 0
        )
    ]

    for answer_chunk in relevant_answers:
        chunk_id = answer_chunk.get("chunk_id")

        if chunk_id in selected_ids:
            continue

        if len(selected) < limit:
            selected.append(answer_chunk)
            selected_ids.add(chunk_id)
            continue

        # Replace the lowest-ranked item only when the
        # answer chunk has a stronger FAQ match.
        lowest = min(
            selected,
            key=lambda item: item.get("match_score", 0.0),
        )

        if (
            answer_chunk.get("faq_score", 0.0)
            > lowest.get("faq_score", 0.0) + 0.15
        ):
            selected.remove(lowest)
            selected_ids.discard(
                lowest.get("chunk_id")
            )

            selected.append(answer_chunk)
            selected_ids.add(chunk_id)

    selected.sort(
        key=lambda item: (
            item.get("match_score", 0.0),
            item.get("faq_score", 0.0),
        ),
        reverse=True,
    )

    return selected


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
            MIN_RERANK_CANDIDATES,
        ),
        MAX_CANDIDATES,
    )

    bm25_candidate_k = min(
        max(
            top_k * BM25_MULTIPLIER,
            MIN_RERANK_CANDIDATES,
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
    # 6. Remove duplicate chunks
    # -----------------------------------------------------

    dedup_start = time.perf_counter()

    unique_chunks = remove_duplicate_chunks(
        fused_chunks
    )

    dedup_time = (
        time.perf_counter() - dedup_start
    ) * 1000

    # -----------------------------------------------------
    # 7. FAQ-aware reranking
    # -----------------------------------------------------

    ranked_chunks = hybrid_rerank(
        query=query,
        chunks=unique_chunks,
    )

    # -----------------------------------------------------
    # 8. Determine retrieval limit
    # -----------------------------------------------------

    comprehensive = is_comprehensive_query(query)

    if comprehensive:
        retrieval_limit = min(
            max(top_k, COMPREHENSIVE_TOP_K),
            len(ranked_chunks),
        )

        print(
            "[RETRIEVAL] Comprehensive query detected. "
            f"Returning up to {retrieval_limit} chunks."
        )
    else:
        retrieval_limit = min(
            top_k,
            len(ranked_chunks),
        )

    # -----------------------------------------------------
    # 9. Preserve relevant answer-bearing chunks
    # -----------------------------------------------------

    final_chunks = prioritize_answer_bearing_chunks(
        query=query,
        chunks=ranked_chunks,
        limit=retrieval_limit,
    )

    # -----------------------------------------------------
    # 10. Expand adjacent table chunks
    # -----------------------------------------------------
# -----------------------------------------------------
# 10. Expand adjacent FAQ and table chunks
# -----------------------------------------------------

    if final_chunks:

        # Recover missing FAQ answer continuations.
        final_chunks = include_faq_continuations(
            final_chunks
        )

        # For comprehensive queries, also recover
        # neighbouring table chunks.
        if comprehensive:
            final_chunks = include_table_continuations(
                final_chunks
            )

        # Remove exact duplicate chunks after expansion.
        final_chunks = remove_duplicate_chunks(
            final_chunks
        )

        print(
            "[RETRIEVAL] Final chunks after adjacent "
            f"expansion: {len(final_chunks)}"
        )

    # -----------------------------------------------------
    # 11. Performance summary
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
        f"[RETRIEVAL] Unique chunks: "
        f"{len(unique_chunks)}"
    )

    print(
        f"[RETRIEVAL] Comprehensive query: "
        f"{comprehensive}"
    )

    print(
        f"[RETRIEVAL] Retrieval limit: "
        f"{retrieval_limit}"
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

    print("\n[RETRIEVAL] Final ranking:")

    for rank, chunk in enumerate(
        final_chunks,
        start=1,
    ):
        print(
            f"{rank}. "
            f"chunk={chunk.get('chunk_id')} | "
            f"FAQ={chunk.get('faq_score', 0):.3f} | "
            f"score={chunk.get('match_score', 0):.4f} | "
            f"answer={chunk.get('has_answer_marker', False)} | "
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
