
import re
import math
import threading
import time

from collections import Counter, defaultdict

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from processing.vector_store import get_redis_client, KEY_PREFIX


# =========================================================
# CONFIGURATION
# =========================================================

TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MAX_FEATURES = 100000
TFIDF_MAX_DF = 0.90

BM25_K1 = 1.5
BM25_B = 0.75

RRF_K = 60

MAX_FUSED_CANDIDATES = 60
MAX_PASSAGE_SEARCH_CHUNKS = 30

MAX_ANSWER_LENGTH = 30000
MIN_SECTION_BODY_LENGTH = 15

MIN_SIMILARITY = 0.10

# Number of neighboring chunks to inspect around relevant chunks.
NEIGHBOR_RADIUS = 3

# Maximum number of candidate windows generated around retrieved chunks.
MAX_LOCAL_WINDOWS = 250

# Minimum number of meaningful query terms required when available.
MIN_MEANINGFUL_QUERY_TERMS = 1

# Candidate scoring weights.
COSINE_WEIGHT = 0.45
COVERAGE_WEIGHT = 0.30
HEADING_WEIGHT = 0.20
BM25_WEIGHT = 0.05

# Candidate expansion.
WINDOW_SIZES = (2, 3, 4, 5, 6)

# General English stopwords plus common question words.
QUERY_STOPWORDS = set(ENGLISH_STOP_WORDS) | {
    "what", "which", "who", "whom", "whose",
    "when", "where", "why", "how",
    "tell", "explain", "describe",
    "give", "list", "show", "mention",
    "according", "document", "documents",
    "pdf", "following", "please",
    "does", "do", "did", "is", "are",
    "was", "were", "has", "have", "had",
    "can", "could", "would", "should",
    "will", "shall", "may", "might",
    "the", "a", "an", "of", "in", "on",
    "for", "to", "from", "with", "by",
    "and", "or", "but", "as", "at",
    "it", "its", "this", "that", "these",
    "those", "there", "here",
}


# =========================================================
# GLOBAL INDEX
# =========================================================

_vectorizer = None
_tfidf_matrix = None
_documents = []

_bm25_documents = []
_bm25_document_lengths = []
_bm25_document_frequency = Counter()
_bm25_average_length = 0.0

_index_lock = threading.RLock()
_index_loaded = False
_last_refresh_time = None


# =========================================================
# BASIC TEXT HELPERS
# =========================================================

def decode_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def decode_redis_hash(data):
    return {
        decode_value(key): decode_value(value)
        for key, value in data.items()
    }


def safe_chunk_index(chunk):
    try:
        return int(chunk.get("chunk_index") or 0)
    except (TypeError, ValueError):
        return 0


def document_identity(chunk):
    return (
        chunk.get("document_id")
        or chunk.get("source_file")
        or chunk.get("redis_key")
    )


def clean_passage(text):
    if not isinstance(text, str):
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = []

    for line in text.split("\n"):
        value = line.strip()

        if re.fullmatch(r"\d{1,4}", value):
            continue

        if re.fullmatch(
            r"(?i)page\s+\d{1,4}(?:\s+of\s+\d{1,4})?",
            value
        ):
            continue

        cleaned_lines.append(line.rstrip())

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_phrase(text):
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_terms(text):
    return re.findall(
        r"[a-z0-9]+(?:[._'-][a-z0-9]+)*",
        str(text or "").lower()
    )


def meaningful_query_terms(question):
    terms = tokenize_terms(question)

    return [
        term for term in terms
        if len(term) > 1 and term not in QUERY_STOPWORDS
    ]


def normalize_match_term(term):

    term = str(term or "").lower()

    if term in {
        "resolution",
        "resolutions",
        "resolved",
        "resolving",
        "resolves",
    }:
        return "resolve"

    if term.startswith("timeline"):
        return "time"

    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"

    if len(term) > 5 and term.endswith("ing"):
        root = term[:-3]

        if root.endswith("v"):
            return root + "e"

        if len(root) > 2 and root[-1] == root[-2]:
            return root[:-1]

        return root

    if len(term) > 4 and term.endswith("ed"):
        root = term[:-2]

        if root.endswith("v"):
            return root + "e"

        return root

    if len(term) > 3 and term.endswith("s"):
        return term[:-1]

    return term


def split_into_paragraphs(text):
    return [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n+", str(text or ""))
        if paragraph.strip()
    ]


def remove_duplicate_lines(text):
    """
    Removes repeated adjacent lines without removing legitimate
    repeated words or non-adjacent list items.
    """
    result = []
    previous = None

    for line in str(text or "").splitlines():
        normalized = normalize_phrase(line)

        if normalized and normalized == previous:
            continue

        result.append(line)
        previous = normalized if normalized else None

    return "\n".join(result)


# =========================================================
# REDIS LOADING
# =========================================================

def load_chunks_from_redis():
    client = get_redis_client()

    documents = []

    for redis_key in client.scan_iter(
        match=f"{KEY_PREFIX}*",
        count=500
    ):
        data = client.hgetall(redis_key)

        if not data:
            continue

        chunk = decode_redis_hash(data)

        text = clean_passage(chunk.get("text", ""))

        if not text:
            continue

        documents.append({
            "text": text,
            "chunk_id": chunk.get("chunk_id"),
            "document_id": chunk.get("document_id"),
            "source_file": chunk.get("source_file"),
            "physical_page_number": chunk.get(
                "physical_page_number"
            ),
            "start_page": chunk.get("start_page"),
            "end_page": chunk.get("end_page"),
            "page_numbers": chunk.get("page_numbers"),
            "logical_page_numbers": chunk.get(
                "logical_page_numbers"
            ),
            "chunk_index": chunk.get("chunk_index"),
            "redis_key": decode_value(redis_key),
        })

    documents.sort(
        key=lambda item: (
            str(document_identity(item) or ""),
            safe_chunk_index(item)
        )
    )

    print(
        f"[TFIDF] Loaded {len(documents)} chunks from Redis."
    )

    return documents


# =========================================================
# BM25 INDEX
# =========================================================

def build_bm25_index(documents):
    global _bm25_documents
    global _bm25_document_lengths
    global _bm25_document_frequency
    global _bm25_average_length

    tokenized_documents = []
    document_lengths = []
    document_frequency = Counter()

    for document in documents:
        tokens = tokenize_terms(document.get("text", ""))

        counts = Counter(tokens)

        tokenized_documents.append(counts)
        document_lengths.append(len(tokens))

        document_frequency.update(counts.keys())

    _bm25_documents = tokenized_documents
    _bm25_document_lengths = document_lengths
    _bm25_document_frequency = document_frequency

    _bm25_average_length = (
        sum(document_lengths) / len(document_lengths)
        if document_lengths else 0.0
    )


def rank_bm25_documents(question):
    n = len(_bm25_documents)

    scores = np.zeros(n, dtype=np.float64)

    if not n or not _bm25_average_length:
        return scores

    query_counts = Counter(tokenize_terms(question))

    for term, query_frequency in query_counts.items():

        document_frequency = (
            _bm25_document_frequency.get(term, 0)
        )

        if not document_frequency:
            continue

        idf = math.log(
            1.0 + (
                n - document_frequency + 0.5
            ) / (
                document_frequency + 0.5
            )
        )

        for index, counts in enumerate(_bm25_documents):

            term_frequency = counts.get(term, 0)

            if not term_frequency:
                continue

            document_length = _bm25_document_lengths[index]

            denominator = term_frequency + BM25_K1 * (
                1 - BM25_B
                + BM25_B * document_length / _bm25_average_length
            )

            scores[index] += (
                query_frequency
                * idf
                * term_frequency
                * (BM25_K1 + 1)
                / denominator
            )

    return scores


# =========================================================
# INDEX BUILDING
# =========================================================

def build_tfidf_index():
    global _vectorizer
    global _tfidf_matrix
    global _documents
    global _index_loaded
    global _last_refresh_time

    with _index_lock:

        started = time.perf_counter()

        documents = load_chunks_from_redis()

        _documents = documents

        build_bm25_index(documents)

        if not documents:

            _vectorizer = None
            _tfidf_matrix = None

            _index_loaded = True
            _last_refresh_time = time.time()

            return {
                "status": "empty",
                "chunks_indexed": 0
            }

        texts = [
            document["text"]
            for document in documents
        ]

        max_df_values = (
            (TFIDF_MAX_DF, 1.0)
            if len(texts) >= 5
            else (1.0,)
        )

        last_error = None

        _vectorizer = None
        _tfidf_matrix = None

        for max_df in max_df_values:

            try:

                vectorizer = TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words=None,
                    ngram_range=TFIDF_NGRAM_RANGE,
                    max_df=max_df,
                    max_features=TFIDF_MAX_FEATURES,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b[a-zA-Z0-9_.-]{2,}\b",
                    norm="l2"
                )

                matrix = vectorizer.fit_transform(texts)

                _vectorizer = vectorizer
                _tfidf_matrix = matrix

                break

            except ValueError as exc:
                last_error = str(exc)

        _index_loaded = True
        _last_refresh_time = time.time()

        elapsed = round(
            time.perf_counter() - started,
            3
        )

        if _vectorizer is None:

            return {
                "status": "bm25_only",
                "chunks_indexed": len(documents),
                "message": last_error,
                "elapsed_seconds": elapsed
            }

        return {
            "status": "success",
            "chunks_indexed": len(documents),
            "vocabulary_size": len(
                _vectorizer.vocabulary_
            ),
            "matrix_shape": list(
                _tfidf_matrix.shape
            ),
            "bm25_documents": len(_bm25_documents),
            "elapsed_seconds": elapsed
        }


def ensure_tfidf_index():
    if not _index_loaded:
        return build_tfidf_index()

    return {
        "status": (
            "success"
            if _vectorizer is not None
            else "bm25_only"
            if _documents
            else "empty"
        ),
        "chunks_indexed": len(_documents)
    }


def refresh_tfidf_index():
    return build_tfidf_index()


def get_tfidf_index_info():
    ensure_tfidf_index()

    with _index_lock:

        return {
            "loaded": _index_loaded,
            "chunks_indexed": len(_documents),
            "vocabulary_size": (
                len(_vectorizer.vocabulary_)
                if _vectorizer is not None
                else 0
            ),
            "matrix_shape": (
                list(_tfidf_matrix.shape)
                if _tfidf_matrix is not None
                else None
            ),
            "bm25_documents": len(_bm25_documents),
            "bm25_average_length": round(
                _bm25_average_length,
                2
            ),
            "last_refresh_time": _last_refresh_time
        }


# =========================================================
# QUERY COVERAGE
# =========================================================

def calculate_weighted_query_coverage(
    question,
    candidate_text,
    vectorizer=None
):
    """
    IDF-weighted coverage of meaningful query terms.

    Generic question words do not contribute to coverage.
    """

    query_terms = meaningful_query_terms(question)

    if not query_terms:
        query_terms = tokenize_terms(question)

    candidate_terms = {
        normalize_match_term(term)
        for term in tokenize_terms(candidate_text)
    }

    if not query_terms:
        return 0.0

    unique_terms = list(dict.fromkeys(query_terms))

    if vectorizer is not None:

        vocabulary = vectorizer.vocabulary_
        idf_values = vectorizer.idf_

        weights = {}

        for term in unique_terms:

            if term in vocabulary:
                weight = float(
                    idf_values[vocabulary[term]]
                )
            else:
                weight = 1.0

            normalized_term = normalize_match_term(term)
            weights[normalized_term] = max(
                weights.get(normalized_term, 0.0),
                weight
            )

    else:
        weights = {}

        for term in unique_terms:

            normalized_term = normalize_match_term(term)
            weights[normalized_term] = 1.0

    total_weight = sum(weights.values())

    if total_weight <= 0:
        return 0.0

    matched_weight = sum(
        weight
        for term, weight in weights.items()
        if term in candidate_terms
    )

    return matched_weight / total_weight


def calculate_exact_phrase_bonus(question, candidate):
    query = normalize_phrase(question)
    text = normalize_phrase(candidate)

    if not query or not text:
        return 0.0

    if query in text:
        return 0.10

    words = query.split()

    best = 0.0

    for size in range(min(5, len(words)), 1, -1):

        for start in range(len(words) - size + 1):

            phrase = " ".join(
                words[start:start + size]
            )

            if phrase in text:

                bonus = (
                    0.08 * size / max(1, len(words))
                )

                best = max(best, bonus)

    return best


# =========================================================
# RRF FUSION
# =========================================================

def fuse_tfidf_bm25_rankings(
    tfidf_scores,
    bm25_scores,
    candidate_limit=MAX_FUSED_CANDIDATES
):

    n = len(tfidf_scores)

    if not n or len(bm25_scores) != n:
        return []

    tfidf_order = np.argsort(
        -tfidf_scores,
        kind="stable"
    )

    bm25_order = np.argsort(
        -bm25_scores,
        kind="stable"
    )

    tfidf_rank = np.full(
        n,
        n + 1,
        dtype=np.int32
    )

    bm25_rank = np.full(
        n,
        n + 1,
        dtype=np.int32
    )

    rank = 0

    for index in tfidf_order:

        if tfidf_scores[index] > 0:
            rank += 1
            tfidf_rank[index] = rank

    rank = 0

    for index in bm25_order:

        if bm25_scores[index] > 0:
            rank += 1
            bm25_rank[index] = rank

    fused = []

    for index in range(n):

        tfidf_rrf = (
            1.0 / (RRF_K + int(tfidf_rank[index]))
            if tfidf_rank[index] <= n
            else 0.0
        )

        bm25_rrf = (
            1.0 / (RRF_K + int(bm25_rank[index]))
            if bm25_rank[index] <= n
            else 0.0
        )

        raw_score = tfidf_rrf + bm25_rrf

        if raw_score <= 0:
            continue

        fused.append({
            "index": index,

            "tfidf_rank": (
                int(tfidf_rank[index])
                if tfidf_rank[index] <= n
                else None
            ),

            "bm25_rank": (
                int(bm25_rank[index])
                if bm25_rank[index] <= n
                else None
            ),

            "rrf_score": raw_score,

            "normalized_rrf": (
                raw_score / (2.0 / (RRF_K + 1))
            ),

            "tfidf_cosine": float(
                tfidf_scores[index]
            ),

            "bm25_score": float(
                bm25_scores[index]
            )
        })

    fused.sort(
        key=lambda item: (
            item["rrf_score"],
            item["tfidf_cosine"],
            item["bm25_score"]
        ),
        reverse=True
    )

    return fused[:max(1, int(candidate_limit))]


# =========================================================
# DOCUMENT RECONSTRUCTION
# =========================================================

def reconstruct_documents(documents):

    grouped = defaultdict(list)

    for document in documents:
        grouped[document_identity(document)].append(
            document
        )

    reconstructed = []

    for key, chunks in grouped.items():

        chunks.sort(key=safe_chunk_index)

        parts = []
        ranges = []
        position = 0

        for chunk in chunks:

            if parts:
                parts.append("\n\n")
                position += 2

            start = position

            parts.append(chunk["text"])

            position += len(chunk["text"])

            ranges.append({
                "start": start,
                "end": position,
                "chunk": chunk
            })

        reconstructed.append({
            "document_id": key,
            "source_file": chunks[0].get("source_file"),
            "text": "".join(parts),
            "chunks": chunks,
            "chunk_ranges": ranges
        })

    return reconstructed


def get_chunks_for_offset_range(
    start,
    end,
    reconstructed
):

    found = [
        item["chunk"]
        for item in reconstructed["chunk_ranges"]
        if (
            item["end"] > start
            and item["start"] < end
        )
    ]

    return found or reconstructed["chunks"][:1]


def build_source_metadata(chunks):

    if not chunks:
        return None

    pages = set()

    for chunk in chunks:

        raw_pages = chunk.get("page_numbers")

        if isinstance(raw_pages, str):

            pages.update(
                int(value)
                for value in re.findall(
                    r"\d+",
                    raw_pages
                )
            )

        elif isinstance(raw_pages, (list, tuple, set)):

            for value in raw_pages:

                try:
                    pages.add(int(value))
                except (TypeError, ValueError):
                    pass

        for key in (
            "physical_page_number",
            "start_page",
            "end_page"
        ):

            try:

                if chunk.get(key) is not None:
                    pages.add(int(chunk[key]))

            except (TypeError, ValueError):
                pass

    unique_chunks = []
    seen = set()

    for chunk in chunks:

        marker = (
            chunk.get("chunk_id")
            or chunk.get("redis_key")
        )

        if marker in seen:
            continue

        seen.add(marker)

        unique_chunks.append(chunk)

    return {
        "source_file": chunks[0].get("source_file"),

        "page_numbers": sorted(pages),

        "chunk_id": chunks[0].get("chunk_id"),

        "source_chunks": [
            {
                "chunk_id": chunk.get("chunk_id"),
                "chunk_index": chunk.get("chunk_index"),
                "page_numbers": chunk.get("page_numbers"),
                "physical_page_number": chunk.get(
                    "physical_page_number"
                )
            }
            for chunk in unique_chunks
        ]
    }


# =========================================================
# GENERIC HEADING DETECTION
# =========================================================

def get_heading_information(line):

    line = str(line or "").strip()

    if not line:
        return None

    # Markdown headings.
    match = re.match(
        r"^(#{1,6})\s+(.+)$",
        line
    )

    if match:

        return {
            "title": match.group(2).strip(),
            "level": len(match.group(1))
        }

    # Numbered headings, e.g. 1. Introduction,
    # 2.1 Scope, 3.2.1 Conditions.
    match = re.match(
        r"^(\d+(?:\.\d+)*)(?:[.)])\s+(.+)$",
        line
    )

    if match:

        return {
            "title": line,
            "level": match.group(1).count(".") + 1
        }

    bullet_heading = re.search(
        r"[•▪◦]\s+([^•▪◦:]+):\s*$",
        line
    )

    if bullet_heading:

        return {
            "title": bullet_heading.group(1).strip(),
            "level": 2
        }

    # Short colon-terminated heading.
    if (
        line.endswith(":")
        and len(line) <= 140
        and len(line.split()) <= 16
    ):

        return {
            "title": line.rstrip(":"),
            "level": 2
        }

    # All-uppercase headings.
    letters = [
        character
        for character in line
        if character.isalpha()
    ]

    if (
        len(letters) >= 3
        and line == line.upper()
        and len(line) <= 140
        and len(line.split()) <= 18
    ):

        return {
            "title": line,
            "level": 2
        }

    # Intentionally do not classify ordinary Title Case lines
    # as headings. This prevents table labels and normal text
    # from becoming false section boundaries.

    return None


def extract_heading_sections(text):

    lines = text.splitlines(keepends=True)

    headings = []

    position = 0

    for line_index, raw_line in enumerate(lines):

        line = raw_line.rstrip("\r\n")
        stripped_line = line.strip()
        bullet_heading = re.search(
            r"[•▪◦]\s+([^•▪◦:]+):\s*$",
            stripped_line
        )

        info = get_heading_information(line)

        if (
            info
            and stripped_line.endswith(":")
            and not bullet_heading
        ):

            previous_line = (
                lines[line_index - 1].strip()
                if line_index > 0
                else ""
            )

            line_starts_lowercase = bool(
                stripped_line
                and stripped_line[0].islower()
            )

            previous_line_is_incomplete = bool(
                previous_line
                and not re.search(r"[.!?;:][\"')\]]?\s*$", previous_line)
            )

            is_column_mixed = bool(
                re.search(r"\S\s{2,}\S", stripped_line)
            )

            previous_is_incomplete = bool(
                re.search(
                    r"\b(?:a|an|the|of|to|for|and|or|but|with|in|on|"
                    r"by|under|as|from|that|which)\s*$",
                    previous_line,
                    re.I
                )
            )

            if (
                is_column_mixed
                or (
                    previous_line_is_incomplete
                    and line_starts_lowercase
                )
                or previous_is_incomplete
            ):
                info = None

        if info:

            headings.append((
                position,
                position + len(raw_line),
                info
            ))

        position += len(raw_line)

    sections = []

    for index, (
        start,
        body_start,
        info
    ) in enumerate(headings):

        end = len(text)

        for (
            next_start,
            _next_body_start,
            next_info
        ) in headings[index + 1:]:

            if next_info["level"] <= info["level"]:
                end = next_start
                break

        body = text[body_start:end].strip()

        if len(body) < MIN_SECTION_BODY_LENGTH:
            continue

        sections.append({
            "heading": info["title"],
            "body": body,

            "text": clean_passage(
                info["title"] + "\n" + body
            ),

            "start": start,
            "end": end
        })

    return sections


# =========================================================
# LIST AND PARAGRAPH PRESERVATION
# =========================================================

def is_list_line(line):

    line = str(line or "").strip()

    if not line:
        return False

    patterns = [
        r"^[-*•▪◦]\s+",
        r"^\(?\d{1,4}[.)]\s+",
        r"^\(?[a-zA-Z][.)]\s+",
        r"^\(?[ivxlcdmIVXLCDM]+[.)]\s+",
        r"^[a-zA-Z]\)\s+"
    ]

    return any(
        re.match(pattern, line)
        for pattern in patterns
    )


def extract_list_groups(text):

    """
    Extracts complete generic lists.

    Continuation lines remain attached to the preceding item.
    The function does not depend on any domain-specific terms.
    """

    lines = str(text or "").splitlines()

    groups = []

    current_group = []
    current_item = None

    for line in lines:

        stripped = line.strip()

        if not stripped:

            if current_group:
                current_group.append("")
            continue

        if is_list_line(stripped):

            if current_item is not None:
                current_group.append(current_item)

            current_item = stripped

        elif current_item is not None:

            # Wrapped continuation line.
            current_item += "\n" + stripped

        else:

            if current_group:
                current_group.append(stripped)

    if current_item is not None:
        current_group.append(current_item)

    cleaned = []

    for group in groups:

        value = clean_passage("\n".join(group))

        if value:
            cleaned.append(value)

    if current_group:

        value = clean_passage(
            "\n".join(current_group)
        )

        if value:
            cleaned.append(value)

    return cleaned


def extract_list_sections(text):

    lines = str(text or "").splitlines()

    groups = []

    current = []
    found_list = False

    for line in lines:

        stripped = line.strip()

        if is_list_line(stripped):

            found_list = True
            current.append(line)

        elif found_list and stripped:

            # Preserve continuation lines.
            current.append(line)

        elif found_list and not stripped:

            current.append(line)

    if current:

        result = clean_passage(
            "\n".join(current)
        )

        if result:
            groups.append(result)

    return groups


# =========================================================
# TABLE EXTRACTION
# =========================================================

def is_structured_table_row(line):

    line = str(line or "")

    if "\t" in line or "|" in line:
        return True

    if re.search(r"\S\s{2,}\S", line):
        return True

    if re.search(
        r"\b\d+(?:\.\d+)?\s*"
        r"(?:days?|hours?|months?|years?|weeks?|%)\b",
        line,
        re.I
    ):
        return True

    if re.search(
        r"(?:₹|rs\.?|inr)\s*\d+",
        line,
        re.I
    ):
        return True

    return False


def extract_table_blocks(text):

    lines = str(text or "").splitlines()

    blocks = []

    index = 0

    while index < len(lines):

        if not is_structured_table_row(lines[index]):
            index += 1
            continue

        row_indices = [index]
        end = index + 1

        while end < len(lines):

            next_row = end
            blank_count = 0
            gap_lines = []

            while next_row < len(lines) and not is_structured_table_row(
                lines[next_row]
            ):

                gap_line = lines[next_row]

                if get_heading_information(gap_line):
                    break

                if gap_line.strip():
                    gap_lines.append(gap_line.strip())
                else:
                    blank_count += 1

                if blank_count > 2 or len(gap_lines) > 3:
                    break

                next_row += 1

            if (
                next_row >= len(lines)
                or blank_count > 2
                or len(gap_lines) > 3
            ):
                break

            if get_heading_information(lines[next_row]):
                break

            if any(
                re.search(r"[.!?]\s*$", line)
                for line in gap_lines
            ):
                break

            if not is_structured_table_row(lines[next_row]):
                break

            row_indices.append(next_row)
            end = next_row + 1

        if len(row_indices) >= 2:

            start = row_indices[0]
            last_row = row_indices[-1]
            heading_lines = []

            heading_index = start - 1
            blank_lines = 0

            while (
                heading_index >= 0
                and len(heading_lines) < 3
            ):
                previous_line = lines[heading_index].strip()

                if not previous_line:
                    if heading_lines or blank_lines >= 2:
                        break

                    blank_lines += 1
                    heading_index -= 1
                    continue

                if (
                    is_structured_table_row(previous_line)
                    or get_heading_information(previous_line)
                    or len(previous_line) > 160
                    or len(previous_line.split()) > 10
                    or re.search(r"[.!?]", previous_line)
                ):
                    break

                heading_lines.append(previous_line)
                heading_index -= 1

            heading = "\n".join(reversed(heading_lines))

            block_text = "\n".join(
                lines[start:last_row + 1]
            ).strip()

            if len(block_text) >= 20:

                blocks.append({
                    "text": block_text,
                    "heading": heading,
                    "start_line": start,
                    "end_line": last_row
                })

        index = max(end, index + 1)

    unique = []
    seen = set()

    for block in blocks:

        key = normalize_phrase(block["text"])

        if key and key not in seen:

            seen.add(key)
            unique.append(block)

    return unique


# =========================================================
# FAQ EXTRACTION
# =========================================================

def extract_faq_pairs(text):

    pattern = re.compile(
        r"(?ims)^\s*(?:Q(?:uestion)?\.?)\s*[:.)-]?\s*(.*?)"
        r"^\s*(?:Ans(?:wer)?|A)\.?\s*[:.)-]?\s*(.*?)"
        r"(?=^\s*(?:Q(?:uestion)?\.?)\s*[:.)-]?\s*|\Z)"
    )

    pairs = []

    for match in pattern.finditer(text):

        question = clean_passage(match.group(1))
        answer = clean_passage(match.group(2))

        if question and answer:

            pairs.append({
                "question": question,
                "answer": answer,
                "start": match.start(),
                "end": match.end()
            })

    return pairs


# =========================================================
# CANDIDATE SCORING
# =========================================================

def calculate_cosine(question, text, vectorizer):

    if not text.strip():
        return 0.0

    query_vector = vectorizer.transform([question])
    text_vector = vectorizer.transform([text])

    return float(
        cosine_similarity(
            query_vector,
            text_vector
        )[0][0]
    )


def calculate_heading_similarity(
    question,
    heading,
    vectorizer
):

    if not heading:
        return 0.0

    return calculate_cosine(
        question,
        heading,
        vectorizer
    )


def candidate_score(
    question,
    text,
    vectorizer,
    heading=None,
    bm25_score=0.0
):

    if not text or not text.strip():
        return 0.0, 0.0, 0.0, 0.0

    cosine = calculate_cosine(
        question,
        text,
        vectorizer
    )

    coverage = calculate_weighted_query_coverage(
        question,
        text,
        vectorizer
    )

    heading_score = calculate_heading_similarity(
        question,
        heading,
        vectorizer
    ) if heading else 0.0

    phrase_bonus = calculate_exact_phrase_bonus(
        question,
        text
    )

    score = (
        COSINE_WEIGHT * cosine
        + COVERAGE_WEIGHT * coverage
        + HEADING_WEIGHT * heading_score
        + BM25_WEIGHT * min(1.0, bm25_score)
        + phrase_bonus
    )

    return (
        min(1.0, score),
        cosine,
        coverage,
        heading_score
    )


def add_candidate(
    candidates,
    question,
    answer,
    chunks,
    vectorizer,
    kind,
    heading=None,
    bm25_score=0.0
):

    answer = clean_passage(answer)

    if not answer or not chunks:
        return

    score, cosine, coverage, heading_score = candidate_score(
        question,
        answer,
        vectorizer,
        heading=heading,
        bm25_score=bm25_score
    )

    meaningful_terms = meaningful_query_terms(question)

    matched_terms = (
        set(meaningful_terms)
        & set(tokenize_terms(answer))
    )

    # Avoid selecting a candidate based on only generic words.
    if meaningful_terms:

        if not matched_terms:
            return

        if (
            len(meaningful_terms) >= 3
            and len(matched_terms) == 1
            and coverage < 0.25
            and heading_score < 0.15
        ):
            return

    elif cosine <= 0:
        return

    candidates.append({
        "answer": answer[:MAX_ANSWER_LENGTH],

        "score": score,

        "cosine": cosine,

        "coverage": coverage,

        "heading_score": heading_score,

        "heading_coverage": (
            calculate_weighted_query_coverage(
                question,
                heading,
                vectorizer
            )
            if heading
            else 0.0
        ),

        "method": kind,

        "source": build_source_metadata(chunks),

        "length": len(answer),

        "matched_terms": sorted(matched_terms)
    })


# =========================================================
# RETRIEVAL-DRIVEN CHUNK EXPANSION
# =========================================================

def get_relevant_chunk_positions(
    fused,
    documents
):

    """
    Finds retrieved chunks and their document-local positions.

    Unlike the previous implementation, candidate windows are
    generated around relevant chunks rather than from every
    possible chunk combination in the collection.
    """

    positions = defaultdict(set)

    for item in fused:

        index = item["index"]

        document = documents[index]

        key = document_identity(document)

        positions[key].add(
            safe_chunk_index(document)
        )

    return positions


def get_local_chunk_windows(
    reconstructed,
    relevant_positions
):

    windows = []

    for document in reconstructed:

        key = document["document_id"]

        anchors = relevant_positions.get(key, set())

        if not anchors:
            continue

        chunks = document["chunks"]

        by_index = {
            safe_chunk_index(chunk): chunk
            for chunk in chunks
        }

        candidate_ranges = set()

        for anchor in anchors:

            for size in WINDOW_SIZES:

                for left in range(size):

                    start_index = anchor - left

                    end_index = start_index + size - 1

                    if end_index - anchor > NEIGHBOR_RADIUS:
                        continue

                    if anchor - start_index > NEIGHBOR_RADIUS:
                        continue

                    indices = list(
                        range(start_index, end_index + 1)
                    )

                    if not all(
                        index in by_index
                        for index in indices
                    ):
                        continue

                    candidate_ranges.add(
                        (start_index, end_index)
                    )

        for start_index, end_index in sorted(candidate_ranges):

            chunk_window = [
                by_index[index]
                for index in range(start_index, end_index + 1)
            ]

            windows.append({
                "document": document,
                "chunks": chunk_window,
                "start_index": start_index,
                "end_index": end_index
            })

            if len(windows) >= MAX_LOCAL_WINDOWS:
                return windows

    return windows


# =========================================================
# CANDIDATE GENERATION
# =========================================================

def build_candidates(
    question,
    documents,
    reconstructed,
    vectorizer,
    fused
):

    candidates = []

    relevant_positions = get_relevant_chunk_positions(
        fused,
        documents
    )

    # -----------------------------------------------------
    # 1. Heading sections
    # -----------------------------------------------------

    for document in reconstructed:

        sections = extract_heading_sections(
            document["text"]
        )

        for section in sections:

            chunks = get_chunks_for_offset_range(
                section["start"],
                section["end"],
                document
            )

            add_candidate(
                candidates,
                question,
                section["text"],
                chunks,
                vectorizer,
                "HEADING_SECTION",
                heading=section["heading"]
            )

    # -----------------------------------------------------
    # 2. FAQ candidates
    # -----------------------------------------------------

    for document in reconstructed:

        pairs = extract_faq_pairs(
            document["text"]
        )

        for pair in pairs:

            chunks = get_chunks_for_offset_range(
                pair["start"],
                pair["end"],
                document
            )

            add_candidate(
                candidates,
                question,
                pair["answer"],
                chunks,
                vectorizer,
                "FAQ",
                heading=pair["question"]
            )

    # -----------------------------------------------------
    # 3. Table candidates
    # -----------------------------------------------------

    for document in reconstructed:

        lines = document["text"].splitlines(
            keepends=True
        )

        offsets = [0]

        for line in lines:
            offsets.append(
                offsets[-1] + len(line)
            )

        for block in extract_table_blocks(
            document["text"]
        ):

            start = offsets[
                min(
                    block["start_line"],
                    len(offsets) - 1
                )
            ]

            end = offsets[
                min(
                    block["end_line"] + 1,
                    len(offsets) - 1
                )
            ]

            chunks = get_chunks_for_offset_range(
                start,
                end,
                document
            )

            answer = block["text"]

            if block["heading"]:
                answer = block["heading"] + "\n" + answer

            add_candidate(
                candidates,
                question,
                answer,
                chunks,
                vectorizer,
                "TABLE_BLOCK",
                heading=block["heading"]
            )

    # -----------------------------------------------------
    # 4. Relevant retrieved chunks
    # -----------------------------------------------------

    for item in fused[:MAX_PASSAGE_SEARCH_CHUNKS]:

        document = documents[item["index"]]

        bm25_score = item["bm25_score"]

        add_candidate(
            candidates,
            question,
            document["text"],
            [document],
            vectorizer,
            "RETRIEVED_CHUNK",
            bm25_score=bm25_score
        )

        paragraphs = split_into_paragraphs(
            document["text"]
        )

        for paragraph in paragraphs:

            add_candidate(
                candidates,
                question,
                paragraph,
                [document],
                vectorizer,
                "PARAGRAPH"
            )

    # -----------------------------------------------------
    # 5. Local adjacent chunk windows
    # -----------------------------------------------------

    windows = get_local_chunk_windows(
        reconstructed,
        relevant_positions
    )

    for window in windows:

        chunks = window["chunks"]

        combined_text = "\n\n".join(
            chunk["text"]
            for chunk in chunks
        )

        combined_text = clean_passage(
            remove_duplicate_lines(combined_text)
        )

        add_candidate(
            candidates,
            question,
            combined_text,
            chunks,
            vectorizer,
            "LOCAL_CHUNK_WINDOW"
        )

    # -----------------------------------------------------
    # 6. Generic list candidates
    # -----------------------------------------------------

    # List groups are extracted from relevant windows, not
    # from every document indiscriminately.

    for window in windows:

        combined_text = "\n\n".join(
            chunk["text"]
            for chunk in window["chunks"]
        )

        list_groups = extract_list_sections(
            combined_text
        )

        for list_text in list_groups:

            add_candidate(
                candidates,
                question,
                list_text,
                window["chunks"],
                vectorizer,
                "LIST_GROUP"
            )

    # -----------------------------------------------------
    # 7. Deduplication
    # -----------------------------------------------------

    deduplicated = {}

    for candidate in candidates:

        key = normalize_phrase(
            candidate["answer"]
        )

        if not key:
            continue

        previous = deduplicated.get(key)

        if (
            previous is None
            or candidate["score"] > previous["score"]
        ):

            deduplicated[key] = candidate

    return list(deduplicated.values())


# =========================================================
# ANSWER COMPLETENESS AND CANDIDATE SELECTION
# =========================================================

def count_list_items(text):

    return sum(
        1
        for line in str(text or "").splitlines()
        if is_list_line(line)
    )


def candidate_structure_priority(candidate):

    if (
        candidate["method"] == "FAQ"
        and candidate["heading_coverage"] >= 0.25
    ):
        return 1

    if (
        candidate["method"] == "TABLE_BLOCK"
        and candidate["coverage"] >= 0.20
    ):
        return 1

    return 0


def select_best_candidate(candidates):

    if not candidates:
        return None

    # Prefer a matching heading before raw term coverage; broad parent
    # sections can contain every query term but the wrong answer.
    candidates.sort(
        key=lambda candidate: (
            candidate_structure_priority(candidate),
            candidate["heading_coverage"],
            candidate["heading_score"],
            candidate["coverage"],
            candidate["score"],
            min(candidate["length"], 6000)
        ),
        reverse=True
    )

    best = candidates[0]
    best_score = best["score"]

    # If another candidate is almost equally relevant and
    # has essentially equal query coverage, prefer its fuller list.
    best_list_count = count_list_items(
        best["answer"]
    )

    for candidate in candidates[1:]:

        score_difference = abs(
            best_score - candidate["score"]
        )

        candidate_list_count = count_list_items(
            candidate["answer"]
        )

        if (
            score_difference <= 0.035
            and candidate_list_count > best_list_count
            and candidate_structure_priority(candidate)
            == candidate_structure_priority(best)
            and candidate["heading_coverage"]
            >= best["heading_coverage"] * 0.98
            and candidate["heading_score"] >= best["heading_score"] * 0.98
            and candidate["coverage"] >= best["coverage"] * 0.98
        ):

            best = candidate
            best_list_count = candidate_list_count

    return best


# =========================================================
# SEARCH RESPONSE HELPERS
# =========================================================

def no_match_response(
    message,
    confidence=0.0,
    query_coverage=0.0,
    results=None
):

    return {
        "status": "no_match",
        "message": message,
        "confidence": round(
            float(confidence),
            4
        ),
        "query_coverage": round(
            float(query_coverage),
            4
        ),
        "results": results or []
    }


# =========================================================
# BM25-ONLY FALLBACK
# =========================================================

def search_bm25_only(question, top_k=5):

    scores = rank_bm25_documents(question)

    order = np.argsort(
        -scores,
        kind="stable"
    )

    results = []

    for index in order:

        score = float(scores[index])

        if score <= 0:
            continue

        document = _documents[int(index)]

        results.append({
            **document,
            "similarity": score,
            "bm25_score": score
        })

        if len(results) >= max(1, int(top_k)):
            break

    if not results:

        return no_match_response(
            "No matching document chunks were found."
        )

    reconstructed = reconstruct_documents(
        _documents
    )

    relevant_positions = defaultdict(set)

    for result in results:

        key = document_identity(result)

        relevant_positions[key].add(
            safe_chunk_index(result)
        )

    windows = get_local_chunk_windows(
        reconstructed,
        relevant_positions
    )

    candidates = []

    for window in windows:

        text = "\n\n".join(
            chunk["text"]
            for chunk in window["chunks"]
        )

        coverage = calculate_weighted_query_coverage(
            question,
            text
        )

        if coverage <= 0:
            continue

        candidates.append({
            "answer": clean_passage(text),
            "coverage": coverage,
            "chunks": window["chunks"],
            "length": len(text)
        })

    if candidates:

        candidates.sort(
            key=lambda item: (
                item["coverage"],
                min(item["length"], 6000)
            ),
            reverse=True
        )

        best = candidates[0]

        return {
            "status": "success",
            "message": "Relevant evidence retrieved using BM25.",
            "confidence": round(
                float(best["coverage"]),
                4
            ),
            "query_coverage": round(
                float(best["coverage"]),
                4
            ),
            "retrieval_method": "BM25_LOCAL_WINDOW",
            "answer": best["answer"],
            "source": build_source_metadata(
                best["chunks"]
            ),
            "results": results
        }

    return {
        "status": "success",
        "message": "Relevant evidence retrieved using BM25.",
        "confidence": round(
            float(results[0]["similarity"]),
            4
        ),
        "query_coverage": 0.0,
        "retrieval_method": "BM25_ONLY",
        "answer": clean_passage(
            results[0]["text"]
        ),
        "source": build_source_metadata(
            [results[0]]
        ),
        "results": results
    }


# =========================================================
# MAIN TF-IDF + BM25 SEARCH
# =========================================================

def search_tfidf(
    question,
    top_k=5,
    threshold=MIN_SIMILARITY
):

    if (
        not isinstance(question, str)
        or not question.strip()
    ):

        return {
            "status": "error",
            "message": "Please enter a valid question.",
            "confidence": 0.0,
            "results": []
        }

    try:

        top_k = max(1, int(top_k))
        threshold = max(0.0, float(threshold))

    except (TypeError, ValueError):

        return {
            "status": "error",
            "message": "Invalid search configuration.",
            "confidence": 0.0,
            "results": []
        }

    ensure_tfidf_index()

    with _index_lock:

        if not _documents:

            return {
                "status": "empty",
                "message": "No document chunks are available in Redis.",
                "confidence": 0.0,
                "results": []
            }

        query = question.strip()

        if (
            _vectorizer is None
            or _tfidf_matrix is None
        ):

            return search_bm25_only(
                query,
                top_k
            )

        # -------------------------------------------------
        # 1. TF-IDF retrieval
        # -------------------------------------------------

        query_vector = _vectorizer.transform(
            [query]
        )

        tfidf_scores = cosine_similarity(
            query_vector,
            _tfidf_matrix
        ).flatten()

        # -------------------------------------------------
        # 2. BM25 retrieval
        # -------------------------------------------------

        bm25_scores = rank_bm25_documents(
            query
        )

        # -------------------------------------------------
        # 3. RRF fusion
        # -------------------------------------------------

        fused = fuse_tfidf_bm25_rankings(
            tfidf_scores,
            bm25_scores,
            candidate_limit=max(
                MAX_FUSED_CANDIDATES,
                top_k
            )
        )

        if not fused:

            return no_match_response(
                "No relevant document chunks were found."
            )

        # -------------------------------------------------
        # 4. Build retrieval result metadata
        # -------------------------------------------------

        results = []

        for item in fused:

            document = _documents[
                item["index"]
            ]

            coverage = calculate_weighted_query_coverage(
                query,
                document["text"],
                _vectorizer
            )

            phrase_bonus = calculate_exact_phrase_bonus(
                query,
                document["text"]
            )

            score = (
                0.65 * item["normalized_rrf"]
                + 0.35 * coverage
                + phrase_bonus
            )

            results.append({
                **document,

                "similarity": round(
                    float(score),
                    4
                ),

                "cosine_similarity": round(
                    item["tfidf_cosine"],
                    4
                ),

                "bm25_score": round(
                    item["bm25_score"],
                    6
                ),

                "tfidf_rank": item["tfidf_rank"],

                "bm25_rank": item["bm25_rank"],

                "rrf_score": round(
                    item["rrf_score"],
                    8
                ),

                "normalized_rrf": round(
                    item["normalized_rrf"],
                    4
                ),

                "weighted_coverage": round(
                    coverage,
                    4
                ),

                "phrase_bonus": round(
                    phrase_bonus,
                    4
                )
            })

        results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        top_results = results[:top_k]

        print("\n========== TF-IDF + BM25 SEARCH ==========")

        print("Question:", query)

        print(
            "Meaningful query terms:",
            meaningful_query_terms(query)
        )

        print(
            "TF-IDF matches:",
            int(np.count_nonzero(tfidf_scores > 0))
        )

        print(
            "BM25 matches:",
            int(np.count_nonzero(bm25_scores > 0))
        )

        print(
            "Fused candidates:",
            len(fused)
        )

        # -------------------------------------------------
        # 5. Reconstruct documents
        # -------------------------------------------------

        reconstructed = reconstruct_documents(
            _documents
        )

        # -------------------------------------------------
        # 6. Generate structurally complete candidates
        # -------------------------------------------------

        candidates = build_candidates(
            query,
            _documents,
            reconstructed,
            _vectorizer,
            fused
        )

        if not candidates:

            return no_match_response(
                "Relevant chunks were retrieved, but no sufficiently supported answer passage was identified.",
                top_results[0]["similarity"],
                0.0,
                top_results
            )

        # -------------------------------------------------
        # 7. Select the most relevant candidate
        # -------------------------------------------------

        print(
            "\n========== TOP 10 ANSWER CANDIDATES =========="
        )

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        for rank, candidate in enumerate(
            candidates[:10],
            start=1
        ):

            print(f"\nRank: {rank}")

            print(
                "Method:",
                candidate["method"]
            )

            print(
                "Score:",
                round(candidate["score"], 4)
            )

            print(
                "Cosine:",
                round(candidate["cosine"], 4)
            )

            print(
                "Coverage:",
                round(candidate["coverage"], 4)
            )

            print(
                "Heading score:",
                round(candidate["heading_score"], 4)
            )

            print(
                "Matched terms:",
                candidate["matched_terms"]
            )

            print(
                "Length:",
                candidate["length"]
            )

            print(
                "List items:",
                count_list_items(candidate["answer"])
            )

            print(
                "Answer preview:",
                candidate["answer"][:500]
            )

            print(
                "Source:",
                candidate["source"]
            )

        print(
            "\n==============================================\n"
        )

        best = select_best_candidate(
            candidates
        )

        if best is None:

            return no_match_response(
                "No answer candidate could be selected.",
                0.0,
                0.0,
                top_results
            )

        # -------------------------------------------------
        # 8. Confidence check
        # -------------------------------------------------

        if best["score"] < threshold:

            return no_match_response(
                "Relevant chunks were retrieved, but the evidence was not strong enough to form a reliable answer.",
                best["score"],
                best["coverage"],
                top_results
            )

        answer = clean_passage(
            best["answer"]
        )

        if not answer:

            return no_match_response(
                "No answer text could be extracted.",
                best["score"],
                best["coverage"],
                top_results
            )

        # -------------------------------------------------
        # 9. Final diagnostics
        # -------------------------------------------------

        print("Candidate count:", len(candidates))

        print(
            "Selected method:",
            best["method"]
        )

        print(
            "Candidate score:",
            round(best["score"], 4)
        )

        print(
            "Candidate cosine:",
            round(best["cosine"], 4)
        )

        print(
            "Candidate coverage:",
            round(best["coverage"], 4)
        )

        print(
            "Heading score:",
            round(best["heading_score"], 4)
        )

        print(
            "Answer length:",
            len(answer)
        )

        print(
            "Source:",
            best["source"].get("source_file")
            if best["source"]
            else None
        )

        print(
            "Pages:",
            best["source"].get("page_numbers")
            if best["source"]
            else None
        )

        print("\nAnswer:\n", answer)

        print("=========================================\n")

        return {
            "status": "success",

            "message": "Relevant answer passage found.",

            "confidence": round(
                float(best["score"]),
                4
            ),

            "query_coverage": round(
                float(best["coverage"]),
                4
            ),

            "retrieval_method": best["method"],

            "answer": answer,

            "source": best["source"],

            "results": top_results
        }


# =========================================================
# PUBLIC ANSWER FUNCTION
# =========================================================

def tfidf_answer(question, top_k=5):

    result = search_tfidf(
        question=question,
        top_k=top_k
    )

    source = result.get("source")

    sources = []

    if source:

        sources.append({
            "source_file": source.get("source_file"),

            "chunk_id": source.get("chunk_id"),

            "page_numbers": source.get("page_numbers"),

            "source_chunks": source.get(
                "source_chunks",
                []
            ),

            "similarity": result.get("confidence")
        })

    if result.get("status") != "success":

        return {
            "answer": result.get(
                "message",
                "No reliable answer found."
            ),

            "confidence": result.get(
                "confidence",
                0.0
            ),

            "engine": (
                "TF-IDF + Cosine Similarity + "
                "BM25 + RRF (Extractive)"
            ),

            "sources": sources,

            "retrieved_chunks": result.get(
                "results",
                []
            )
        }

    return {
        "answer": result["answer"],

        "confidence": result["confidence"],

        "engine": (
            "TF-IDF + Cosine Similarity + "
            "BM25 + RRF (Extractive)"
        ),

        "retrieval_method": result.get(
            "retrieval_method"
        ),

        "source": source,

        "sources": sources,

        "retrieved_chunks": result.get(
            "results",
            []
        )
    }
