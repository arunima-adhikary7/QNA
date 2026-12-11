
import re
import threading
import time

from collections import defaultdict

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from processing.vector_store import get_redis_client, KEY_PREFIX


# =========================================================
# CONFIGURATION
# =========================================================

MIN_SIMILARITY = 0.10
MIN_QUERY_COVERAGE = 0.60

MIN_FAQ_SIMILARITY = 0.28
MIN_FAQ_COVERAGE = 0.65

MIN_HEADING_SIMILARITY = 0.12
MIN_HEADING_COVERAGE = 0.50

MIN_PASSAGE_SIMILARITY = 0.025

MIN_CROSS_CHUNK_SIMILARITY = 0.15
MIN_CROSS_CHUNK_COVERAGE = 0.70

IDF_MIN_RATIO = 0.35

TFIDF_NGRAM_RANGE = (1, 3)
TFIDF_MAX_FEATURES = 100000
TFIDF_MAX_DF = 0.80

MAX_ANSWER_LENGTH = 5000
EXACT_PHRASE_BONUS = 0.15

CROSS_CHUNK_WINDOW_SIZES = (2, 3)
MAX_CROSS_CHUNK_CANDIDATES = 500


# =========================================================
# GLOBAL INDEX
# =========================================================

_vectorizer = None
_tfidf_matrix = None
_documents = []

_index_lock = threading.RLock()
_index_loaded = False
_last_refresh_time = None


# =========================================================
# REDIS HELPERS
# =========================================================

def decode_value(value):

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    return value


def decode_redis_hash(redis_hash):

    return {
        decode_value(key): decode_value(value)
        for key, value in redis_hash.items()
    }


def safe_chunk_index(chunk):

    try:
        return int(chunk.get("chunk_index") or 0)
    except (TypeError, ValueError):
        return 0


# =========================================================
# PAGE NUMBER REMOVAL
# =========================================================

def remove_page_number_lines(text):
    """
    Remove standalone PDF page-number lines.

    Examples removed:
        10
        11
        Page 10
        Page 10 of 25
        - 10 -
        | 10 |

    Numbers inside normal sentences are preserved.
    """

    if not isinstance(text, str):
        return ""

    cleaned_lines = []

    for line in text.splitlines():

        value = line.strip()

        if not value:
            cleaned_lines.append(line)
            continue

        # Standalone page number: 10
        if re.fullmatch(r"\d{1,4}", value):
            continue

        # Page 10 or Page 10 of 25
        if re.fullmatch(
            r"(?i)page\s+\d{1,4}(?:\s+of\s+\d{1,4})?",
            value,
        ):
            continue

        # - 10 -, | 10 |, – 10 –
        if re.fullmatch(
            r"[-|–—]\s*\d{1,4}\s*[-|–—]",
            value,
        ):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# =========================================================
# LOAD CHUNKS FROM REDIS
# =========================================================

def load_chunks_from_redis():

    client = get_redis_client()

    documents = []

    print("[TFIDF] Loading chunks from Redis...")

    for redis_key in client.scan_iter(
        match=f"{KEY_PREFIX}*",
        count=500,
    ):

        data = client.hgetall(redis_key)

        if not data:
            continue

        chunk = decode_redis_hash(data)

        text = chunk.get("text", "").strip()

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
            item.get("document_id") or "",
            safe_chunk_index(item),
        )
    )

    print(
        f"[TFIDF] Loaded {len(documents)} chunks."
    )

    return documents


# =========================================================
# RECONSTRUCT DOCUMENTS WITH CHUNK OFFSETS
# =========================================================

def reconstruct_documents(documents):

    grouped = defaultdict(list)

    for chunk in documents:

        group_key = (
            chunk.get("document_id")
            or chunk.get("source_file")
            or chunk.get("redis_key")
        )

        grouped[group_key].append(chunk)

    reconstructed = []

    for group_key, chunks in grouped.items():

        chunks.sort(key=safe_chunk_index)

        combined_parts = []
        chunk_ranges = []

        current_position = 0

        for chunk in chunks:

            chunk_text = chunk["text"]

            if combined_parts:

                combined_parts.append("\n\n")
                current_position += 2

            start = current_position

            combined_parts.append(chunk_text)

            current_position += len(chunk_text)

            end = current_position

            chunk_ranges.append({

                "start": start,

                "end": end,

                "chunk": chunk,

            })

        combined_text = "".join(combined_parts)

        reconstructed.append({

            "document_id": group_key,

            "source_file": chunks[0].get("source_file"),

            "text": combined_text,

            "chunks": chunks,

            "chunk_ranges": chunk_ranges,

        })

    print(
        "[TFIDF] Reconstructed documents:",
        len(reconstructed),
    )

    return reconstructed


# =========================================================
# BUILD TF-IDF INDEX
# =========================================================

def build_tfidf_index():

    global _vectorizer
    global _tfidf_matrix
    global _documents
    global _index_loaded
    global _last_refresh_time

    with _index_lock:

        start_time = time.perf_counter()

        documents = load_chunks_from_redis()

        if not documents:

            _vectorizer = None
            _tfidf_matrix = None
            _documents = []

            _index_loaded = True
            _last_refresh_time = time.time()

            return {
                "status": "empty",
                "chunks_indexed": 0,
            }

        texts = [
            item["text"]
            for item in documents
        ]

        effective_max_df = (
            TFIDF_MAX_DF
            if len(texts) >= 5
            else 1.0
        )

        vectorizer = TfidfVectorizer(

            lowercase=True,

            strip_accents="unicode",

            stop_words=None,

            ngram_range=TFIDF_NGRAM_RANGE,

            max_df=effective_max_df,

            max_features=TFIDF_MAX_FEATURES,

            sublinear_tf=True,

            token_pattern=r"(?u)\b[a-zA-Z0-9_.-]{2,}\b",

            norm="l2",

        )

        try:

            matrix = vectorizer.fit_transform(texts)

        except ValueError as error:

            _vectorizer = None
            _tfidf_matrix = None
            _documents = []

            _index_loaded = True
            _last_refresh_time = time.time()

            print(
                "[TFIDF] Index build error:",
                error,
            )

            return {

                "status": "empty",

                "chunks_indexed": 0,

                "message": str(error),

            }

        _vectorizer = vectorizer
        _tfidf_matrix = matrix
        _documents = documents

        _index_loaded = True
        _last_refresh_time = time.time()

        elapsed = time.perf_counter() - start_time

        result = {

            "status": "success",

            "chunks_indexed": len(documents),

            "vocabulary_size": len(
                vectorizer.vocabulary_
            ),

            "matrix_shape": list(matrix.shape),

            "max_df": effective_max_df,

            "elapsed_seconds": round(elapsed, 3),

        }

        print("\n========== TF-IDF INDEX ==========")

        for key, value in result.items():
            print(f"{key}: {value}")

        print("==================================\n")

        return result


# =========================================================
# ENSURE INDEX
# =========================================================

def ensure_tfidf_index():

    if not _index_loaded:
        return build_tfidf_index()

    return {

        "status": (
            "success"
            if _vectorizer is not None
            else "empty"
        ),

        "chunks_indexed": len(_documents),

    }


# =========================================================
# TEXT HELPERS
# =========================================================

def clean_passage(text):

    if not isinstance(text, str):
        return ""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove standalone PDF page-number lines.
    text = remove_page_number_lines(text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def split_into_paragraphs(text):

    if not isinstance(text, str):
        return []

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    paragraphs = re.split(
        r"\n\s*\n+",
        text,
    )

    return [
        item.strip()
        for item in paragraphs
        if item.strip()
    ]


def normalize_phrase(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text,
    )

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


# =========================================================
# QUERY TERM EXTRACTION
# =========================================================

def get_important_query_terms(
    question,
    vectorizer,
    min_idf_ratio=IDF_MIN_RATIO,
):

    analyzer = vectorizer.build_analyzer()

    tokens = analyzer(question)

    vocabulary = vectorizer.vocabulary_

    idf = vectorizer.idf_

    if not tokens:
        return set()

    max_idf = (
        float(idf.max())
        if len(idf)
        else 1.0
    )

    cutoff = max_idf * min_idf_ratio

    important_terms = {

        token

        for token in tokens

        if token in vocabulary
        and len(token) >= 2
        and idf[vocabulary[token]] >= cutoff

    }

    if not important_terms:

        important_terms = {

            token

            for token in tokens

            if token in vocabulary
            and len(token) >= 2

        }

    return important_terms


def get_query_terms(
    question,
    vectorizer,
    min_idf_ratio=IDF_MIN_RATIO,
):

    return get_important_query_terms(
        question,
        vectorizer,
        min_idf_ratio,
    )


# =========================================================
# QUERY COVERAGE
# =========================================================

def calculate_weighted_query_coverage(
    question,
    candidate_text,
    vectorizer,
):

    analyzer = vectorizer.build_analyzer()

    vocabulary = vectorizer.vocabulary_

    idf = vectorizer.idf_

    query_tokens = set(
        analyzer(question)
    )

    candidate_tokens = set(
        analyzer(candidate_text)
    )

    query_tokens = {

        token

        for token in query_tokens

        if token in vocabulary

    }

    if not query_tokens:
        return 0.0

    total_weight = sum(
        float(idf[vocabulary[token]])
        for token in query_tokens
    )

    matched_weight = sum(

        float(idf[vocabulary[token]])

        for token in query_tokens

        if token in candidate_tokens

    )

    if total_weight <= 0:
        return 0.0

    return matched_weight / total_weight


def calculate_query_coverage(
    question,
    vectorizer,
):

    terms = get_important_query_terms(
        question,
        vectorizer,
    )

    if not terms:
        return 0.0, set()

    return 1.0, terms


# =========================================================
# EXACT PHRASE MATCHING
# =========================================================

def calculate_exact_phrase_bonus(
    question,
    candidate_text,
):

    query = normalize_phrase(question)

    candidate = normalize_phrase(candidate_text)

    if not query or not candidate:
        return 0.0

    if query in candidate:
        return EXACT_PHRASE_BONUS

    query_tokens = query.split()

    if len(query_tokens) < 2:
        return 0.0

    best_bonus = 0.0

    for size in range(
        min(5, len(query_tokens)),
        1,
        -1,
    ):

        for start in range(
            len(query_tokens) - size + 1
        ):

            phrase = " ".join(
                query_tokens[start:start + size]
            )

            if phrase in candidate:

                bonus = (
                    EXACT_PHRASE_BONUS
                    * size
                    / len(query_tokens)
                )

                best_bonus = max(
                    best_bonus,
                    bonus,
                )

    return best_bonus


# =========================================================
# HEADING DETECTION
# =========================================================

def get_heading_information(line):

    if not isinstance(line, str):
        return None

    line = line.strip()

    if not line or len(line) > 180:
        return None

    # Markdown heading.
    match = re.match(
        r"^(#{1,6})\s+(.+?)\s*$",
        line,
    )

    if match:

        return {
            "title": match.group(2).strip(),
            "level": len(match.group(1)),
        }

    # Numbered heading: 1. Introduction / 2.1 Coverage
    match = re.match(
        r"^(\d+(?:\.\d+)*\.?)\s+(.{2,150})$",
        line,
    )

    if match:

        return {
            "title": line,
            "level": 2,
        }

    # Bullet heading ending with colon.
    match = re.match(
        r"^[•●▪◦]\s*(.{2,150}?)\s*:\s*$",
        line,
    )

    if match:

        return {
            "title": match.group(1).strip(),
            "level": "bullet",
        }

    # Ordinary PDF heading ending with colon.
    if (
        line.endswith(":")
        and len(line.split()) <= 15
        and len(line) <= 150
    ):

        return {
            "title": line[:-1].strip(),
            "level": 2,
        }

    # Short standalone uppercase headings.
    if (
        line.isupper()
        and 2 <= len(line.split()) <= 12
        and len(line) <= 120
    ):

        return {
            "title": line,
            "level": 2,
        }

    return None


def is_heading(text):

    if not isinstance(text, str):
        return False

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) != 1:
        return False

    return (
        get_heading_information(lines[0])
        is not None
    )


# =========================================================
# SECTION EXTRACTION
# =========================================================

def extract_heading_sections(document_text):

    if not isinstance(document_text, str):
        return []

    lines = document_text.replace(
        "\r\n", "\n"
    ).replace(
        "\r", "\n"
    ).split("\n")

    sections = []

    current_heading = None
    current_level = None
    current_body = []

    def save_section():

        if not current_heading:
            return

        body = "\n".join(
            current_body
        ).strip()

        if not body:
            return

        sections.append({

            "heading": current_heading["title"],

            "body": body,

            "text": clean_passage(
                current_heading["title"]
                + "\n"
                + body
            ),

        })

    for line in lines:

        heading = get_heading_information(line)

        if heading:

            if current_heading is None:

                current_heading = heading
                current_level = heading["level"]
                current_body = []

                continue

            same_or_higher_level = (

                heading["level"] == current_level

                or (

                    isinstance(heading["level"], int)

                    and isinstance(current_level, int)

                    and heading["level"] < current_level

                )

            )

            if same_or_higher_level:

                save_section()

                current_heading = heading
                current_level = heading["level"]
                current_body = []

                continue

        if current_heading is not None:
            current_body.append(line)

    save_section()

    return sections


# =========================================================
# MAP SECTION TO SOURCE CHUNKS
# =========================================================

def get_section_source_chunks(
    section,
    reconstructed_document,
):

    full_text = reconstructed_document["text"]

    section_text = section["text"]

    heading = section["heading"]

    position = full_text.lower().find(
        heading.lower()
    )

    if position < 0:
        return reconstructed_document["chunks"][:1]

    section_end = position + len(section_text)

    matching_chunks = []

    for item in reconstructed_document["chunk_ranges"]:

        if (
            item["end"] > position
            and item["start"] < section_end
        ):

            matching_chunks.append(
                item["chunk"]
            )

    return matching_chunks


def build_source_metadata(chunks):

    if not chunks:
        return None

    pages = set()

    for chunk in chunks:

        raw_pages = chunk.get("page_numbers")

        if isinstance(raw_pages, str):

            for value in re.findall(
                r"\d+",
                raw_pages,
            ):

                pages.add(int(value))

        elif isinstance(raw_pages, (list, tuple, set)):

            for value in raw_pages:

                try:
                    pages.add(int(value))
                except (TypeError, ValueError):
                    pass

        physical_page = chunk.get(
            "physical_page_number"
        )

        try:

            if physical_page is not None:
                pages.add(int(physical_page))

        except (TypeError, ValueError):
            pass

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
                ),

            }

            for chunk in chunks

        ],

    }


# =========================================================
# SECTION RANKING
# =========================================================

def rank_document_sections(
    question,
    reconstructed_documents,
    vectorizer,
):

    query_terms = get_important_query_terms(
        question,
        vectorizer,
    )

    if not query_terms:
        return None

    query_vector = vectorizer.transform([
        question
    ])

    best_match = None
    best_score = 0.0

    for reconstructed_document in reconstructed_documents:

        sections = extract_heading_sections(
            reconstructed_document["text"]
        )

        if not sections:
            continue

        heading_matrix = vectorizer.transform([
            section["heading"]
            for section in sections
        ])

        complete_matrix = vectorizer.transform([
            section["text"]
            for section in sections
        ])

        heading_scores = cosine_similarity(
            query_vector,
            heading_matrix,
        ).flatten()

        complete_scores = cosine_similarity(
            query_vector,
            complete_matrix,
        ).flatten()

        for index, section in enumerate(sections):

            heading_score = float(
                heading_scores[index]
            )

            complete_score = float(
                complete_scores[index]
            )

            heading_terms = get_important_query_terms(
                section["heading"],
                vectorizer,
            )

            if not heading_terms:
                continue

            heading_coverage = (
                len(
                    query_terms.intersection(
                        heading_terms
                    )
                )
                / len(query_terms)
            )

            if heading_coverage < MIN_HEADING_COVERAGE:
                continue

            if heading_score < MIN_HEADING_SIMILARITY:
                continue

            body_coverage = calculate_weighted_query_coverage(
                question,
                section["text"],
                vectorizer,
            )

            phrase_bonus = calculate_exact_phrase_bonus(
                question,
                section["heading"],
            )

            score = (
                0.65 * heading_score
                + 0.25 * complete_score
                + 0.10 * body_coverage
                + phrase_bonus
            )

            score = min(score, 1.0)

            if score > best_score:

                source_chunks = get_section_source_chunks(
                    section,
                    reconstructed_document,
                )

                best_score = score

                best_match = {

                    **section,

                    "similarity": score,

                    "heading_similarity": heading_score,

                    "heading_coverage": heading_coverage,

                    "document": build_source_metadata(
                        source_chunks
                    ),

                }

    return best_match


# =========================================================
# FAQ EXTRACTION
# =========================================================

def extract_faq_pairs(text):

    if not isinstance(text, str):
        return []

    pattern = re.compile(
        r"(?is)"
        r"(?:^|\n)\s*Q(?:uestion)?\.?\s*"
        r"(.*?)"
        r"\s*Ans(?:wer)?\.?\s*"
        r"(.*?)"
        r"(?=(?:\n\s*Q(?:uestion)?\.?\s)|\Z)"
    )

    pairs = []

    for match in pattern.finditer(text):

        question = clean_passage(
            match.group(1)
        )

        answer = clean_passage(
            match.group(2)
        )

        if question and answer:

            pairs.append({

                "question": question,

                "answer": answer,

            })

    return pairs


# =========================================================
# FAQ RANKING
# =========================================================

def find_best_faq(
    question,
    reconstructed_documents,
    vectorizer,
):

    query_vector = vectorizer.transform([
        question
    ])

    best_pair = None
    best_score = 0.0

    for reconstructed_document in reconstructed_documents:

        pairs = extract_faq_pairs(
            reconstructed_document["text"]
        )

        for pair in pairs:

            faq_vector = vectorizer.transform([
                pair["question"]
            ])

            similarity = float(
                cosine_similarity(
                    query_vector,
                    faq_vector,
                )[0][0]
            )

            coverage = calculate_weighted_query_coverage(
                question,
                pair["question"],
                vectorizer,
            )

            exact_bonus = calculate_exact_phrase_bonus(
                question,
                pair["question"],
            )

            if (
                similarity < MIN_FAQ_SIMILARITY
                or coverage < MIN_FAQ_COVERAGE
            ):
                continue

            score = (
                0.75 * similarity
                + 0.25 * coverage
                + exact_bonus
            )

            score = min(score, 1.0)

            if score > best_score:

                best_score = score

                matching_chunks = []

                faq_question = pair["question"].lower()

                for chunk in reconstructed_document["chunks"]:

                    if faq_question in chunk["text"].lower():
                        matching_chunks.append(chunk)

                if not matching_chunks:

                    matching_chunks = (
                        reconstructed_document["chunks"]
                    )

                best_pair = {

                    **pair,

                    "document": build_source_metadata(
                        matching_chunks
                    ),

                    "similarity": score,

                    "coverage": coverage,

                }

    return best_pair


# =========================================================
# PASSAGE CANDIDATE GENERATION
# =========================================================

def generate_passage_candidates(chunk_text):

    paragraphs = split_into_paragraphs(
        chunk_text
    )

    candidates = []

    for index, paragraph in enumerate(paragraphs):

        candidates.append(paragraph)

        if (
            is_heading(paragraph)
            and index + 1 < len(paragraphs)
        ):

            candidates.append(
                paragraph
                + "\n"
                + paragraphs[index + 1]
            )

    return candidates


# =========================================================
# PASSAGE RANKING
# =========================================================

def rank_passages(
    question,
    chunk_text,
    vectorizer,
):

    candidates = generate_passage_candidates(
        chunk_text
    )

    if not candidates:
        return None

    query_vector = vectorizer.transform([
        question
    ])

    passage_matrix = vectorizer.transform(
        candidates
    )

    similarities = cosine_similarity(
        query_vector,
        passage_matrix,
    ).flatten()

    ranked_indices = np.argsort(
        similarities
    )[::-1]

    best_match = None
    best_score = 0.0

    for index in ranked_indices:

        passage = candidates[int(index)]

        cosine_score = float(
            similarities[int(index)]
        )

        if cosine_score < MIN_PASSAGE_SIMILARITY:
            continue

        coverage = calculate_weighted_query_coverage(
            question,
            passage,
            vectorizer,
        )

        phrase_bonus = calculate_exact_phrase_bonus(
            question,
            passage,
        )

        score = (
            0.75 * cosine_score
            + 0.25 * coverage
            + phrase_bonus
        )

        score = min(score, 1.0)

        if score > best_score:

            best_score = score

            best_match = {

                "answer": clean_passage(passage),

                "similarity": score,

                "cosine_similarity": cosine_score,

                "coverage": coverage,

            }

    return best_match


# =========================================================
# CROSS-CHUNK CANDIDATE GENERATION
# =========================================================

def contains_multiple_faq_questions(text):

    matches = re.findall(
        r"(?im)^\s*Q(?:uestion)?\.?\s+",
        text,
    )

    return len(matches) > 1


def build_cross_chunk_candidates(documents):

    grouped = defaultdict(list)

    for chunk in documents:

        document_id = (
            chunk.get("document_id")
            or chunk.get("source_file")
            or chunk.get("redis_key")
        )

        grouped[document_id].append(chunk)

    candidates = []

    for document_id, chunks in grouped.items():

        chunks.sort(key=safe_chunk_index)

        for window_size in CROSS_CHUNK_WINDOW_SIZES:

            if len(chunks) < window_size:
                continue

            for start in range(
                len(chunks) - window_size + 1
            ):

                window = chunks[
                    start:start + window_size
                ]

                indices = [
                    safe_chunk_index(chunk)
                    for chunk in window
                ]

                if any(
                    indices[i + 1] != indices[i] + 1
                    for i in range(len(indices) - 1)
                ):
                    continue

                combined_text = clean_passage(
                    "\n\n".join(
                        chunk["text"]
                        for chunk in window
                    )
                )

                if contains_multiple_faq_questions(
                    combined_text
                ):
                    continue

                candidates.append({

                    "text": combined_text,

                    "chunks": window,

                    "document_id": document_id,

                    "source_file": window[0].get(
                        "source_file"
                    ),

                    "start_chunk_index": indices[0],

                    "end_chunk_index": indices[-1],

                })

                if (
                    len(candidates)
                    >= MAX_CROSS_CHUNK_CANDIDATES
                ):
                    return candidates

    return candidates


# =========================================================
# CROSS-CHUNK RANKING
# =========================================================

def rank_cross_chunk_candidates(
    question,
    documents,
    vectorizer,
):

    candidates = build_cross_chunk_candidates(
        documents
    )

    if not candidates:
        return None

    query_vector = vectorizer.transform([
        question
    ])

    matrix = vectorizer.transform([
        item["text"]
        for item in candidates
    ])

    similarities = cosine_similarity(
        query_vector,
        matrix,
    ).flatten()

    ranked_indices = np.argsort(
        similarities
    )[::-1]

    best_match = None
    best_score = 0.0

    for index in ranked_indices:

        candidate = candidates[int(index)]

        cosine_score = float(
            similarities[int(index)]
        )

        if cosine_score < MIN_CROSS_CHUNK_SIMILARITY:
            continue

        coverage = calculate_weighted_query_coverage(
            question,
            candidate["text"],
            vectorizer,
        )

        if coverage < MIN_CROSS_CHUNK_COVERAGE:
            continue

        phrase_bonus = calculate_exact_phrase_bonus(
            question,
            candidate["text"],
        )

        score = (
            0.75 * cosine_score
            + 0.25 * coverage
            + phrase_bonus
        )

        score = min(score, 1.0)

        if score > best_score:

            best_score = score

            best_match = {

                "answer": candidate["text"][
                    :MAX_ANSWER_LENGTH
                ],

                "similarity": score,

                "cosine_similarity": cosine_score,

                "coverage": coverage,

                "chunks": candidate["chunks"],

                "source_file": candidate["source_file"],

                "document_id": candidate["document_id"],

                "start_chunk_index": (
                    candidate["start_chunk_index"]
                ),

                "end_chunk_index": (
                    candidate["end_chunk_index"]
                ),

            }

    return best_match


# =========================================================
# EXTRACT RELEVANT PASSAGE
# =========================================================

def extract_relevant_passage(
    question,
    chunk_text,
    vectorizer,
):

    if not chunk_text:
        return ""

    faq_pairs = extract_faq_pairs(
        chunk_text
    )

    best_faq = None
    best_faq_score = 0.0

    query_vector = vectorizer.transform([
        question
    ])

    for pair in faq_pairs:

        faq_vector = vectorizer.transform([
            pair["question"]
        ])

        similarity = float(
            cosine_similarity(
                query_vector,
                faq_vector,
            )[0][0]
        )

        coverage = calculate_weighted_query_coverage(
            question,
            pair["question"],
            vectorizer,
        )

        if (
            similarity >= MIN_FAQ_SIMILARITY
            and coverage >= MIN_FAQ_COVERAGE
        ):

            score = (
                0.75 * similarity
                + 0.25 * coverage
            )

            if score > best_faq_score:

                best_faq_score = score
                best_faq = pair

    if best_faq:
        return clean_passage(
            best_faq["answer"][:MAX_ANSWER_LENGTH]
        )

    sections = extract_heading_sections(
        chunk_text
    )

    best_section = None
    best_score = 0.0

    for section in sections:

        heading_vector = vectorizer.transform([
            section["heading"]
        ])

        heading_score = float(
            cosine_similarity(
                query_vector,
                heading_vector,
            )[0][0]
        )

        coverage = calculate_weighted_query_coverage(
            question,
            section["heading"],
            vectorizer,
        )

        if (
            heading_score >= MIN_HEADING_SIMILARITY
            and coverage >= MIN_HEADING_COVERAGE
        ):

            score = (
                0.75 * heading_score
                + 0.25 * coverage
            )

            if score > best_score:

                best_score = score
                best_section = section

    if best_section:
        return clean_passage(
            best_section["text"][:MAX_ANSWER_LENGTH]
        )

    passage = rank_passages(
        question,
        chunk_text,
        vectorizer,
    )

    if passage:
        return clean_passage(
            passage["answer"][:MAX_ANSWER_LENGTH]
        )

    return ""


# =========================================================
# MAIN SEARCH
# =========================================================

def search_tfidf(
    question,
    top_k=5,
    threshold=MIN_SIMILARITY,
):

    if (
        not isinstance(question, str)
        or not question.strip()
    ):

        return {

            "status": "error",

            "message": "Please enter a valid question.",

            "confidence": 0.0,

            "results": [],

        }

    ensure_tfidf_index()

    with _index_lock:

        if (
            _vectorizer is None
            or _tfidf_matrix is None
            or not _documents
        ):

            return {

                "status": "empty",

                "message": "No document chunks are available in Redis.",

                "confidence": 0.0,

                "results": [],

            }

        query = question.strip()

        query_vector = _vectorizer.transform([
            query
        ])

        if query_vector.nnz == 0:

            return {

                "status": "no_match",

                "message": "No matching terms were found in the document.",

                "confidence": 0.0,

                "results": [],

            }

        coverage, matched_terms = calculate_query_coverage(
            query,
            _vectorizer,
        )

        if coverage < MIN_QUERY_COVERAGE:

            return {

                "status": "no_match",

                "message": (
                    "The document does not contain sufficient "
                    "matching vocabulary for this question."
                ),

                "confidence": 0.0,

                "query_coverage": round(coverage, 4),

                "results": [],

            }

        similarities = cosine_similarity(
            query_vector,
            _tfidf_matrix,
        ).flatten()

        ranked_indices = np.argsort(
            similarities
        )[::-1]

        limit = max(
            1,
            min(int(top_k), len(_documents)),
        )

        results = []

        for index in ranked_indices[:limit]:

            cosine_score = float(
                similarities[index]
            )

            if cosine_score <= 0:
                continue

            document = _documents[int(index)]

            weighted_coverage = calculate_weighted_query_coverage(
                query,
                document["text"],
                _vectorizer,
            )

            phrase_bonus = calculate_exact_phrase_bonus(
                query,
                document["text"],
            )

            combined_score = (
                0.75 * cosine_score
                + 0.25 * weighted_coverage
                + phrase_bonus
            )

            combined_score = min(
                combined_score,
                1.0,
            )

            results.append({

                **document,

                "similarity": round(
                    combined_score, 4
                ),

                "cosine_similarity": round(
                    cosine_score, 4
                ),

                "weighted_coverage": round(
                    weighted_coverage, 4
                ),

            })

        results.sort(
            key=lambda item: item["similarity"],
            reverse=True,
        )

        best_score = (
            results[0]["similarity"]
            if results
            else 0.0
        )

        if best_score < threshold:

            return {

                "status": "no_match",

                "message": (
                    "I couldn't find sufficiently relevant "
                    "information in the document."
                ),

                "confidence": best_score,

                "query_coverage": round(coverage, 4),

                "results": results,

            }

        reconstructed_documents = reconstruct_documents(
            _documents
        )

        answer = None
        answer_document = None
        retrieval_method = None

        # -------------------------------------------------
        # FIRST: FAQ MATCHING
        # -------------------------------------------------

        print("[TFIDF] Searching FAQ questions...")

        best_faq = find_best_faq(
            query,
            reconstructed_documents,
            _vectorizer,
        )

        if best_faq:

            answer = clean_passage(
                best_faq["answer"]
            )

            answer_document = best_faq["document"]

            retrieval_method = "FAQ"

            print(
                "[TFIDF] FAQ matched:",
                best_faq["question"],
            )

            print(
                "[TFIDF] FAQ score:",
                round(best_faq["similarity"], 4),
            )

        # -------------------------------------------------
        # SECOND: FULL DOCUMENT SECTION MATCHING
        # -------------------------------------------------

        if not answer:

            print(
                "[TFIDF] Searching complete document sections..."
            )

            best_section = rank_document_sections(
                query,
                reconstructed_documents,
                _vectorizer,
            )

            if best_section:

                answer = clean_passage(
                    best_section["text"]
                )

                answer_document = best_section["document"]

                retrieval_method = "HEADING_SECTION"

                print(
                    "[TFIDF] Heading matched:",
                    best_section["heading"],
                )

                print(
                    "[TFIDF] Heading score:",
                    round(
                        best_section["heading_similarity"],
                        4,
                    ),
                )

        # -------------------------------------------------
        # THIRD: CROSS-CHUNK MATCHING
        # -------------------------------------------------

        if not answer:

            print(
                "[TFIDF] Searching adjacent chunks..."
            )

            cross_chunk_match = rank_cross_chunk_candidates(
                query,
                _documents,
                _vectorizer,
            )

            if cross_chunk_match:

                answer = clean_passage(
                    cross_chunk_match["answer"]
                )

                answer_document = build_source_metadata(
                    cross_chunk_match["chunks"]
                )

                retrieval_method = "CROSS_CHUNK"

                print(
                    "[TFIDF] Cross-chunk match:",
                    cross_chunk_match["start_chunk_index"],
                    "to",
                    cross_chunk_match["end_chunk_index"],
                )

                print(
                    "[TFIDF] Cross-chunk coverage:",
                    round(
                        cross_chunk_match["coverage"],
                        4,
                    ),
                )

        # -------------------------------------------------
        # FOURTH: NORMAL PASSAGE MATCHING
        # -------------------------------------------------

        if not answer:

            print(
                "[TFIDF] Searching normal passages..."
            )

            best_passage_score = 0.0

            for document in results:

                passage = rank_passages(
                    query,
                    document["text"],
                    _vectorizer,
                )

                if not passage:
                    continue

                if passage["similarity"] > best_passage_score:

                    best_passage_score = passage["similarity"]

                    answer = clean_passage(
                        passage["answer"]
                    )

                    answer_document = build_source_metadata(
                        [document]
                    )

                    retrieval_method = "PASSAGE"

        # -------------------------------------------------
        # VALIDATION
        # -------------------------------------------------

        if not answer or not answer_document:

            return {

                "status": "no_match",

                "message": (
                    "Relevant chunks were retrieved, but a "
                    "reliable answer section could not be identified."
                ),

                "confidence": best_score,

                "query_coverage": round(coverage, 4),

                "results": results,

            }

        # Final cleanup before returning the answer.
        answer = clean_passage(answer)

        print("\n========== TF-IDF RESULT ==========")

        print("Method:", retrieval_method)

        print("Confidence:", round(best_score, 4))

        print("Query coverage:", round(coverage, 4))

        print("Source:", answer_document.get("source_file"))

        print("Pages:", answer_document.get("page_numbers"))

        print("\nAnswer:")
        print(answer)

        print("===================================\n")

        return {

            "status": "success",

            "message": "Relevant answer passage found.",

            "confidence": best_score,

            "query_coverage": round(coverage, 4),

            "retrieval_method": retrieval_method,

            "answer": answer[:MAX_ANSWER_LENGTH],

            "source": answer_document,

            "results": results,

        }


# =========================================================
# GENERATE TF-IDF ANSWER
# =========================================================

def tfidf_answer(question, top_k=5):

    result = search_tfidf(
        question=question,
        top_k=top_k,
    )

    sources = []

    for item in result.get("results", []):

        sources.append({

            "source_file": item.get("source_file"),

            "chunk_id": item.get("chunk_id"),

            "page_numbers": item.get("page_numbers"),

            "similarity": item.get("similarity"),

        })

    if result["status"] != "success":

        return {

            "answer": result["message"],

            "confidence": result["confidence"],

            "engine": "TF-IDF + Cosine Similarity",

            "sources": sources,

            "retrieved_chunks": result.get(
                "results", []
            ),

        }

    return {

        "answer": result["answer"],

        "confidence": result["confidence"],

        "engine": "TF-IDF + Cosine Similarity",

        "retrieval_method": result.get(
            "retrieval_method"
        ),

        "source": result.get("source"),

        "sources": sources,

        "retrieved_chunks": result["results"],

    }


# =========================================================
# REFRESH INDEX
# =========================================================

def refresh_tfidf_index():

    print(
        "[TFIDF] Refreshing index from Redis..."
    )

    return build_tfidf_index()


# =========================================================
# INDEX INFORMATION
# =========================================================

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

            "last_refresh_time": _last_refresh_time,

        }
