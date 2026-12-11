
import re
import math
from collections import Counter


# ============================================================
# TEXT EXTRACTION
# ============================================================

def get_chunk_text(chunk):

    if isinstance(chunk, str):
        return chunk.strip()

    if not isinstance(chunk, dict):
        return ""

    # Prefer explicitly named text fields.
    for key in ("text", "content", "chunk_text", "page_content"):
        value = chunk.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        str(text).lower(),
        flags=re.UNICODE
    )


def normalize_text(text):

    return " ".join(tokenize(text))


# ============================================================
# SENTENCE SEGMENTATION
# ============================================================

def split_into_sentences(text):

    if not isinstance(text, str):
        return []

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ============================================================
# COLLECT SOURCE SENTENCES
# ============================================================

def collect_sentences(retrieved_chunks):

    results = []
    seen = set()

    for chunk_index, chunk in enumerate(retrieved_chunks):

        text = get_chunk_text(chunk)

        if not text:
            continue

        for sentence_index, sentence in enumerate(
            split_into_sentences(text)
        ):

            sentence = sentence.strip()

            # Skip question sentences from the source document.
            if sentence.endswith("?"):
                continue

            normalized = normalize_text(sentence)

            if not normalized or normalized in seen:
                continue

            seen.add(normalized)

            results.append({
                "text": sentence,
                "normalized": normalized,
                "tokens": tokenize(sentence),
                "chunk_index": chunk_index,
                "sentence_index": sentence_index,
                "chunk": chunk
            })

    return results


# ============================================================
# BM25 IDF
# ============================================================

def calculate_idf(documents):

    if not documents:
        return {}

    document_frequency = Counter()

    for document in documents:
        document_frequency.update(set(document))

    total = len(documents)

    return {
        word: math.log(
            1 + (
                total - frequency + 0.5
            ) / (
                frequency + 0.5
            )
        )
        for word, frequency in document_frequency.items()
    }


# ============================================================
# SENTENCE LEVEL BM25
# ============================================================

def calculate_bm25(question, sentences):

    query_tokens = set(tokenize(question))

    if not query_tokens or not sentences:
        return []

    documents = [
        item["tokens"]
        for item in sentences
    ]

    idf = calculate_idf(documents)

    average_length = (
        sum(len(document) for document in documents)
        / len(documents)
    )

    if average_length <= 0:
        return []

    k1 = 1.5
    b = 0.75

    results = []

    for item, document in zip(sentences, documents):

        frequencies = Counter(document)
        document_length = len(document)

        score = 0.0

        for term in query_tokens:

            frequency = frequencies.get(term, 0)

            if frequency == 0:
                continue

            denominator = frequency + k1 * (
                1 - b + b * document_length / average_length
            )

            score += idf.get(term, 0) * (
                frequency * (k1 + 1) / denominator
            )

        results.append({
            **item,
            "score": score
        })

    return results


# ============================================================
# CONTEXT SELECTION
# ============================================================

def select_context(scored_sentences):

    if not scored_sentences:
        return []

    # Group sentences by their original retrieval chunk.
    chunks = {}

    for item in scored_sentences:

        if item["score"] <= 0:
            continue

        chunk_index = item["chunk_index"]

        chunks.setdefault(chunk_index, []).append(item)

    if not chunks:
        return []

    # The first retrieved chunk has the highest retrieval rank.
    # Prefer it when it contains relevant answer sentences.
    best_chunk_index = min(chunks.keys())

    selected = chunks[best_chunk_index]

    # Preserve the original order of sentences.
    selected.sort(
        key=lambda item: item["sentence_index"]
    )

    # Remove duplicate sentences.
    final = []
    seen = set()

    for item in selected:

        normalized = item["normalized"]

        if normalized in seen:
            continue

        seen.add(normalized)
        final.append(item)

    return final

# ============================================================
# ANSWER CONSTRUCTION
# ============================================================

def build_answer(selected):

    if not selected:
        return ""

    answer_parts = []

    for item in selected:

        sentence = item["text"].strip()

        if sentence:
            answer_parts.append(sentence)

    return " ".join(answer_parts)


# ============================================================
# MAIN RULE-BASED GENERATOR
# ============================================================

def rule_based_answer(question, retrieved_chunks):

    if not isinstance(question, str) or not question.strip():
        return "Please enter a valid question."

    if retrieved_chunks is None or len(retrieved_chunks) == 0:
        return "No relevant information was retrieved from the document."

    sentences = collect_sentences(retrieved_chunks)

    if not sentences:
        return "No usable text was found in the retrieved content."

    scored = calculate_bm25(
        question,
        sentences
    )

    if not scored:
        return "No relevant information was found."

    selected = select_context(scored)

    answer = build_answer(selected)

    if not answer:
        return "No relevant information was found in the retrieved content."

    print("\n========== EXTRACTIVE ANSWER ==========")

    for item in sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True
    )[:8]:

        print(
            f"Score: {item['score']:.4f} | "
            f"Chunk: {item['chunk_index']} | "
            f"{item['text'][:200]}"
        )

    print("=======================================")

    return answer
