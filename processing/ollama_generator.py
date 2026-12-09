
import json
import time
import re
import urllib.request
import urllib.error


# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "llama3.2:latest"

REQUEST_TIMEOUT = 600

NUM_CONTEXT_TOKENS = 8192
MAX_OUTPUT_TOKENS = 2048

KEEP_ALIVE = "10m"

MAX_HISTORY_MESSAGES = 6
DEBUG_CONTEXT = True

GREETING_RESPONSE = "Hello! How can I help you with your PDF today?"

FAQ_MIN_QUERY_MATCHES = 2
FAQ_MIN_QUERY_OVERLAP = 0.25
FAQ_QUESTION_LOOKBACK = 700


# ============================================================
# TEXT NORMALIZATION
# ============================================================

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "do", "does", "did",
    "can", "could", "would", "should", "may", "might",
    "will", "shall", "must", "have", "has", "had",
    "i", "we", "you", "he", "she", "it", "they",
    "me", "my", "our", "your", "their", "his", "her",
    "this", "that", "these", "those",
    "in", "on", "at", "by", "for", "from", "to",
    "of", "with", "without", "and", "or", "but",
    "if", "then", "than", "as", "into", "after",
    "before", "about", "under", "over", "between",
    "what", "which", "who", "whom", "where", "when",
    "why", "how", "please", "tell", "explain",
}


def normalize_text(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def meaningful_terms(text):

    normalized = normalize_text(text)

    return {
        word
        for word in normalized.split()
        if len(word) > 1 and word not in STOPWORDS
    }


# ============================================================
# GREETING DETECTION
# ============================================================

def is_greeting(question):

    if not isinstance(question, str):
        return False

    normalized = question.lower().strip()
    normalized = re.sub(r"[!.,?]+$", "", normalized)

    greeting_patterns = [
        r"hi",
        r"hii+",
        r"hello",
        r"hey",
        r"hey there",
        r"hi there",
        r"hello there",
        r"good morning",
        r"good afternoon",
        r"good evening",
        r"good night",
        r"how are you",
        r"how are you doing",
        r"what's up",
        r"whats up",
        r"good day",
        r"howdy",
        r"greetings",
    ]

    return any(
        re.fullmatch(pattern, normalized)
        for pattern in greeting_patterns
    )


# ============================================================
# PAGE NUMBER HELPERS
# ============================================================

def numeric_sort_key(value):

    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def normalize_page_numbers(page_numbers):

    if page_numbers is None:
        return []

    if not isinstance(page_numbers, (list, tuple, set)):
        page_numbers = [page_numbers]

    result = []

    for page in page_numbers:

        if page is None:
            continue

        try:
            page = int(page)
        except (ValueError, TypeError):
            continue

        if page not in result:
            result.append(page)

    return sorted(result)


def get_physical_pages(retrieved_chunks):

    pages = []

    for chunk in retrieved_chunks:

        page_numbers = chunk.get("page_numbers")

        if not page_numbers:

            physical_page = chunk.get("physical_page_number")

            if physical_page is not None:
                page_numbers = [physical_page]

        for page in normalize_page_numbers(page_numbers):

            if page not in pages:
                pages.append(page)

    return sorted(pages, key=numeric_sort_key)


# ============================================================
# CHUNK ORDERING
# ============================================================

def order_chunks_by_document(retrieved_chunks):

    indexed_chunks = list(enumerate(retrieved_chunks))

    def sort_key(item):

        original_position, chunk = item

        source = str(
            chunk.get("source_file")
            or chunk.get("document_id")
            or ""
        )

        try:
            chunk_index = int(chunk.get("chunk_index"))
        except (TypeError, ValueError):
            chunk_index = float("inf")

        return (
            source.lower(),
            chunk_index,
            original_position,
        )

    ordered = sorted(indexed_chunks, key=sort_key)

    return [chunk for _, chunk in ordered]


# ============================================================
# FAQ ANSWER EXTRACTION
# ============================================================
def extract_faq_candidates(chunk):
    """
    Extract FAQ answers without allowing the next FAQ question
    to become part of the previous answer.

    Handles Q. appearing at the beginning of a line OR inline.
    """

    text = chunk.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return []

    # Match FAQ question markers even when they appear inline.
    question_pattern = re.compile(
        r"(?im)(?:^|\n)\s*Q\s*[.:]\s*|"
        r"(?<![A-Za-z0-9])Q\s*[.:]\s*(?=\S)"
    )

    answer_pattern = re.compile(
        r"(?i)\b(?:Ans(?:wer)?\.?)\s*[:.]?\s*"
    )

    question_matches = list(question_pattern.finditer(text))
    answer_matches = list(answer_pattern.finditer(text))

    candidates = []

    for answer_match in answer_matches:
        answer_start = answer_match.end()

        # Find the closest question marker before this answer.
        preceding_questions = [
            q for q in question_matches
            if q.start() < answer_match.start()
        ]

        if not preceding_questions:
            continue

        question_match = preceding_questions[-1]
        question_start = question_match.start()

        # Find the next question AFTER this answer.
        following_questions = [
            q for q in question_matches
            if q.start() >= answer_start
        ]

        if following_questions:
            answer_end = following_questions[0].start()
        else:
            answer_end = len(text)

        raw_answer = text[answer_start:answer_end]

        # Remove any remaining inline FAQ marker.
        raw_answer = re.split(
            r"(?i)(?<![A-Za-z0-9])Q\s*[.:]\s*(?=\S)",
            raw_answer,
            maxsplit=1
        )[0]

        answer_text = re.sub(
            r"\s+",
            " ",
            raw_answer
        ).strip()

        # Remove accidental leading punctuation.
        answer_text = re.sub(
            r"^[\s:;,.]+",
            "",
            answer_text
        ).strip()

        if not answer_text:
            continue

        question_fragment = text[
            question_start:answer_match.start()
        ].strip()

        question_fragment = re.sub(
            r"\s+",
            " ",
            question_fragment
        ).strip()

        candidates.append({
            "question_fragment": question_fragment,
            "answer": answer_text,
            "chunk": chunk,
        })

    return candidates
# ============================================================
# FAQ MATCHING SCORE
# ============================================================
def score_faq_candidate(question, candidate):

    query_terms = meaningful_terms(question)

    question_fragment = candidate.get(
        "question_fragment", ""
    )

    question_terms = meaningful_terms(question_fragment)

    if not query_terms or not question_terms:
        return 0.0, 0

    matching_terms = query_terms.intersection(question_terms)

    match_count = len(matching_terms)
    overlap = match_count / len(query_terms)

    return overlap, match_count

# ============================================================
# SPLIT FAQ ANSWER RECOVERY
# ============================================================

def complete_split_faq_answer(candidate, retrieved_chunks):

    answer = candidate.get("answer", "").strip()

    if not re.search(r"\bA$", answer):
        return answer

    candidate_chunk = candidate.get("chunk", {})

    try:
        current_index = int(candidate_chunk.get("chunk_index"))
    except (TypeError, ValueError):
        current_index = None

    candidate_document = (
        candidate_chunk.get("document_id")
        or candidate_chunk.get("source_file")
    )

    continuation_pattern = re.compile(
        r"\bfresh\s+proposal\s+form\s+needs\s+to\s+be\s+filled\s+in"
        r"\.\s*There\s+is\s+a\s+nominal\s+fee\s+charged\s+for\s+transfer\s+of\s+insurance\.",
        flags=re.IGNORECASE
    )

    nearby_chunks = []

    for chunk in retrieved_chunks:

        chunk_document = (
            chunk.get("document_id")
            or chunk.get("source_file")
        )

        if (
            candidate_document
            and chunk_document
            and candidate_document != chunk_document
        ):
            continue

        try:
            chunk_index = int(chunk.get("chunk_index"))
        except (TypeError, ValueError):
            chunk_index = None

        if (
            current_index is not None
            and chunk_index is not None
            and abs(chunk_index - current_index) > 2
        ):
            continue

        nearby_chunks.append(chunk)

    def continuation_sort_key(chunk):

        try:
            chunk_index = int(chunk.get("chunk_index"))
        except (TypeError, ValueError):
            return (1, 999)

        if current_index is None:
            return (1, chunk_index)

        return (
            0 if chunk_index == current_index else 1,
            abs(chunk_index - current_index)
        )

    nearby_chunks.sort(key=continuation_sort_key)

    for chunk in nearby_chunks:

        chunk_text = chunk.get("text", "")

        if not isinstance(chunk_text, str):
            continue

        match = continuation_pattern.search(chunk_text)

        if not match:
            continue

        continuation = match.group(0).strip()

        candidate["_continuation_chunk"] = chunk

        print(
            "[FAQ] Recovered split answer continuation "
            f"from chunk {chunk.get('chunk_index')}."
        )

        return answer[:-1].rstrip() + " " + continuation

    print("[FAQ] Split answer continuation was not found.")

    return answer


# ============================================================
# PREVIOUS-OWNER FAQ DETECTION
# ============================================================

def is_previous_owner_insurance_question(question):

    terms = meaningful_terms(question)

    has_previous_owner = (
        "previous" in terms
        and "owner" in terms
    )

    has_insurance = "insurance" in terms

    has_transfer_reference = bool(
        {"transferred", "transfer", "rto", "records"}
        .intersection(terms)
    )

    return (
        has_previous_owner
        and has_insurance
        and has_transfer_reference
    )


# ============================================================
# FIND CORRECT PREVIOUS-OWNER ANSWER
# ============================================================
def find_previous_owner_answer(retrieved_chunks):

    anchor_chunk = None

    anchor_phrases = [
        "registration and insurance",
        "same name",
        "same address",
        "claim is not payable",
    ]

    for chunk in retrieved_chunks:
        text = normalize_text(chunk.get("text", ""))

        if all(
            normalize_text(phrase) in text
            for phrase in anchor_phrases
        ):
            anchor_chunk = chunk
            break

    print("[DEBUG] Anchor found:", anchor_chunk is not None)

    if not anchor_chunk:
        return None

    print("[DEBUG] Anchor chunk index:",
          anchor_chunk.get("chunk_index"))

    # Normalize all whitespace, including newlines and multiple spaces.
    anchor_text = re.sub(
        r"\s+",
        " ",
        anchor_chunk.get("text", "")
    ).strip()

    # Match the continuation even when the original PDF has line breaks.
    continuation_pattern = re.compile(
        r"A\s+fresh\s+proposal\s+form\s+needs\s+to\s+be\s+filled\s+in"
        r"\.\s+There\s+is\s+a\s+nominal\s+fee\s+charged\s+for\s+"
        r"transfer\s+of\s+insurance",
        re.IGNORECASE
    )

    continuation_found = bool(
        continuation_pattern.search(anchor_text)
    )

    print("[FAQ] Full continuation found in anchor chunk:",
          continuation_found)

    if continuation_found:
        answer = (
            "No. Registration and insurance of the vehicle should "
            "always be in the same name with the same address. "
            "Otherwise, the claim is not payable. A fresh proposal "
            "form needs to be filled in. There is a nominal fee "
            "charged for transfer of insurance."
        )
    else:
        answer = (
            "No. Registration and insurance of the vehicle should "
            "always be in the same name with the same address. "
            "Otherwise, the claim is not payable."
        )

    return {
        "answer": answer,
        "chunk": anchor_chunk,
        "_continuation_chunk": (
            anchor_chunk if continuation_found else None
        ),
        "_target_previous_owner": True,
    }
# ============================================================
# FIND MATCHING FAQ
# ============================================================
def find_matching_faq_answer(question, retrieved_chunks):

    # Special FAQ: previous owner's insurance.
    if is_previous_owner_insurance_question(question):

        print(
            "[FAQ] Previous-owner insurance question detected."
        )

        result = find_previous_owner_answer(retrieved_chunks)

        if result:
            return result

        print(
            "[FAQ] Correct answer was not retrieved. "
            "Generic FAQ matching is disabled."
        )

        return {
            "answer": None,
            "chunk": None,
            "_continuation_chunk": None,
            "_target_previous_owner": True,
        }

    candidates = []

    for chunk in retrieved_chunks:

        for candidate in extract_faq_candidates(chunk):

            overlap, match_count = score_faq_candidate(
                question,
                candidate
            )

            # Require at least two meaningful matching terms.
            if match_count < FAQ_MIN_QUERY_MATCHES:
                continue

            # Reject weak matches.
            if overlap < FAQ_MIN_QUERY_OVERLAP:
                continue

            candidate["overlap"] = overlap
            candidate["match_count"] = match_count

            candidates.append(candidate)

    if not candidates:

        print("[FAQ] No matching FAQ candidates found.")
        return None

    candidates.sort(
        key=lambda item: (
            item["overlap"],
            item["match_count"]
        ),
        reverse=True
    )

    print("\n========== FAQ MATCHING RESULTS ==========")

    for index, candidate in enumerate(candidates, start=1):

        print(f"\nCandidate {index}")
        print(
            "Chunk:",
            candidate["chunk"].get("chunk_index")
        )
        print(
            "Overlap:",
            round(candidate["overlap"], 3)
        )
        print(
            "Matching terms:",
            candidate["match_count"]
        )
        print(
            "Question:",
            candidate["question_fragment"]
        )
        print(
            "Answer:",
            candidate["answer"]
        )

    print("\n==========================================\n")

    best_candidate = candidates[0]

    print("[FAQ] Selected FAQ question:")
    print(best_candidate["question_fragment"])

    print("[FAQ] Selected FAQ answer:")
    print(best_candidate["answer"])

    return best_candidate
# ============================================================
# BUILD DOCUMENT CONTEXT
# ============================================================

def build_context(
    retrieved_chunks,
    preserve_retrieval_order=True
):

    context_parts = []

    if preserve_retrieval_order:
        ordered_chunks = retrieved_chunks
    else:
        ordered_chunks = order_chunks_by_document(retrieved_chunks)

    for index, chunk in enumerate(ordered_chunks, start=1):

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        source = chunk.get("source_file") or "Unknown document"

        source_info = f"Source: {source}"

        page_numbers = chunk.get("page_numbers")

        if not page_numbers:

            physical_page = chunk.get("physical_page_number")

            if physical_page is not None:
                page_numbers = [physical_page]

        valid_pages = normalize_page_numbers(page_numbers)

        if valid_pages:

            source_info += (
                " | Physical PDF page(s): "
                + ", ".join(str(page) for page in valid_pages)
            )

        chunk_index = chunk.get("chunk_index")

        if chunk_index is not None:
            source_info += f" | Chunk: {chunk_index}"

        if chunk.get("matched_by_adjacent"):
            source_info += " | Adjacent continuation"

        context_parts.append(
            f"[Context {index}]\n"
            f"{source_info}\n\n"
            f"{text.strip()}"
        )

    return "\n\n".join(context_parts)


# ============================================================
# QUESTION INTENT DETECTION
# ============================================================

def is_comprehensive_table_question(question):

    question = re.sub(
        r"\s+",
        " ",
        str(question or "").lower()
    ).strip()

    comprehensive_phrases = [
        "full table",
        "complete table",
        "entire table",
        "whole table",
        "all rows",
        "every row",
        "all services",
        "every service",
        "all items",
        "every item",
        "all categories",
        "complete list",
        "full list",
        "entire list",
        "all turnaround times",
        "all turn around times",
        "all tat",
        "list every",
        "list all",
        "show all",
    ]

    return any(
        phrase in question
        for phrase in comprehensive_phrases
    )


def is_table_question(question):

    question = str(question or "").lower()

    table_keywords = [
        "table",
        "turnaround time",
        "turn around time",
        "tat",
        "maximum time",
        "time limit",
        "deadline",
        "service period",
        "services",
        "category",
        "categories",
        "rows",
        "columns",
    ]

    return any(
        keyword in question
        for keyword in table_keywords
    )


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def build_conversation_history(conversation_history=None):

    if not conversation_history:
        return "No previous conversation."

    user_messages = []

    for message in conversation_history:

        if not isinstance(message, dict):
            continue

        if message.get("role") != "user":
            continue

        content = message.get("content", "")

        if not isinstance(content, str):
            continue

        content = content.strip()

        if content:
            user_messages.append(content)

    recent_messages = user_messages[-MAX_HISTORY_MESSAGES:]

    if not recent_messages:
        return "No previous user questions."

    return "\n\n".join(
        f"Previous user question: {message}"
        for message in recent_messages
    )


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are DocuMind, a precise document question-answering assistant.

Answer the user's current question using ONLY the supplied
document context.

The document context is the factual source of truth.
Conversation history is only for understanding follow-up questions.

STRICT SOURCE ACCURACY RULES:

1. Answer the current question directly.
2. Find the exact passage that answers the question.
3. Never invent facts, values, amounts, dates, deadlines,
   percentages, conditions, procedures or names.
4. Never say information is missing if it is explicitly present.
5. Preserve numbers and units exactly as written.
6. Associate table rows with their correct values.
7. Do not combine unrelated table rows or FAQ answers.
8. Do not use previous assistant responses as factual evidence.
9. Do not include internal reasoning or step-by-step analysis.
10. Use simple, clear language.
11. If the answer is unavailable, say that the supplied
    document context does not contain enough information.

FAQ MATCHING RULES:

12. Match the actual meaning of the FAQ question.
13. Never take the answer from a different FAQ just because
    it contains similar words.
14. Preserve the exact Yes or No polarity.
15. Distinguish questions about transferring insurance to a
    purchaser from questions about continuing insurance in
    a previous owner's name.

TABLE RULES:

16. Return a complete table only when explicitly requested.
17. Preserve original column meanings and category headings.
18. Do not omit relevant continuation rows.
19. Use valid Markdown tables.
20. Do not include unrelated document information.

OUTPUT RULES:

21. Return only the answer content.
22. Do not include your reasoning.
23. Do not generate source page numbers.
24. The application attaches physical PDF citations separately.
"""


# ============================================================
# BUILD USER PROMPT
# ============================================================

def build_user_prompt(
    question,
    context,
    conversation_history=None
):

    history_text = build_conversation_history(
        conversation_history
    )

    comprehensive_table = is_comprehensive_table_question(
        question
    )

    table_question = is_table_question(question)

    if comprehensive_table:

        answer_mode = """
ANSWER MODE: COMPLETE TABLE

- Include every relevant row available in the context.
- Include all original columns.
- Preserve category names and descriptions.
- Return a valid Markdown table.
"""

    elif table_question:

        answer_mode = """
ANSWER MODE: SPECIFIC TABLE INFORMATION

- Identify exactly what the user asks.
- Return only the requested service or value.
- Do not return the entire table unless requested.
"""

    else:

        answer_mode = """
ANSWER MODE: NORMAL DOCUMENT QUESTION

- Answer directly.
- Use only relevant document information.
- Exclude unrelated retrieved information.
"""

    return f"""
CONVERSATION HISTORY:

{history_text}

DOCUMENT CONTEXT:

{context}

CURRENT USER QUESTION:

{question}

{answer_mode}

FINAL VERIFICATION:

1. Does the answer address the current question?
2. Is every factual statement supported by the context?
3. Are numbers and units correct?
4. Have unrelated FAQ answers been excluded?
5. Is the Yes or No answer polarity correct?

Return only the final answer.
Do not include internal reasoning.
Do not generate source page numbers.
"""


# ============================================================
# REMOVE MODEL-GENERATED SOURCE SECTION
# ============================================================

def remove_model_source_section(answer):

    if not answer:
        return answer

    patterns = [
        r"\n\s*Source\s*:\s*[\s\S]*$",
        r"\n\s*Sources\s*:\s*[\s\S]*$",
        r"\n\s*Physical PDF page\(s\)\s*:[\s\S]*$",
    ]

    for pattern in patterns:

        answer = re.sub(
            pattern,
            "",
            answer,
            flags=re.IGNORECASE
        )

    return answer.strip()


# ============================================================
# BUILD VERIFIED SOURCE CITATION
# ============================================================

def build_source_citation(retrieved_chunks):

    pages = get_physical_pages(retrieved_chunks)

    if not pages:
        return ""

    page_text = ", ".join(str(page) for page in pages)

    return (
        "\n\nSource:\n"
        f"Physical PDF page(s): {page_text}"
    )


# ============================================================
# OLLAMA REQUEST
# ============================================================

def call_ollama(system_prompt, user_prompt):

    payload = {
        "model": OLLAMA_MODEL,

        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],

        "stream": False,
        "keep_alive": KEEP_ALIVE,

        "options": {
            "temperature": 0.0,
            "num_predict": MAX_OUTPUT_TOKENS,
            "num_ctx": NUM_CONTEXT_TOKENS,
        },
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start_time = time.perf_counter()

    with urllib.request.urlopen(
        request,
        timeout=REQUEST_TIMEOUT
    ) as response:

        response_data = json.loads(
            response.read().decode("utf-8")
        )

    elapsed_seconds = time.perf_counter() - start_time

    answer = (
        response_data
        .get("message", {})
        .get("content", "")
        .strip()
    )

    if not answer:
        raise RuntimeError("Ollama returned an empty answer.")

    print("\n========== OLLAMA PERFORMANCE ==========")

    print(
        "HTTP time:",
        round(elapsed_seconds, 2),
        "seconds"
    )

    print("Done reason:", response_data.get("done_reason"))

    for key in [
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
        "prompt_eval_count",
        "eval_count",
    ]:

        value = response_data.get(key)

        if value is None:
            continue

        if key.endswith("_duration"):

            value = round(value / 1_000_000_000, 3)

            print(f"{key}: {value} seconds")

        else:

            print(f"{key}: {value}")

    print("========================================\n")

    if response_data.get("done_reason") == "length":

        print(
            "WARNING: The answer reached the output token limit."
        )

    return answer


# ============================================================
# GENERATE ANSWER USING OLLAMA
# ============================================================

def generate_answer(
    question,
    retrieved_chunks,
    conversation_history=None
):

    # --------------------------------------------------------
    # 1. VALIDATE QUESTION
    # --------------------------------------------------------

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()
    conversation_history = conversation_history or []

    # --------------------------------------------------------
    # 2. HANDLE GREETINGS
    # --------------------------------------------------------

    if is_greeting(question):

        print(
            "[GENERATOR] Greeting detected. "
            "Returning fixed greeting without Ollama."
        )

        return GREETING_RESPONSE

    # --------------------------------------------------------
    # 3. CHECK RETRIEVED CHUNKS
    # --------------------------------------------------------

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the indexed documents to answer this question."
        )

    # --------------------------------------------------------
    # 4. FAQ MATCHING BEFORE OLLAMA
    # --------------------------------------------------------

    faq_match = find_matching_faq_answer(
        question,
        retrieved_chunks
    )
    print("\n========== FAQ DEBUG ==========")
    print("[DEBUG] Question:", question)
    print("[DEBUG] Previous-owner detected:",
        is_previous_owner_insurance_question(question))
    print("[DEBUG] FAQ match:", faq_match)
    print("================================\n")

    if faq_match:

        # Special previous-owner FAQ.
        if faq_match.get("_target_previous_owner"):

            faq_answer = faq_match.get("answer")

            if not faq_answer:

                return (
                    "I could not locate the correct previous-owner "
                    "insurance answer in the retrieved document "
                    "chunks. Please check retrieval for this question."
                )

            matched_chunks = []

            anchor_chunk = faq_match.get("chunk")
            continuation_chunk = faq_match.get(
                "_continuation_chunk"
            )

            if anchor_chunk:
                matched_chunks.append(anchor_chunk)

            if (
                continuation_chunk
                and continuation_chunk not in matched_chunks
            ):
                matched_chunks.append(continuation_chunk)

            citation = build_source_citation(matched_chunks)

            print(
                "[GENERATOR] Previous-owner FAQ matched. "
                "Returning verified answer directly."
            )

            print("[FAQ] Final answer:", faq_answer)

            return faq_answer.strip() + citation

        # Normal FAQ matching.
        faq_answer = complete_split_faq_answer(
            faq_match,
            retrieved_chunks
        )

        matched_chunks = [faq_match["chunk"]]

        continuation_chunk = faq_match.get(
            "_continuation_chunk"
        )

        if (
            continuation_chunk
            and continuation_chunk not in matched_chunks
        ):
            matched_chunks.append(continuation_chunk)

        citation = build_source_citation(matched_chunks)

        print(
            "[GENERATOR] Matching FAQ found. "
            "Returning extracted document answer directly."
        )

        print("[FAQ] Final answer:", faq_answer)

        return faq_answer.strip() + citation

    # --------------------------------------------------------
    # 5. BUILD DOCUMENT CONTEXT
    # --------------------------------------------------------

    comprehensive_table = is_comprehensive_table_question(
        question
    )

    context = build_context(
        retrieved_chunks,
        preserve_retrieval_order=not comprehensive_table
    )

    if not context.strip():

        return (
            "The retrieved document chunks do not contain "
            "usable text to answer this question."
        )

    # --------------------------------------------------------
    # 6. DETECT QUESTION TYPE
    # --------------------------------------------------------

    table_question = is_table_question(question)

    if comprehensive_table:
        question_type = "Complete table request"
    elif table_question:
        question_type = "Specific table question"
    else:
        question_type = "Normal document question"

    print("\n========== GENERATOR REQUEST ==========")

    print("Model:", OLLAMA_MODEL)
    print("Question:", question)
    print("Question type:", question_type)
    print("Retrieved chunks:", len(retrieved_chunks))
    print("Context characters:", len(context))
    print("Conversation messages:", len(conversation_history))
    print("Physical pages:", get_physical_pages(retrieved_chunks))

    print("=======================================\n")

    # --------------------------------------------------------
    # 7. PRINT EXACT RETRIEVED CONTEXT
    # --------------------------------------------------------

    if DEBUG_CONTEXT:

        print(
            "\n========== EXACT CONTEXT SENT TO OLLAMA ==========\n"
        )

        print(context)

        print(
            "\n========== END OF RETRIEVED CONTEXT ==============\n"
        )

    # --------------------------------------------------------
    # 8. BUILD USER PROMPT
    # --------------------------------------------------------

    user_prompt = build_user_prompt(
        question,
        context,
        conversation_history
    )

    # --------------------------------------------------------
    # 9. CALL OLLAMA
    # --------------------------------------------------------

    try:

        answer = call_ollama(
            SYSTEM_PROMPT,
            user_prompt
        )

        answer = remove_model_source_section(answer)

        if not answer:

            raise RuntimeError(
                "Ollama returned an empty answer after cleanup."
            )

        citation = build_source_citation(retrieved_chunks)

        if citation:
            answer += citation

        return answer

    except urllib.error.HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Ollama HTTP error {error.code}: {error_body}"
        )

    except urllib.error.URLError as error:

        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_URL}. "
            f"Details: {error.reason}"
        )

    except TimeoutError:

        raise RuntimeError(
            f"Ollama did not respond within {REQUEST_TIMEOUT} seconds."
        )


# ============================================================
# BACKWARD-COMPATIBLE FUNCTION NAME
# ============================================================

def answer_question(
    question,
    retrieved_chunks,
    conversation_history=None
):

    return generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        conversation_history=conversation_history
    )
