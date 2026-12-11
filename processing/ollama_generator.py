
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


# ============================================================
# TEXT UTILITIES
# ============================================================

def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def is_greeting(question):
    if not isinstance(question, str):
        return False

    normalized = question.lower().strip()
    normalized = re.sub(r"[!.,?]+$", "", normalized)

    greetings = {
        "hi", "hii", "hello", "hey",
        "hey there", "hi there", "hello there",
        "good morning", "good afternoon",
        "good evening", "good night",
        "how are you", "how are you doing",
        "what's up", "whats up", "good day",
        "howdy", "greetings"
    }

    return normalized in greetings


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

    return sorted(result, key=numeric_sort_key)


def get_chunk_pages(chunk):
    if not isinstance(chunk, dict):
        return []

    page_numbers = chunk.get("page_numbers")

    if not page_numbers:
        physical_page = chunk.get("physical_page_number")

        if physical_page is not None:
            page_numbers = [physical_page]

    return normalize_page_numbers(page_numbers)


def get_physical_pages(retrieved_chunks):
    pages = []

    for chunk in retrieved_chunks or []:
        for page in get_chunk_pages(chunk):
            if page not in pages:
                pages.append(page)

    return sorted(pages, key=numeric_sort_key)


# ============================================================
# SOURCE CITATIONS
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
# CHUNK ORDERING
# ============================================================

def order_chunks_by_document(retrieved_chunks):
    indexed_chunks = list(enumerate(retrieved_chunks or []))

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
            original_position
        )

    ordered = sorted(indexed_chunks, key=sort_key)

    return [chunk for _, chunk in ordered]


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
        ordered_chunks = order_chunks_by_document(
            retrieved_chunks
        )

    for index, chunk in enumerate(ordered_chunks, start=1):
        if not isinstance(chunk, dict):
            continue

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        source = (
            chunk.get("source_file")
            or "Unknown document"
        )

        source_info = f"Source: {source}"

        pages = get_chunk_pages(chunk)

        if pages:
            source_info += (
                " | Physical PDF page(s): "
                + ", ".join(str(page) for page in pages)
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
# QUESTION INTENT
# ============================================================

def is_comprehensive_table_question(question):
    question = re.sub(
        r"\s+",
        " ",
        str(question or "").lower()
    ).strip()

    phrases = [
        "full table",
        "complete table",
        "entire table",
        "whole table",
        "all rows",
        "every row",
        "complete list",
        "full list",
        "entire list",
        "list all",
        "list every",
        "show all"
    ]

    return any(phrase in question for phrase in phrases)

def is_table_question(question):
    question = re.sub(
        r"\s+",
        " ",
        str(question or "").lower()
    ).strip()

    patterns = [
        r"\btable\b",
        r"\brows?\b",
        r"\bcolumns?\b",
        r"\bturnaround time\b",
        r"\bturn around time\b",
        r"\bmaximum time\b",
        r"\btime limit\b",
        r"\bdeadline\b",
        r"\bhow many days\b",
        r"\bwithin how many days\b",
        r"\btime period\b",
    ]

    return any(
        re.search(pattern, question)
        for pattern in patterns
    )
# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are DocuMind, a precise document question-answering assistant.

Your task is to answer the user's CURRENT question using the
provided document context.

SOURCE PRIORITY:

1. The supplied document context is the factual source.
2. Conversation history may help interpret a follow-up question.
3. Conversation history is NOT a source of factual information.
4. Never use previous assistant answers as evidence.
5. Never use outside knowledge to fill gaps in the document.

ACCURACY RULES:

1. Answer the current question directly.
2. Identify the passage that actually answers the question.
3. Do not combine unrelated passages or FAQ entries.
4. Preserve the meaning and conditions in the source.
5. Preserve numbers, dates, percentages, amounts and units.
6. Preserve Yes/No polarity.
7. Do not invent missing information.
8. Do not omit important qualifications or exceptions.
9. Do not change the meaning when simplifying language.
10. If the context does not contain the answer, clearly say so.

FAQ RULES:

11. Match the meaning of the FAQ question, not just shared words.
12. Keep the answer associated with its correct question.
13. Do not include the next FAQ question in the current answer.
14. Do not combine answers from different FAQ entries.

TABLE RULES:

15. Associate each row with its correct column values.
16. Do not mix values between rows.
17. Return the complete table only when explicitly requested.
18. Preserve the original headings and units.
19. Include relevant continuation rows when available.
20. Use valid Markdown tables when presenting tables.

OUTPUT RULES:

21. Use simple and clear language.
22. Return only the final answer.
23. Do not reveal internal reasoning.
24. Do not generate source page numbers.
25. The application adds source citations separately.
26. Do not begin answers with phrases such as
    "Based on the provided document context".

27. Do not repeat the user's question in the answer.

28. For questions asking what is suitable for the user,
    present the relevant options and conditions from the document.
    Do not assume the user's personal requirements.

29. Do not combine unrelated retrieved passages merely
    because they come from the same document.

30. Keep answers concise while preserving important details.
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
- Include all original columns available in the context.
- Preserve category names, descriptions and values.
- Return a valid Markdown table.
"""

    elif table_question:
        answer_mode = """
ANSWER MODE: SPECIFIC TABLE INFORMATION

- Identify exactly what the user asks.
- Return only the requested information.
- Do not return the entire table unless requested.
"""

    else:
        answer_mode = """
ANSWER MODE: NORMAL DOCUMENT QUESTION

- Answer the question directly.
- Use only relevant document information.
- Exclude unrelated retrieved information.
- Preserve important conditions and qualifications.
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
4. Have unrelated passages been excluded?
5. Is the Yes/No polarity correct?
6. Have important conditions been preserved?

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
        r"\n\s*\*{0,2}Sources?\*{0,2}\s*:\s*[\s\S]*$",
        r"\n\s*\*{0,2}Physical PDF page\(s\)\*{0,2}\s*:[\s\S]*$"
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
# OLLAMA REQUEST
# ============================================================

def call_ollama(system_prompt, user_prompt):
    payload = {
        "model": OLLAMA_MODEL,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        "stream": False,
        "keep_alive": KEEP_ALIVE,

        "options": {
            "temperature": 0.0,
            "num_predict": MAX_OUTPUT_TOKENS,
            "num_ctx": NUM_CONTEXT_TOKENS
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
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
        "eval_count"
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
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()
    conversation_history = conversation_history or []
    retrieved_chunks = retrieved_chunks or []

    # 1. Greeting
    if is_greeting(question):
        return GREETING_RESPONSE

    # 2. Validate retrieval
    if not retrieved_chunks:
        return (
            "I could not find relevant information "
            "in the indexed documents to answer this question."
        )

    # 3. Build context directly from retrieved chunks.
    # No rule-based FAQ answer is returned in AI mode.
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

    # 4. Determine question type
    if comprehensive_table:
        question_type = "Complete table request"
    elif is_table_question(question):
        question_type = "Specific table question"
    else:
        question_type = "Normal document question"

    # 5. Debug information
    print("\n========== GENERATOR REQUEST ==========")
    print("Model:", OLLAMA_MODEL)
    print("Question:", question)
    print("Question type:", question_type)
    print("Retrieved chunks:", len(retrieved_chunks))
    print("Context characters:", len(context))
    print("Conversation messages:", len(conversation_history))
    print("Physical pages:", get_physical_pages(retrieved_chunks))
    print("=======================================\n")

    if DEBUG_CONTEXT:
        print(
            "\n========== EXACT CONTEXT SENT TO OLLAMA ==========\n"
        )

        print(context)

        print(
            "\n========== END OF RETRIEVED CONTEXT ==============\n"
        )

    # 6. Build prompt
    user_prompt = build_user_prompt(
        question,
        context,
        conversation_history
    )

    # 7. Call Ollama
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

        # Citations are based on chunks actually supplied to Ollama.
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
# BACKWARD-COMPATIBLE FUNCTION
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
