
import json
import time
import urllib.request
import urllib.error


# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

OLLAMA_MODEL = "llama3.2:latest"

REQUEST_TIMEOUT = 600

MAX_OUTPUT_TOKENS = 400

KEEP_ALIVE = "10m"


# ============================================================
# BUILD DOCUMENT CONTEXT
# ============================================================

def build_context(retrieved_chunks):

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        source = chunk.get("source_file") or "Unknown document"

        # Get physical page numbers.
        page_numbers = chunk.get("page_numbers")

        if not page_numbers:
            page = chunk.get("physical_page_number")
            page_numbers = [page] if page is not None else []

        # Remove duplicate page numbers.
        page_numbers = list(dict.fromkeys(page_numbers))

        source_info = f"Source: {source}"

        if page_numbers:
            source_info += (
                " | Physical PDF page(s): "
                + ", ".join(str(page) for page in page_numbers)
            )

        chunk_index = chunk.get("chunk_index")

        if chunk_index is not None:
            source_info += f" | Chunk: {chunk_index}"

        context_parts.append(
            f"[Context {index}]\n"
            f"{source_info}\n\n"
            f"{text.strip()}"
        )

    return "\n\n".join(context_parts)


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a document question-answering assistant.

Answer the user's question using only the supplied document context.

Instructions:

1. Identify the passage that directly answers the user's question.
2. Use other retrieved passages only when they clearly provide additional information relevant to the same question.
3. Do not combine answers to different questions.
4. Do not invent facts or requirements.
5. Preserve important conditions, exceptions, amounts, and deadlines.
6. If the answer is not available in the context, clearly say that the document does not provide enough information.
7. Write a direct, concise answer.
8. Do not repeat the same information.
9. Do not include your reasoning or intermediate analysis.
10. Do not create sections such as "Matching passage", "Relevant conditions", or "Final answer".
11. Include physical PDF page citations at the end.

Return only:

Answer: [Direct answer]

Source: Physical PDF page(s) [page numbers]
"""

# ============================================================
# BUILD USER PROMPT
# ============================================================

def build_user_prompt(question, context):

    return f"""
DOCUMENT CONTEXT:

{context}


USER QUESTION:

{question}


INSTRUCTIONS:

Answer the user's question using the document context.

First identify the matching question-and-answer passage, if one exists.

Preserve all relevant conditions, requirements, exceptions and deadlines.

Do not combine answers belonging to different FAQ questions.

Check adjacent contexts only for genuine continuations of the
matching answer.

Include accurate physical PDF page citations.

Return only the final answer.
"""


# ============================================================
# GENERATE ANSWER USING OLLAMA
# ============================================================

def generate_answer(question, retrieved_chunks):

    # --------------------------------------------------------
    # 1. VALIDATE INPUT
    # --------------------------------------------------------

    if not isinstance(question, str) or not question.strip():

        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the indexed documents to answer this question."
        )

    question = question.strip()

    # --------------------------------------------------------
    # 2. BUILD CONTEXT
    # --------------------------------------------------------

    context = build_context(retrieved_chunks)

    if not context.strip():

        return (
            "The retrieved document chunks do not contain "
            "usable text to answer this question."
        )

    print("\n========== OLLAMA REQUEST ==========")
    print("Model:", OLLAMA_MODEL)
    print("Question:", question)
    print("Retrieved chunks:", len(retrieved_chunks))
    print("Context characters:", len(context))
    print("===================================\n")

    # --------------------------------------------------------
    # 3. BUILD PROMPT
    # --------------------------------------------------------

    user_prompt = build_user_prompt(
        question,
        context
    )

    # --------------------------------------------------------
    # 4. BUILD OLLAMA PAYLOAD
    # --------------------------------------------------------

    payload = {

        "model": OLLAMA_MODEL,

        "messages": [

            {
                "role": "system",
                "content": SYSTEM_PROMPT,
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

        },

    }

    request = urllib.request.Request(

        OLLAMA_URL,

        data=json.dumps(payload).encode("utf-8"),

        headers={
            "Content-Type": "application/json",
        },

        method="POST",

    )

    # --------------------------------------------------------
    # 5. SEND REQUEST TO OLLAMA
    # --------------------------------------------------------

    start_time = time.perf_counter()

    try:

        with urllib.request.urlopen(
            request,
            timeout=REQUEST_TIMEOUT
        ) as response:

            response_data = json.loads(
                response.read().decode("utf-8")
            )

        elapsed_seconds = time.perf_counter() - start_time

        # ----------------------------------------------------
        # 6. EXTRACT ANSWER
        # ----------------------------------------------------

        answer = (
            response_data
            .get("message", {})
            .get("content", "")
            .strip()
        )

        if not answer:

            raise RuntimeError(
                "Ollama returned an empty answer."
            )

        # ----------------------------------------------------
        # 7. PERFORMANCE INFORMATION
        # ----------------------------------------------------

        print("\n========== OLLAMA PERFORMANCE ==========")

        print(
            "Total HTTP time:",
            round(elapsed_seconds, 2),
            "seconds"
        )

        for key in [
            "total_duration",
            "load_duration",
            "prompt_eval_duration",
            "eval_duration",
            "prompt_eval_count",
            "eval_count",
        ]:

            value = response_data.get(key)

            if value is not None:

                if key.endswith("_duration"):

                    value = round(value / 1_000_000_000, 3)

                    print(f"{key}: {value} seconds")

                else:

                    print(f"{key}: {value}")

        print("========================================\n")

        # ----------------------------------------------------
        # 8. RETURN FINAL ANSWER
        # ----------------------------------------------------

        return answer

    # --------------------------------------------------------
    # 9. HANDLE HTTP ERRORS
    # --------------------------------------------------------

    except urllib.error.HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Ollama HTTP error {error.code}: {error_body}"
        )

    # --------------------------------------------------------
    # 10. HANDLE CONNECTION ERRORS
    # --------------------------------------------------------

    except urllib.error.URLError as error:

        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_URL}. "
            f"Details: {error.reason}"
        )

    # --------------------------------------------------------
    # 11. HANDLE TIMEOUT
    # --------------------------------------------------------

    except TimeoutError:

        raise RuntimeError(
            f"Ollama did not respond within "
            f"{REQUEST_TIMEOUT} seconds."
        )
