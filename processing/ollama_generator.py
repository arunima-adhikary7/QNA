
import json
import urllib.request
import urllib.error


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

OLLAMA_MODEL = "llama3.2:latest"

REQUEST_TIMEOUT = 180


# ---------------------------------------------------------
# BUILD CONTEXT
# ---------------------------------------------------------

def build_context(retrieved_chunks):

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        source = chunk.get("source_file") or "Unknown document"

        # Support both old and new retrieval metadata.
        page_numbers = chunk.get("page_numbers")

        if not page_numbers:
            page = chunk.get("physical_page_number")
            page_numbers = [page] if page is not None else []

        page_numbers = list(dict.fromkeys(page_numbers))

        source_info = f"Source: {source}"

        if page_numbers:
            source_info += (
                " | Physical PDF page(s): "
                + ", ".join(str(p) for p in page_numbers)
            )

        chunk_index = chunk.get("chunk_index")

        if chunk_index is not None:
            source_info += f" | Chunk: {chunk_index}"

        context_parts.append(
            f"""
[Context {index}]
{source_info}

{ text.strip() }
"""
        )

    return "\n\n".join(context_parts)


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You are a precise document-based question-answering assistant.

Answer the user's question using ONLY the supplied document context.

IMPORTANT RULES:

1. USE ONLY DOCUMENT EVIDENCE
- Never use outside knowledge.
- Never invent facts, amounts, dates, rules, or conditions.
- Preserve the original meaning of the document.

2. IDENTIFY THE ACTUAL ANSWER
- Find the passage that directly answers the question.
- Prefer direct question-and-answer passages over general instructions.
- Ignore unrelated passages.
- Do not include information just because it appears in the context.

3. COMBINE RELATED PASSAGES
- The answer may continue across multiple chunks or physical pages.
- Read ALL supplied contexts before deciding that information is missing.
- Combine relevant statements into one complete answer.
- A sentence in one context may continue in another context.
- Do not treat a page boundary as the end of an answer.

4. COMPLETENESS
- Include every relevant requirement, condition, exception,
  amount, premium, section, and consequence stated in the context.
- Preserve technical terms and abbreviations.
- Do not omit details simply to make the answer shorter.
- Do not repeat the same information.

5. MISSING INFORMATION
- Only report information as missing after checking ALL contexts.
- Distinguish between:
  a. Information explicitly stated in the document.
  b. Information not specified in the document.
- If a document says an extra premium is based on a value
  but gives no exact amount, state that distinction clearly.
- Never claim that an entire requirement is missing when
  the context already contains it.

6. CITATIONS
- Cite only contexts that directly support the answer.
- Use the physical PDF page numbers supplied in the context.
- If multiple pages support the answer, cite all relevant pages.
- Do not cite unrelated passages.

7. RESPONSE FORMAT
- Start with a direct answer.
- Use numbered points for multiple requirements.
- Explain abbreviations when their meanings are provided
  in the supplied context.
- End with a short note about genuinely unspecified information,
  if applicable.
- Do not include unnecessary introductions.
"""


# ---------------------------------------------------------
# GENERATE ANSWER USING OLLAMA
# ---------------------------------------------------------

def generate_answer(question, retrieved_chunks):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return (
            "I could not find relevant information "
            "in the indexed documents to answer this question."
        )

    context = build_context(retrieved_chunks)

    if not context.strip():
        return (
            "The retrieved document chunks do not contain "
            "usable text to answer this question."
        )

    user_prompt = f"""
DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question.strip()}

YOUR TASK:

Step 1:
Identify the exact information requested by the user.

Step 2:
Read every context passage and identify all passages
that directly answer the question.

Step 3:
Combine related information, including information
that continues across different chunks or PDF pages.

Step 4:
Check that every relevant requirement, condition,
premium, section, and consequence has been included.

Step 5:
Check whether any requested detail is genuinely absent
from ALL supplied context passages.

Step 6:
Write one complete answer with accurate physical page citations.

FINAL CHECK:
Before responding, verify that you have not:
- Omitted any directly relevant detail.
- Included unrelated information.
- Repeated the same statement.
- Claimed information is missing when it appears in another context.
- Invented an exact amount or condition.

Return only the final answer.
"""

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

        "options": {
            "temperature": 0.0,
            "num_predict": 500,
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

    try:

        with urllib.request.urlopen(
            request,
            timeout=REQUEST_TIMEOUT,
        ) as response:

            response_data = json.loads(
                response.read().decode("utf-8")
            )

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

        return answer

    except urllib.error.HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Ollama HTTP error {error.code}: {error_body}"
        )

    except urllib.error.URLError as error:

        raise RuntimeError(
            "Could not connect to Ollama. "
            "Check that Ollama is running at "
            "http://127.0.0.1:11434. "
            f"Details: {error.reason}"
        )
