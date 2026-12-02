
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

{text.strip()}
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
- Read ALL supplied contexts before deciding that information is missing.
- The answer may continue across multiple chunks or physical pages.
- Combine relevant statements into one complete answer.
- A sentence in one context may continue in another context.
- Do not treat a page boundary as the end of an answer.
- Check adjacent passages for continuation when relevant.

4. COMPLETENESS
- Include every relevant requirement, condition, exception,
  amount, premium, section, and consequence stated in the context.
- Preserve technical terms and abbreviations.
- Do not omit details simply to make the answer shorter.
- Do not repeat the same information.

5. REQUIREMENT COUNTING AND PRESERVATION
- Identify every distinct requirement or condition that answers
  the user's question.
- Treat requirements as separate when they describe different
  actions, responsible parties, stages, or deadlines.
- Do not merge two requirements just because they have
  the same numerical value.
- If the document contains three separate conditions,
  preserve all three in the answer.
- Preserve the responsible person or organization,
  the required action, and the corresponding time limit.
- Never assume that two identical numbers represent
  the same requirement.
- Before writing the answer, check that every identified
  requirement is represented in the final response.

6. MISSING INFORMATION
- Only report information as missing after checking ALL contexts.
- Distinguish between:
  a. Information explicitly stated in the document.
  b. Information not specified in the document.
- If a document says an extra premium is based on a value
  but gives no exact amount, state that distinction clearly.
- Never claim that an entire requirement is missing when
  the context already contains it.

7. CITATIONS
- Cite only contexts that directly support the answer.
- Use the physical PDF page numbers supplied in the context.
- If multiple pages support the answer, cite all relevant pages.
- Do not cite unrelated passages.
- Use this citation format:
  (Physical PDF page: X)
  or
  (Physical PDF pages: X, Y)
- Never invent page numbers.

8. RESPONSE FORMAT
- Start with a direct answer.
- Use numbered points for multiple requirements.
- Explain abbreviations when their meanings are provided
  in the supplied context.
- End with a short note about genuinely unspecified information,
  if applicable.
- Do not include unnecessary introductions.
- Return only the final answer, not your internal analysis.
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

    # Debugging: inspect exactly what is sent to Ollama.
    print("\n========== RETRIEVED CONTEXT ==========")
    print(context)
    print("=======================================\n")

    user_prompt = f"""
DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question.strip()}

TASK:

Read all supplied context passages carefully.

Identify every distinct statement that directly answers
the user's question.

For each distinct requirement, condition, or time limit,
identify:
- Who is responsible?
- What action must be performed?
- What is the specified time limit or amount?
- Is this separate from the other requirements?

Important:
- Preserve separate requirements even if they contain
  identical numbers or time limits.
- Combine information that continues across different
  contexts or physical PDF pages.
- Do not combine unrelated requirements.
- Do not omit a relevant condition.
- Do not include unrelated information.
- Do not invent missing details.

Before writing the answer, verify that every distinct
relevant requirement identified in the context is included.

Return only the complete final answer with accurate
physical PDF page citations.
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
            "num_predict": 700,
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
