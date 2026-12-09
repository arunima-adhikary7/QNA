
import json
import re
import tempfile
import traceback

from time import perf_counter
from pathlib import Path
from typing import Literal

import pymupdf

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
)

from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from extraction.document_parser import parse_pdf

from processing.vector_store import run_vector_pipeline
from processing.retrieval import semantic_search
from processing.ollama_generator import generate_answer

from processing.answer_cache import (
    get_cached_response,
    save_cached_response,
    clear_cache,
)

from processing.chat_store import (
    list_conversations,
    create_conversation,
    get_conversation,
    delete_conversation,
    append_message,
)


# =========================================================
# APPLICATION
# =========================================================

app = FastAPI(
    title="PDF Extraction and RAG Engine",
    description=(
        "PDF extraction, cleaning, chunking, embeddings, "
        "Redis retrieval, LLM and Rule-Based question answering."
    ),
    version="4.2.0",
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# DIRECTORIES
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent

RAW_OUTPUT_DIR = PROJECT_DIR / "parsed_output" / "raw"

CLEANED_INPUT_DIR = PROJECT_DIR / "parsed_output" / "cleaned"


# =========================================================
# REQUEST MODELS
# =========================================================

class AskRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    conversation_id: str | None = None

    # llm = existing Ollama generation
    # rule_based = Python-based answer extraction
    answer_mode: Literal["llm", "rule_based"] = "llm"


class CreateConversationRequest(BaseModel):

    title: str | None = Field(
        default=None,
        max_length=100,
    )


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():

    return {
        "message": "PDF Extraction and RAG Engine is running",
        "version": "4.2.0",
        "docs": "/docs",
        "answer_modes": [
            "llm",
            "rule_based",
        ],
        "endpoints": {
            "full_pdf_text": "/extract/full",
            "page_wise_text": "/extract/page-wise",
            "vectorization": "/vectorize",
            "question_answering": "/ask",
            "conversations": "/conversations",
        },
    }


# =========================================================
# CONVERSATION ENDPOINTS
# =========================================================

@app.get("/conversations")
async def get_all_conversations():

    conversations = await run_in_threadpool(
        list_conversations
    )

    return {
        "conversations": conversations,
        "total": len(conversations),
        "maximum_conversations": 7,
    }


@app.post("/conversations")
async def create_new_conversation(
    request: CreateConversationRequest | None = None,
):

    title = request.title if request else None

    conversation = await run_in_threadpool(
        create_conversation,
        title,
    )

    return {
        "message": "Conversation created successfully.",
        "conversation": conversation,
    }


@app.get("/conversations/{conversation_id}")
async def get_one_conversation(conversation_id: str):

    conversation = await run_in_threadpool(
        get_conversation,
        conversation_id,
    )

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "conversation": conversation,
    }


@app.delete("/conversations/{conversation_id}")
async def remove_conversation(conversation_id: str):

    deleted = await run_in_threadpool(
        delete_conversation,
        conversation_id,
    )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "success": True,
        "message": "Conversation deleted successfully.",
        "conversation_id": conversation_id,
    }


# =========================================================
# FILE NAMING AND JSON SAVING
# =========================================================

def get_safe_filename(filename):

    stem = Path(filename).stem

    stem = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        stem,
    ).strip("_")

    return stem or "document"


def save_raw_json(data, output_filename):

    RAW_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = RAW_OUTPUT_DIR / output_filename

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return output_path


# =========================================================
# PAGE NUMBER VALIDATION
# =========================================================

def parse_page_numbers(page_input, total_pages):

    if not page_input or not page_input.strip():
        return list(range(1, total_pages + 1))

    selected_pages = []

    for part in page_input.split(","):

        part = part.strip()

        if not part:
            raise ValueError("Empty page selection found.")

        if "-" in part:

            values = part.split("-")

            if len(values) != 2:
                raise ValueError(
                    f"Invalid page range: {part}"
                )

            try:
                start = int(values[0].strip())
                end = int(values[1].strip())

            except ValueError:
                raise ValueError(
                    f"Invalid page range: {part}"
                )

            if start < 1 or end < 1:
                raise ValueError(
                    "Page numbers must start from 1."
                )

            if start > end:
                raise ValueError(
                    f"Invalid range: {part}"
                )

            selected_pages.extend(
                range(start, end + 1)
            )

        else:

            try:
                page_number = int(part)

            except ValueError:
                raise ValueError(
                    f"Invalid page number: {part}"
                )

            if page_number < 1:
                raise ValueError(
                    "Page numbers must start from 1."
                )

            selected_pages.append(page_number)

    if any(page > total_pages for page in selected_pages):
        raise ValueError(
            f"PDF contains only {total_pages} physical pages."
        )

    return list(dict.fromkeys(selected_pages))


# =========================================================
# TEXT EXTRACTION HELPERS
# =========================================================

def get_page_text(page_data):

    if not isinstance(page_data, dict):
        return ""

    for key in (
        "text",
        "full_text",
        "extracted_text",
        "plain_text",
    ):

        value = page_data.get(key)

        if isinstance(value, str):
            return value

    blocks = page_data.get("blocks", [])

    if isinstance(blocks, list):

        text_parts = []

        for block in blocks:

            if not isinstance(block, dict):
                continue

            block_text = block.get("text")

            if isinstance(block_text, str) and block_text.strip():
                text_parts.append(block_text)

        return "\n".join(text_parts)

    return ""


# =========================================================
# FORMAT PHYSICAL PAGES
# =========================================================

def format_page_wise_result(extraction_result):

    parser_pages = extraction_result.get("pages", [])

    formatted_pages = []

    for index, page_data in enumerate(parser_pages, start=1):

        if not isinstance(page_data, dict):
            continue

        page_number = page_data.get(
            "physical_page_number",
            page_data.get("page_number", index),
        )

        formatted_pages.append({
            "page_number": page_number,
            "text": get_page_text(page_data),
        })

    return formatted_pages


# =========================================================
# FORMAT LOGICAL PAGES
# =========================================================

def format_logical_page_wise_result(extraction_result):

    parser_logical_pages = extraction_result.get(
        "logical_pages",
        [],
    )

    formatted_logical_pages = []

    for index, page_data in enumerate(
        parser_logical_pages,
        start=1,
    ):

        if not isinstance(page_data, dict):
            continue

        formatted_logical_pages.append({
            "logical_page_number": page_data.get(
                "logical_page_number",
                index,
            ),
            "physical_page_number": page_data.get(
                "physical_page_number"
            ),
            "side": page_data.get("side"),
            "text": get_page_text(page_data),
            "region_bbox": page_data.get("region_bbox"),
            "page_information": page_data.get(
                "page_information"
            ),
        })

    return formatted_logical_pages


# =========================================================
# SHARED PDF PROCESSING
# =========================================================

async def process_uploaded_pdf(file, page_numbers=None):

    filename = file.filename or ""

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file.",
        )

    pdf_bytes = await file.read()

    if not pdf_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded PDF is empty.",
        )

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            pdf_path = Path(temp_dir) / "uploaded.pdf"

            pdf_path.write_bytes(pdf_bytes)

            with pymupdf.open(str(pdf_path)) as document:

                if document.needs_pass:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Encrypted PDFs are not supported yet."
                        ),
                    )

                total_pages = document.page_count

            if page_numbers is None:
                selected_pages = list(
                    range(1, total_pages + 1)
                )
            else:
                selected_pages = page_numbers

            extraction_result = await run_in_threadpool(
                parse_pdf,
                str(pdf_path),
                page_numbers=selected_pages,
            )

            return {
                "filename": filename,
                "total_physical_pages": total_pages,
                "selected_physical_pages": selected_pages,
                "extraction_result": extraction_result,
            }

    except HTTPException:
        raise

    except Exception as error:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"PDF extraction failed: "
                f"{type(error).__name__}: {error}"
            ),
        )

    finally:
        await file.close()


# =========================================================
# ENDPOINT 1: FULL PDF TEXT
# =========================================================

@app.post("/extract/full")
async def extract_full_pdf(file: UploadFile = File(...)):

    result = await process_uploaded_pdf(file)

    extraction_result = result["extraction_result"]

    pages = format_page_wise_result(extraction_result)

    logical_pages = format_logical_page_wise_result(
        extraction_result
    )

    full_text = "\n\n".join(
        page["text"]
        for page in pages
        if page["text"].strip()
    )

    response_data = {
        "filename": result["filename"],
        "total_physical_pages": result["total_physical_pages"],
        "total_extracted_pages": len(pages),
        "total_logical_pages": len(logical_pages),
        "total_characters": len(full_text),
        "full_text": full_text,
        "pages": pages,
        "logical_pages": logical_pages,
    }

    safe_name = get_safe_filename(result["filename"])

    output_path = save_raw_json(
        response_data,
        f"{safe_name}_full.json",
    )

    response_data["saved_to"] = str(
        output_path.relative_to(PROJECT_DIR)
    )

    return response_data


# =========================================================
# ENDPOINT 2: PAGE-WISE TEXT
# =========================================================

@app.post("/extract/page-wise")
async def extract_page_wise(
    file: UploadFile = File(...),
    pages: str = Form(default=""),
):

    filename = file.filename or ""

    try:

        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Please upload a PDF file.",
            )

        pdf_bytes = await file.read()

        if not pdf_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty.",
            )

        with tempfile.TemporaryDirectory() as temp_dir:

            pdf_path = Path(temp_dir) / "uploaded.pdf"

            pdf_path.write_bytes(pdf_bytes)

            with pymupdf.open(str(pdf_path)) as document:

                if document.needs_pass:
                    raise HTTPException(
                        status_code=400,
                        detail="Encrypted PDFs are not supported yet.",
                    )

                total_pages = document.page_count

            try:
                selected_pages = parse_page_numbers(
                    pages,
                    total_pages,
                )

            except ValueError as error:
                raise HTTPException(
                    status_code=400,
                    detail=str(error),
                )

            extraction_result = await run_in_threadpool(
                parse_pdf,
                str(pdf_path),
                page_numbers=selected_pages,
            )

            formatted_pages = format_page_wise_result(
                extraction_result
            )

            formatted_logical_pages = (
                format_logical_page_wise_result(
                    extraction_result
                )
            )

            response_data = {
                "filename": filename,
                "total_physical_pages": total_pages,
                "selected_physical_pages": selected_pages,
                "processed_page_count": len(formatted_pages),
                "total_logical_pages": len(
                    formatted_logical_pages
                ),
                "pages": formatted_pages,
                "logical_pages": formatted_logical_pages,
                "statistics": extraction_result.get(
                    "statistics",
                    {},
                ),
            }

            safe_name = get_safe_filename(filename)

            output_path = save_raw_json(
                response_data,
                f"{safe_name}_page_wise.json",
            )

            response_data["saved_to"] = str(
                output_path.relative_to(PROJECT_DIR)
            )

            return response_data

    except HTTPException:
        raise

    except Exception as error:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"PDF extraction failed: "
                f"{type(error).__name__}: {error}"
            ),
        )

    finally:
        await file.close()


# =========================================================
# ENDPOINT 3: CHUNKING + EMBEDDING + VECTOR STORAGE
# =========================================================

@app.post("/vectorize")
async def vectorize_document():

    CLEANED_INPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cleaned_files = [
        file
        for file in CLEANED_INPUT_DIR.glob("*.json")
        if file.is_file()
    ]

    if not cleaned_files:
        raise HTTPException(
            status_code=404,
            detail=(
                "No cleaned JSON files found. "
                "Run text cleaning before vectorization."
            ),
        )

    latest_file = max(
        cleaned_files,
        key=lambda file: file.stat().st_mtime,
    )

    try:

        result = await run_in_threadpool(
            run_vector_pipeline,
            str(latest_file),
        )

        await run_in_threadpool(clear_cache)

        return {
            "message": (
                "Chunking, embedding and vector storage "
                "completed successfully."
            ),
            "selected_file": latest_file.name,
            "result": result,
            "answer_cache": "cleared",
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"Vectorization failed: "
                f"{type(error).__name__}: {error}"
            ),
        )


# =========================================================
# CHAT HISTORY: CONTEXT-AWARE RETRIEVAL
# =========================================================

def build_retrieval_query(question, conversation_history):

    if not conversation_history:
        return question

    previous_questions = []

    for message in reversed(conversation_history):

        if message.get("role") != "user":
            continue

        content = str(
            message.get("content", "")
        ).strip()

        if content:
            previous_questions.append(content)

        if len(previous_questions) >= 2:
            break

    previous_questions.reverse()

    if not previous_questions:
        return question

    return "\n".join(
        previous_questions + [question]
    )


# =========================================================
# RULE-BASED ANSWER ENGINE
# Works with different PDFs. No document-specific answers.
# =========================================================

# Common words that do not usually help identify an answer.
STOP_WORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were",
    "be", "been", "being", "do", "does", "did", "doing",
    "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "can", "could", "would",
    "should", "will", "shall", "may", "might", "must",
    "have", "has", "had", "having", "of", "at", "in",
    "on", "to", "for", "from", "by", "with", "about",
    "into", "through", "and", "or", "but", "if", "then",
    "than", "that", "this", "these", "those", "it",
    "its", "as", "such", "their", "there", "they",
    "them", "he", "she", "we", "you", "your", "my",
    "our", "me", "i", "please", "explain", "tell",
    "describe", "define", "give", "briefly", "write",
}


def tokenize_text(text):

    words = re.findall(
        r"[a-zA-Z0-9]+",
        str(text).lower(),
    )

    return [
        word
        for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]


def calculate_text_match(query, candidate):

    query_tokens = set(tokenize_text(query))
    candidate_tokens = set(tokenize_text(candidate))

    if not query_tokens or not candidate_tokens:
        return 0.0

    common = query_tokens.intersection(candidate_tokens)

    coverage = len(common) / len(query_tokens)

    precision = len(common) / len(candidate_tokens)

    # Coverage is more important for matching a question.
    return (0.75 * coverage) + (0.25 * precision)


def get_chunk_text(chunk):

    if isinstance(chunk, str):
        return chunk.strip()

    if not isinstance(chunk, dict):
        return ""

    for key in (
        "text",
        "content",
        "chunk_text",
        "page_content",
    ):

        value = chunk.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def split_into_sentences(text):

    text = re.sub(
        r"[ \t]+",
        " ",
        str(text),
    )

    # Split at sentence-ending punctuation.
    # Keep the original sentence text.
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9(])",
        text,
    )

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 15
    ]


def extract_faq_pairs(text):

    """
    Generic FAQ extraction.

    Supports common patterns such as:
    Q. Question
    Ans. Answer

    Q: Question
    Answer: Answer

    It does not contain document-specific questions.
    """

    pattern = re.compile(
        r"(?:^|\n|\s)"
        r"(?:Q(?:uestion)?\s*[.:)]\s*)"
        r"(.*?)"
        r"\s+(?:Ans(?:wer)?\s*[.:)]\s*)"
        r"(.*?)"
        r"(?=(?:\s+Q(?:uestion)?\s*[.:)]\s*)|$)",
        re.IGNORECASE | re.DOTALL,
    )

    pairs = []

    for match in pattern.finditer(text):

        question_text = re.sub(
            r"\s+",
            " ",
            match.group(1),
        ).strip()

        answer_text = re.sub(
            r"\s+",
            " ",
            match.group(2),
        ).strip()

        if question_text and answer_text:

            pairs.append({
                "question": question_text,
                "answer": answer_text,
            })

    return pairs


def rule_based_answer(question, retrieved_chunks):

    """
    Rule-Based answer generation:

    1. Look for FAQ question-answer pairs.
    2. Match the user's question with the FAQ question.
    3. Return the corresponding original answer.
    4. If no suitable FAQ exists, rank PDF sentences.
    5. Return the most relevant original sentences.

    No LLM or Ollama call is made.
    """

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the uploaded document."
        )

    # -----------------------------------------------------
    # METHOD 1: FAQ QUESTION-ANSWER MATCHING
    # -----------------------------------------------------

    faq_candidates = []

    for chunk_index, chunk in enumerate(retrieved_chunks):

        chunk_text = get_chunk_text(chunk)

        if not chunk_text:
            continue

        faq_pairs = extract_faq_pairs(chunk_text)

        for pair in faq_pairs:

            score = calculate_text_match(
                question,
                pair["question"],
            )

            # Also consider answer overlap when questions
            # use different wording.
            answer_score = calculate_text_match(
                question,
                pair["answer"],
            )

            combined_score = (
                0.85 * score
                + 0.15 * answer_score
            )

            faq_candidates.append({
                "question": pair["question"],
                "answer": pair["answer"],
                "score": combined_score,
                "chunk_index": chunk_index,
            })

    if faq_candidates:

        faq_candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        best_faq = faq_candidates[0]

        if best_faq["score"] >= 0.25:

            return best_faq["answer"]

    # -----------------------------------------------------
    # METHOD 2: GENERIC SENTENCE EXTRACTION
    # -----------------------------------------------------

    sentence_candidates = []

    for chunk_index, chunk in enumerate(retrieved_chunks):

        chunk_text = get_chunk_text(chunk)

        if not chunk_text:
            continue

        sentences = split_into_sentences(chunk_text)

        for sentence_index, sentence in enumerate(sentences):

            score = calculate_text_match(
                question,
                sentence,
            )

            if score > 0:

                sentence_candidates.append({
                    "sentence": sentence,
                    "score": score,
                    "chunk_index": chunk_index,
                    "sentence_index": sentence_index,
                })

    sentence_candidates.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    if sentence_candidates:

        # Avoid returning many unrelated sentences.
        best_score = sentence_candidates[0]["score"]

        if best_score >= 0.20:

            selected = []

            seen_sentences = set()

            for candidate in sentence_candidates:

                if len(selected) >= 3:
                    break

                # Keep only reasonably relevant sentences.
                if candidate["score"] < max(
                    0.20,
                    best_score * 0.55,
                ):
                    continue

                sentence = candidate["sentence"]

                normalized = sentence.lower()

                if normalized in seen_sentences:
                    continue

                seen_sentences.add(normalized)

                selected.append(candidate)

            # Restore document order within the selected results.
            selected.sort(
                key=lambda item: (
                    item["chunk_index"],
                    item["sentence_index"],
                )
            )

            if selected:

                return " ".join(
                    item["sentence"]
                    for item in selected
                )

    return (
        "I could not find a sufficiently relevant answer "
        "in the retrieved PDF content. Try rephrasing "
        "your question or using LLM mode."
    )


# =========================================================
# BUILD SOURCE INFORMATION
# =========================================================

def build_sources(retrieved_chunks):

    sources = []

    for chunk in retrieved_chunks:

        if not isinstance(chunk, dict):
            continue

        sources.append({
            "document": chunk.get("source_file"),
            "physical_page_number": chunk.get(
                "physical_page_number"
            ),
            "logical_page_number": chunk.get(
                "logical_page_number"
            ),
            "chunk_index": chunk.get("chunk_index"),
            "distance": chunk.get("distance"),
        })

    return sources


# =========================================================
# ENDPOINT 4: LLM + RULE-BASED QA + CHAT HISTORY
# =========================================================

@app.post("/ask")
async def ask_question(request: AskRequest):

    total_start = perf_counter()

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    answer_mode = request.answer_mode

    timings = {}

    conversation_id = request.conversation_id

    conversation_history = []

    try:

        # -------------------------------------------------
        # STEP 1: LOAD CONVERSATION
        # -------------------------------------------------

        if conversation_id:

            conversation = await run_in_threadpool(
                get_conversation,
                conversation_id,
            )

            if conversation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )

            conversation_history = conversation.get(
                "messages",
                [],
            )

        has_history = bool(conversation_history)

        # -------------------------------------------------
        # STEP 2: CACHE LOOKUP
        # Cache is used only for LLM mode because the
        # existing cache key does not include answer_mode.
        # -------------------------------------------------

        cached_response = None

        if answer_mode == "llm" and not has_history:

            stage_start = perf_counter()

            cached_response = await run_in_threadpool(
                get_cached_response,
                question,
                request.top_k,
            )

            timings["cache_lookup_ms"] = round(
                (perf_counter() - stage_start) * 1000,
                2,
            )

        if cached_response is not None:

            print("\n[ASK] LLM CACHE HIT")

            response_data = {
                **cached_response,
                "cache_hit": True,
                "conversation_id": conversation_id,
                "answer_mode": "llm",
                "engine": "Ollama",
            }

            if conversation_id:

                await run_in_threadpool(
                    append_message,
                    conversation_id,
                    "user",
                    question,
                )

                await run_in_threadpool(
                    append_message,
                    conversation_id,
                    "assistant",
                    response_data.get("answer", ""),
                )

            timings["total_ms"] = round(
                (perf_counter() - total_start) * 1000,
                2,
            )

            response_data["timings"] = timings

            return response_data

        print("\n[ASK] CACHE MISS")
        print(f"[ASK] Selected answer mode: {answer_mode}")

        # -------------------------------------------------
        # STEP 3: BUILD RETRIEVAL QUERY
        # -------------------------------------------------

        retrieval_query = build_retrieval_query(
            question,
            conversation_history,
        )

        # -------------------------------------------------
        # STEP 4: REDIS HYBRID RETRIEVAL
        # Existing retrieval is unchanged.
        # -------------------------------------------------

        stage_start = perf_counter()

        retrieved_chunks = await run_in_threadpool(
            semantic_search,
            retrieval_query,
            request.top_k,
        )

        timings["retrieval_ms"] = round(
            (perf_counter() - stage_start) * 1000,
            2,
        )

        print(
            f"[ASK] Retrieval completed: "
            f"{timings['retrieval_ms']} ms"
        )

        print(
            f"[ASK] Retrieved chunks: "
            f"{len(retrieved_chunks)}"
        )

        # -------------------------------------------------
        # STEP 5: SELECT ANSWER ENGINE
        # -------------------------------------------------

        stage_start = perf_counter()

        if answer_mode == "llm":

            print("[ASK] Starting Ollama generation...")

            answer = await run_in_threadpool(
                generate_answer,
                question,
                retrieved_chunks,
                conversation_history=conversation_history,
            )

            engine_name = "Ollama"

            timings["ollama_generation_ms"] = round(
                (perf_counter() - stage_start) * 1000,
                2,
            )

            print(
                f"[ASK] Ollama generation completed: "
                f"{timings['ollama_generation_ms']} ms"
            )

        elif answer_mode == "rule_based":

            print("[ASK] Starting Rule-Based answer engine...")

            answer = await run_in_threadpool(
                rule_based_answer,
                question,
                retrieved_chunks,
            )

            engine_name = "Rule-Based QA"

            timings["rule_based_processing_ms"] = round(
                (perf_counter() - stage_start) * 1000,
                2,
            )

            print(
                f"[ASK] Rule-Based processing completed: "
                f"{timings['rule_based_processing_ms']} ms"
            )

        else:

            raise HTTPException(
                status_code=400,
                detail="Invalid answer mode.",
            )

        # -------------------------------------------------
        # STEP 6: BUILD SOURCES
        # -------------------------------------------------

        sources = build_sources(retrieved_chunks)

        # -------------------------------------------------
        # STEP 7: BUILD RESPONSE
        # -------------------------------------------------

        response_data = {
            "question": question,
            "answer": answer,
            "answer_mode": answer_mode,
            "engine": engine_name,
            "retrieved_chunks_count": len(retrieved_chunks),
            "sources": sources,
            "cache_hit": False,
            "conversation_id": conversation_id,
        }

        # -------------------------------------------------
        # STEP 8: SAVE CHAT MESSAGES
        # -------------------------------------------------

        if conversation_id:

            await run_in_threadpool(
                append_message,
                conversation_id,
                "user",
                question,
            )

            await run_in_threadpool(
                append_message,
                conversation_id,
                "assistant",
                answer,
            )

        # -------------------------------------------------
        # STEP 9: SAVE CACHE
        # Only LLM responses are cached.
        # -------------------------------------------------

        if (
            answer_mode == "llm"
            and retrieved_chunks
            and not has_history
        ):

            stage_start = perf_counter()

            cache_payload = {
                key: value
                for key, value in response_data.items()
                if key != "conversation_id"
            }

            await run_in_threadpool(
                save_cached_response,
                question,
                cache_payload,
                request.top_k,
            )

            timings["cache_save_ms"] = round(
                (perf_counter() - stage_start) * 1000,
                2,
            )

            print("[ASK] LLM answer saved in SQLite cache.")

        # -------------------------------------------------
        # STEP 10: TOTAL TIME
        # -------------------------------------------------

        timings["total_ms"] = round(
            (perf_counter() - total_start) * 1000,
            2,
        )

        response_data["timings"] = timings

        print("\n========== ASK PERFORMANCE ==========")

        for stage, duration in timings.items():
            print(f"{stage}: {duration} ms")

        print("=====================================\n")

        return response_data

    except HTTPException:
        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        print("\n========== ASK ERROR ==========")

        traceback.print_exc()

        print("================================\n")

        raise HTTPException(
            status_code=500,
            detail=(
                f"Question answering failed: "
                f"{type(error).__name__}: {error}"
            ),
        )
