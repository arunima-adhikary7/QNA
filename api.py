
import json
import re
import tempfile
import traceback
from time import perf_counter

from pathlib import Path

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


# ---------------------------------------------------------
# APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="PDF Extraction and RAG Engine",
    description=(
        "Extract PDF text, process selected pages, "
        "generate embeddings, store vectors, "
        "perform semantic search and answer questions "
        "using Ollama."
    ),
    version="3.1.0",
)


# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# DIRECTORIES
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

RAW_OUTPUT_DIR = PROJECT_DIR / "parsed_output" / "raw"

CLEANED_INPUT_DIR = PROJECT_DIR / "parsed_output" / "cleaned"


# ---------------------------------------------------------
# QUESTION REQUEST MODEL
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# HOME
# ---------------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "PDF Extraction and RAG Engine is running",
        "docs": "/docs",
        "endpoints": {
            "full_pdf_text": "/extract/full",
            "page_wise_text": "/extract/page-wise",
            "vectorization": "/vectorize",
            "semantic_question_answering": "/ask",
        },
    }


# ---------------------------------------------------------
# FILE NAMING AND JSON SAVING
# ---------------------------------------------------------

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

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return output_path


# ---------------------------------------------------------
# PAGE NUMBER VALIDATION
# ---------------------------------------------------------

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
                raise ValueError(f"Invalid page range: {part}")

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

    if any(
        page > total_pages
        for page in selected_pages
    ):

        raise ValueError(
            f"PDF contains only {total_pages} physical pages."
        )

    return list(dict.fromkeys(selected_pages))


# ---------------------------------------------------------
# TEXT EXTRACTION HELPERS
# ---------------------------------------------------------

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

            if (
                isinstance(block_text, str)
                and block_text.strip()
            ):

                text_parts.append(block_text)

        return "\n".join(text_parts)

    return ""


def format_page_wise_result(extraction_result):

    parser_pages = extraction_result.get("pages", [])

    formatted_pages = []

    for index, page_data in enumerate(
        parser_pages,
        start=1,
    ):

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


# ---------------------------------------------------------
# SHARED PDF PROCESSING
# ---------------------------------------------------------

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

            extraction_result = parse_pdf(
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

        raise HTTPException(
            status_code=500,
            detail=(
                f"PDF extraction failed: "
                f"{type(error).__name__}: {error}"
            ),
        )

    finally:

        await file.close()


# ---------------------------------------------------------
# ENDPOINT 1: FULL PDF TEXT
# ---------------------------------------------------------

@app.post("/extract/full")
async def extract_full_pdf(
    file: UploadFile = File(...),
):

    result = await process_uploaded_pdf(file)

    extraction_result = result["extraction_result"]

    pages = format_page_wise_result(
        extraction_result
    )

    full_text = "\n\n".join(
        page["text"]
        for page in pages
        if page["text"].strip()
    )

    logical_pages = extraction_result.get(
        "logical_pages",
        [],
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

    safe_name = get_safe_filename(
        result["filename"]
    )

    output_path = save_raw_json(
        response_data,
        f"{safe_name}_full.json",
    )

    response_data["saved_to"] = str(
        output_path.relative_to(PROJECT_DIR)
    )

    return response_data


# ---------------------------------------------------------
# ENDPOINT 2: PAGE-WISE TEXT
# ---------------------------------------------------------

@app.post("/extract/page-wise")
async def extract_page_wise(
    file: UploadFile = File(...),
    pages: str = Form(default=""),
):

    filename = file.filename or ""

    if not filename.lower().endswith(".pdf"):

        await file.close()

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file.",
        )

    try:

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
                        detail=(
                            "Encrypted PDFs are not supported yet."
                        ),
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

            extraction_result = parse_pdf(
                str(pdf_path),
                page_numbers=selected_pages,
            )

            formatted_pages = format_page_wise_result(
                extraction_result
            )

            response_data = {
                "filename": filename,
                "total_physical_pages": total_pages,
                "selected_physical_pages": selected_pages,
                "processed_page_count": len(formatted_pages),
                "pages": formatted_pages,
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

        raise HTTPException(
            status_code=500,
            detail=(
                f"PDF extraction failed: "
                f"{type(error).__name__}: {error}"
            ),
        )

    finally:

        await file.close()


# ---------------------------------------------------------
# ENDPOINT 3: CHUNKING + EMBEDDING + VECTOR STORAGE
# ---------------------------------------------------------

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

        # The indexed document may have changed.
        # Old cached answers must not be reused.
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

        raise HTTPException(
            status_code=500,
            detail=(
                f"Vectorization failed: "
                f"{type(error).__name__}: {error}"
            ),
        )


# ---------------------------------------------------------
# ENDPOINT 4: SEMANTIC SEARCH + OLLAMA + CACHE
# ---------------------------------------------------------

# ---------------------------------------------------------
# ENDPOINT 4: SEMANTIC SEARCH + OLLAMA + CACHE
# ---------------------------------------------------------

@app.post("/ask")
async def ask_question(request: AskRequest):

    total_start = perf_counter()

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    timings = {}

    try:

        # STEP 1: CACHE LOOKUP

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

            print("\n[ASK] CACHE HIT")
            print("[ASK] Returning saved answer.")
            print(
                f"[ASK] Cache lookup: "
                f"{timings['cache_lookup_ms']} ms"
            )

            timings["total_ms"] = round(
                (perf_counter() - total_start) * 1000,
                2,
            )

            print(
                f"[ASK] Total time: "
                f"{timings['total_ms']} ms"
            )

            return {
                **cached_response,
                "cache_hit": True,
                "timings": timings,
            }

        print("\n[ASK] CACHE MISS")
        print("[ASK] No saved answer. Starting retrieval.")

        # STEP 2: SEMANTIC REDIS RETRIEVAL

        stage_start = perf_counter()

        retrieved_chunks = await run_in_threadpool(
            semantic_search,
            question,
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

        # STEP 3: OLLAMA GENERATION

        stage_start = perf_counter()

        print("[ASK] Starting Ollama generation...")

        answer = await run_in_threadpool(
            generate_answer,
            question,
            retrieved_chunks,
        )

        timings["ollama_generation_ms"] = round(
            (perf_counter() - stage_start) * 1000,
            2,
        )

        print(
            f"[ASK] Ollama generation completed: "
            f"{timings['ollama_generation_ms']} ms"
        )

        # STEP 4: BUILD SOURCES

        sources = []

        for chunk in retrieved_chunks:

            sources.append({
                "document": chunk.get("source_file"),
                "physical_page_number": chunk.get(
                    "physical_page_number"
                ),
                "chunk_index": chunk.get("chunk_index"),
                "distance": chunk.get("distance"),
            })

        # STEP 5: BUILD RESPONSE

        response_data = {
            "question": question,
            "answer": answer,
            "retrieved_chunks_count": len(retrieved_chunks),
            "sources": sources,
            "cache_hit": False,
        }

        # STEP 6: SAVE ANSWER IN CACHE

        if retrieved_chunks:

            stage_start = perf_counter()

            await run_in_threadpool(
                save_cached_response,
                question,
                response_data,
                request.top_k,
            )

            timings["cache_save_ms"] = round(
                (perf_counter() - stage_start) * 1000,
                2,
            )

            print("[ASK] Answer saved in SQLite cache.")

        # STEP 7: TOTAL TIME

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
