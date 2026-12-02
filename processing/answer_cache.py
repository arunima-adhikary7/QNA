
import sqlite3
import hashlib
import re
import json
import unicodedata

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

CACHE_DB = (
    Path(__file__).resolve().parent.parent
    / "parsed_output"
    / "answer_cache.db"
)

CACHE_DB.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------
# DATABASE CONNECTION
# ---------------------------------------------------------

@contextmanager
def get_connection():

    connection = sqlite3.connect(
        CACHE_DB,
        timeout=10,
    )

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ---------------------------------------------------------
# DATABASE INITIALIZATION
# ---------------------------------------------------------

def initialize_cache():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS answer_cache (
                cache_key TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                response TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


# ---------------------------------------------------------
# QUESTION NORMALIZATION
# ---------------------------------------------------------

def normalize_question(question):

    if not isinstance(question, str):
        raise ValueError("Question must be a string.")

    question = unicodedata.normalize(
        "NFKC",
        question,
    )

    question = question.casefold()

    question = re.sub(
        r"\s+",
        " ",
        question,
    )

    return question.strip()


# ---------------------------------------------------------
# GENERATE CACHE KEY
# ---------------------------------------------------------

def generate_cache_key(question, top_k=5):

    normalized_question = normalize_question(question)

    # Include retrieval settings in the cache key.
    cache_identifier = (
        f"{normalized_question}|top_k={top_k}"
    )

    return hashlib.sha256(
        cache_identifier.encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------
# GET CACHED RESPONSE
# ---------------------------------------------------------

def get_cached_response(question, top_k=5):

    cache_key = generate_cache_key(
        question,
        top_k,
    )

    with get_connection() as connection:

        result = connection.execute(
            """
            SELECT response
            FROM answer_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()

    if result is None:
        return None

    try:
        return json.loads(result[0])

    except (json.JSONDecodeError, TypeError):
        return None


# ---------------------------------------------------------
# SAVE RESPONSE TO CACHE
# ---------------------------------------------------------

def save_cached_response(
    question,
    response,
    top_k=5,
):

    cache_key = generate_cache_key(
        question,
        top_k,
    )

    serialized_response = json.dumps(
        response,
        ensure_ascii=False,
    )

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    with get_connection() as connection:

        connection.execute(
            """
            INSERT OR REPLACE INTO answer_cache
            (
                cache_key,
                question,
                response,
                created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                cache_key,
                question.strip(),
                serialized_response,
                created_at,
            ),
        )


# ---------------------------------------------------------
# CLEAR CACHE
# ---------------------------------------------------------

def clear_cache():

    with get_connection() as connection:

        connection.execute(
            "DELETE FROM answer_cache"
        )


# ---------------------------------------------------------
# CACHE STATISTICS
# ---------------------------------------------------------

def get_cache_stats():

    with get_connection() as connection:

        result = connection.execute(
            """
            SELECT COUNT(*)
            FROM answer_cache
            """
        ).fetchone()

    return {
        "total_cached_answers": result[0]
    }


# Initialize database when module is imported.
initialize_cache()
