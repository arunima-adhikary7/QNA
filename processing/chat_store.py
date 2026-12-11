
import json
import uuid

from datetime import datetime, timezone

from processing.vector_store import get_redis_client


# =========================================================
# CONFIGURATION
# =========================================================

CHAT_KEY_PREFIX = "documind:chat:"
MAX_CONVERSATIONS = 7

VALID_ANSWER_MODES = (
    "llm",
    "rule_based",
    "tfidf",
)


# =========================================================
# HELPERS
# =========================================================

def get_timestamp():
    return datetime.now(timezone.utc).isoformat()


def get_chat_key(conversation_id):
    return f"{CHAT_KEY_PREFIX}{conversation_id}"


def decode_redis_value(value):
    if value is None:
        return None

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    return json.loads(value)


def prepare_conversation_response(conversation):
    """
    Preserve compatibility with existing conversations.

    Old messages without answer_mode remain readable.
    New assistant messages include answer_mode and engine.
    """

    if conversation is None:
        return None

    result = dict(conversation)

    conversation_id = (
        result.get("conversation_id")
        or result.get("id")
    )

    result["id"] = conversation_id
    result["conversation_id"] = conversation_id

    result.setdefault("title", "New Chat")
    result.setdefault("messages", [])

    normalized_messages = []

    for message in result["messages"]:
        if not isinstance(message, dict):
            continue

        normalized_message = dict(message)

        normalized_message.setdefault("answer_mode", None)
        normalized_message.setdefault("engine", None)

        normalized_messages.append(normalized_message)

    result["messages"] = normalized_messages

    return result


def save_conversation(conversation):
    redis_client = get_redis_client()

    conversation_id = (
        conversation.get("conversation_id")
        or conversation.get("id")
    )

    if not conversation_id:
        raise ValueError("Conversation ID is missing.")

    conversation["id"] = conversation_id
    conversation["conversation_id"] = conversation_id

    redis_client.set(
        get_chat_key(conversation_id),
        json.dumps(
            conversation,
            ensure_ascii=False,
        ),
    )


def get_all_conversations():
    redis_client = get_redis_client()

    conversations = []

    for key in redis_client.scan_iter(
        match=f"{CHAT_KEY_PREFIX}*"
    ):
        raw_data = redis_client.get(key)

        conversation = decode_redis_value(raw_data)

        if conversation is not None:
            conversations.append(
                prepare_conversation_response(conversation)
            )

    return conversations


# =========================================================
# LIST CONVERSATIONS
# =========================================================

def list_conversations():
    conversations = get_all_conversations()

    conversations.sort(
        key=lambda item: item.get("updated_at") or "",
        reverse=True,
    )

    result = []

    for conversation in conversations:
        result.append({
            "id": conversation["id"],
            "conversation_id": conversation["conversation_id"],
            "title": conversation.get("title", "New Chat"),
            "created_at": conversation.get("created_at"),
            "updated_at": conversation.get("updated_at"),
            "message_count": len(
                conversation.get("messages", [])
            ),
        })

    return result


# =========================================================
# CREATE CONVERSATION
# =========================================================

def create_conversation(title=None):
    existing_conversations = get_all_conversations()

    if len(existing_conversations) >= MAX_CONVERSATIONS:
        oldest_conversation = min(
            existing_conversations,
            key=lambda item: item.get("created_at") or "",
        )

        delete_conversation(
            oldest_conversation["conversation_id"]
        )

    now = get_timestamp()
    conversation_id = str(uuid.uuid4())

    conversation = {
        "id": conversation_id,
        "conversation_id": conversation_id,
        "title": title or "New Chat",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }

    save_conversation(conversation)

    return prepare_conversation_response(conversation)


# =========================================================
# GET ONE CONVERSATION
# =========================================================

def get_conversation(conversation_id):
    redis_client = get_redis_client()

    raw_data = redis_client.get(
        get_chat_key(conversation_id)
    )

    conversation = decode_redis_value(raw_data)

    if conversation is None:
        return None

    return prepare_conversation_response(conversation)


# =========================================================
# DELETE CONVERSATION
# =========================================================

def delete_conversation(conversation_id):
    redis_client = get_redis_client()

    deleted_count = redis_client.delete(
        get_chat_key(conversation_id)
    )

    return deleted_count > 0


# =========================================================
# APPEND MESSAGE
# =========================================================

def append_message(
    conversation_id,
    role,
    content,
    answer_mode=None,
    engine=None,
):
    """
    Save a conversation message.

    Supported assistant answer modes:
        llm
        rule_based
        tfidf

    Existing calls with three arguments continue working.
    """

    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role.")

    if role == "assistant":
        if answer_mode not in VALID_ANSWER_MODES:
            raise ValueError(
                f"Invalid answer mode: {answer_mode}. "
                f"Supported modes: {', '.join(VALID_ANSWER_MODES)}"
            )

    else:
        answer_mode = None
        engine = None

    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise ValueError("Conversation not found.")

    message = {
        "id": str(uuid.uuid4()),
        "role": role,
        "content": str(content),
        "created_at": get_timestamp(),
        "answer_mode": answer_mode,
        "engine": engine,
    }

    conversation.setdefault("messages", []).append(message)

    # Generate title from the first user message.
    if (
        role == "user"
        and conversation.get("title") == "New Chat"
    ):
        title = str(content).strip()

        if title:
            conversation["title"] = (
                title[:60] + ("..." if len(title) > 60 else "")
            )

    conversation["updated_at"] = get_timestamp()

    save_conversation(conversation)

    return message
