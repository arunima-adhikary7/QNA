
import axios from "axios";

// =====================================================
// API CONFIGURATION
// =====================================================

const api = axios.create({
  baseURL:
    import.meta.env.VITE_API_BASE_URL ||
    "http://127.0.0.1:8000",
  timeout: 120000,
});

// =====================================================
// TYPES
// =====================================================

export type ApiResponse = Record<string, unknown>;

// Three supported answer modes
export type AnswerMode =
  | "llm"
  | "rule_based"
  | "tfidf";

export type AskResponse = {
  question: string;
  answer: string;
  answer_mode?: AnswerMode;
  engine?: string;
  retrieved_chunks_count?: number;
  sources?: Array<Record<string, unknown>>;
  retrieved_chunks?: Array<Record<string, unknown>>;
  confidence?: number;
  cache_hit?: boolean;
  conversation_id?: string | null;
  timings?: Record<string, number>;
};

export type ChatMessage = {
  id?: string;
  role: "user" | "assistant";
  content: string;
  created_at?: string;
  answer_mode?: AnswerMode | null;
  engine?: string | null;
};

export type Conversation = {
  id: string;
  conversation_id: string;
  title: string;
  messages: ChatMessage[];
  created_at?: string;
  updated_at?: string;
  document_id?: string | null;
};

// =====================================================
// ANSWER MODE VALIDATION
// =====================================================

function normalizeAnswerMode(
  value: unknown
): AnswerMode | null {
  if (
    value === "llm" ||
    value === "rule_based" ||
    value === "tfidf"
  ) {
    return value;
  }

  return null;
}

// =====================================================
// DEFAULT ENGINE LABELS
// =====================================================

function getDefaultEngine(
  mode: AnswerMode | null
): string | null {
  switch (mode) {
    case "llm":
      return "Ollama";

    case "rule_based":
      return "Rule-Based QA";

    case "tfidf":
      return "TF-IDF + Cosine Similarity";

    default:
      return null;
  }
}

// =====================================================
// NORMALIZE CONVERSATION RESPONSE
// =====================================================

function unwrapConversation(
  data: unknown
): Conversation {
  const root = (data ?? {}) as Record<string, unknown>;

  const raw = (root.conversation ?? root) as Record<
    string,
    unknown
  >;

  const id = String(
    raw.conversation_id ?? raw.id ?? ""
  );

  const rawMessages = Array.isArray(raw.messages)
    ? raw.messages
    : [];

  const messages: ChatMessage[] =
    rawMessages.reduce<ChatMessage[]>(
      (result, item) => {
        if (!item || typeof item !== "object") {
          return result;
        }

        const message = item as Record<string, unknown>;

        const role =
          message.role === "user" ||
          message.role === "assistant"
            ? message.role
            : null;

        const content =
          typeof message.content === "string"
            ? message.content
            : typeof message.message === "string"
              ? message.message
              : "";

        if (!role || !content.trim()) {
          return result;
        }

        const answerMode =
          normalizeAnswerMode(message.answer_mode);

        const engine =
          typeof message.engine === "string"
            ? message.engine
            : getDefaultEngine(answerMode);

        result.push({
          id:
            typeof message.id === "string"
              ? message.id
              : undefined,

          role,
          content,

          created_at:
            typeof message.created_at === "string"
              ? message.created_at
              : undefined,

          answer_mode: answerMode,
          engine,
        });

        return result;
      },
      []
    );

  return {
    id,
    conversation_id: id,

    title: String(raw.title ?? "New chat"),

    messages,

    created_at:
      typeof raw.created_at === "string"
        ? raw.created_at
        : undefined,

    updated_at:
      typeof raw.updated_at === "string"
        ? raw.updated_at
        : undefined,

    document_id:
      typeof raw.document_id === "string"
        ? raw.document_id
        : null,
  };
}

// =====================================================
// PDF EXTRACTION
// =====================================================

export async function extractFull(
  file: File
): Promise<ApiResponse> {
  const formData = new FormData();

  formData.append("file", file);

  const response = await api.post(
    "/extract/full",
    formData
  );

  return response.data;
}

export async function extractPages(
  file: File,
  pages: string
): Promise<ApiResponse> {
  const formData = new FormData();

  formData.append("file", file);
  formData.append("pages", pages);

  const response = await api.post(
    "/extract/page-wise",
    formData
  );

  return response.data;
}

// =====================================================
// VECTORIZATION
// =====================================================

export async function vectorize(): Promise<ApiResponse> {
  const response = await api.post("/vectorize");

  return response.data;
}

// =====================================================
// ASK QUESTION
// =====================================================

export async function askQuestion(
  question: string,
  conversationId: string,
  answerMode: AnswerMode = "llm"
): Promise<AskResponse> {
  const cleanedQuestion = question.trim();

  if (!cleanedQuestion) {
    throw new Error("Please enter a question.");
  }

  if (!conversationId) {
    throw new Error(
      "Please create or select a conversation first."
    );
  }

  if (!normalizeAnswerMode(answerMode)) {
    throw new Error("Invalid answer mode selected.");
  }

  const payload = {
    question: cleanedQuestion,
    top_k: 5,
    conversation_id: conversationId,
    answer_mode: answerMode,
  };

  console.log("ASK REQUEST:", payload);

  const response = await api.post<AskResponse>(
    "/ask",
    payload
  );

  console.log("ASK API RESPONSE:", response.data);

  if (
    typeof response.data.answer !== "string" ||
    !response.data.answer.trim()
  ) {
    throw new Error(
      "The server returned an empty answer."
    );
  }

  // Check whether backend returned the requested mode.
  if (response.data.answer_mode !== answerMode) {
    console.warn("Answer mode mismatch:", {
      requested: answerMode,
      received: response.data.answer_mode,
    });
  }

  // Fill engine label if backend did not return one.
  if (!response.data.engine) {
    response.data.engine =
      getDefaultEngine(answerMode) ?? undefined;
  }

  return response.data;
}

// =====================================================
// GET ALL CONVERSATIONS
// =====================================================

export async function getConversations(): Promise<
  Conversation[]
> {
  const response = await api.get("/conversations");

  const data = response.data as
    | Record<string, unknown>
    | unknown[];

  const rows = Array.isArray(data)
    ? data
    : Array.isArray(data.conversations)
      ? data.conversations
      : [];

  return rows
    .map((item) => unwrapConversation(item))
    .filter((item) => item.id);
}

// =====================================================
// CREATE NEW CONVERSATION
// =====================================================

export async function createConversation(
  title = "New chat"
): Promise<Conversation> {
  const response = await api.post(
    "/conversations",
    { title }
  );

  const conversation = unwrapConversation(
    response.data
  );

  if (!conversation.id) {
    console.error(
      "Invalid conversation creation response:",
      response.data
    );

    throw new Error(
      "The server did not return a conversation ID."
    );
  }

  return conversation;
}

// =====================================================
// GET SINGLE CONVERSATION
// =====================================================

export async function getConversation(
  conversationId: string
): Promise<Conversation> {
  if (!conversationId) {
    throw new Error("Conversation ID is missing.");
  }

  const response = await api.get(
    `/conversations/${encodeURIComponent(
      conversationId
    )}`
  );

  const conversation = unwrapConversation(
    response.data
  );

  if (!conversation.id) {
    throw new Error(
      "Invalid conversation response from server."
    );
  }

  return conversation;
}

// =====================================================
// DELETE CONVERSATION
// =====================================================

export async function deleteConversation(
  conversationId: string
): Promise<void> {
  await api.delete(
    `/conversations/${encodeURIComponent(
      conversationId
    )}`
  );
}

// =====================================================
// EXPORT API INSTANCE
// =====================================================

export default api;
