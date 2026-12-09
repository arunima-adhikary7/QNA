import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
  timeout: 120000,
});

export type ApiResponse = Record<string, unknown>;

export type ChatMessage = {
  id?: string;
  role: "user" | "assistant";
  content: string;
  created_at?: string;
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

function unwrapConversation(data: unknown): Conversation {
  const root = (data ?? {}) as Record<string, unknown>;
  const raw = (root.conversation ?? root) as Record<string, unknown>;
  const id = String(raw.conversation_id ?? raw.id ?? "");

  return {
    id,
    conversation_id: id,
    title: String(raw.title ?? "New chat"),
    messages: Array.isArray(raw.messages)
      ? (raw.messages as ChatMessage[])
      : [],
    created_at:
      typeof raw.created_at === "string" ? raw.created_at : undefined,
    updated_at:
      typeof raw.updated_at === "string" ? raw.updated_at : undefined,
    document_id:
      typeof raw.document_id === "string" ? raw.document_id : null,
  };
}

export async function extractFull(file: File): Promise<ApiResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post("/extract/full", formData);
  return response.data;
}

export async function extractPages(
  file: File,
  pages: string
): Promise<ApiResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("pages", pages);

  const response = await api.post("/extract/page-wise", formData);
  return response.data;
}

export async function vectorize(): Promise<ApiResponse> {
  const response = await api.post("/vectorize");
  return response.data;
}

export async function askQuestion(
  question: string,
  conversationId?: string,
  useRag: boolean = false
): Promise<ApiResponse> {
  const response = await api.post("/ask", {
    question,
    ...(conversationId
      ? { conversation_id: conversationId }
      : {}),
    use_rag: useRag,
  });

  return response.data;
}


export async function getConversations(): Promise<Conversation[]> {
  const response = await api.get("/conversations");
  const data = response.data as Record<string, unknown>;

  const rows = Array.isArray(data)
    ? data
    : Array.isArray(data.conversations)
      ? data.conversations
      : [];

  return rows
    .map((item) => unwrapConversation(item))
    .filter((item) => item.id);
}

export async function createConversation(
  title = "New chat"
): Promise<Conversation> {
  const response = await api.post("/conversations", { title });
  const conversation = unwrapConversation(response.data);

  if (!conversation.id) {
    throw new Error("The server did not return a conversation ID.");
  }

  return conversation;
}

export async function getConversation(
  conversationId: string
): Promise<Conversation> {
  const response = await api.get(
    `/conversations/${encodeURIComponent(conversationId)}`
  );

  const conversation = unwrapConversation(response.data);

  if (!conversation.id) {
    conversation.id = conversationId;
    conversation.conversation_id = conversationId;
  }

  return conversation;
}

export async function deleteConversation(
  conversationId: string
): Promise<void> {
  await api.delete(
    `/conversations/${encodeURIComponent(conversationId)}`
  );
}