import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertCircle,
  Bot,
  CheckCircle2,
  Database,
  FileText,
  Loader2,
  Menu,
  MessageSquare,
  Plus,
  Search,
  Send,
  Sparkles,
  Trash2,
  Upload,
  User,
  X,
} from "lucide-react";

import {
  askQuestion,
  createConversation,
  deleteConversation,
  extractFull,
  getConversation,
  getConversations,
  vectorize,
  type ChatMessage,
  type Conversation,
} from "./services/api";

export default function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [vectorized, setVectorized] = useState(false);
  const [processing, setProcessing] = useState("");
  const [error, setError] = useState("");

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");

  const [chatLoading, setChatLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [search, setSearch] = useState("");
  const [deletingId, setDeletingId] = useState("");

  const activeChat = conversations.find((c) => c.id === activeId);

  const filteredChats = conversations.filter((chat) =>
    (chat.title || "New chat").toLowerCase().includes(search.toLowerCase())
  );

  const getError = (err: unknown) => {
    if (
      typeof err === "object" &&
      err !== null &&
      "response" in err &&
      typeof err.response === "object" &&
      err.response !== null &&
      "data" in err.response
    ) {
      return JSON.stringify(err.response.data);
    }

    return err instanceof Error ? err.message : "Something went wrong.";
  };

  // Load saved conversations when the application starts.
  useEffect(() => {
    let mounted = true;

    async function loadChats() {
      try {
        setHistoryLoading(true);

        const chats = await getConversations();

        if (!mounted) return;

        setConversations(chats.slice(0, 7));

        if (chats.length > 0) {
          const firstChat = chats[0];

          setActiveId(firstChat.id);

          const detail = await getConversation(firstChat.id);

          if (!mounted) return;

          setMessages(detail.messages || []);
        } else {
          const newChat = await createConversation();

          if (!mounted) return;

          setConversations([newChat]);
          setActiveId(newChat.id);
          setMessages([]);
        }
      } catch (err) {
        if (mounted) setError(getError(err));
      } finally {
        if (mounted) setHistoryLoading(false);
      }
    }

    loadChats();

    return () => {
      mounted = false;
    };
  }, []);

  // Automatically scroll to the latest message.
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, chatLoading]);

  // Select a PDF.
  const handleFileChange = (selected?: File) => {
    if (!selected) return;

    if (
      selected.type !== "application/pdf" &&
      !selected.name.toLowerCase().endsWith(".pdf")
    ) {
      setError("Please select a PDF file.");
      return;
    }

    setFile(selected);
    setVectorized(false);
    setError("");
  };

  // Extract PDF.
  const handleExtract = async () => {
    if (!file) {
      setError("Please select a PDF first.");
      return;
    }

    try {
      setProcessing("extract");
      setError("");

      await extractFull(file);

      setProcessing("");
    } catch (err) {
      setError(getError(err));
      setProcessing("");
    }
  };

  // Vectorize PDF.
  const handleVectorize = async () => {
    try {
      setProcessing("vectorize");
      setError("");

      await vectorize();

      setVectorized(true);
      setProcessing("");
    } catch (err) {
      setError(getError(err));
      setProcessing("");
    }
  };

  // Create a new conversation.
  const handleNewChat = async () => {
    if (chatLoading) return;

    try {
      setError("");

      const newChat = await createConversation();

      const updatedChats = await getConversations();

      setConversations(updatedChats.slice(0, 7));
      setActiveId(newChat.id);
      setMessages([]);
      setQuestion("");
      setSidebarOpen(false);
    } catch (err) {
      setError(getError(err));
    }
  };

  // Switch between saved conversations.
  const handleSelectChat = async (id: string) => {
    try {
      setError("");
      setActiveId(id);
      setSidebarOpen(false);

      const chat = await getConversation(id);

      setMessages(chat.messages || []);

      setConversations((previous) =>
        previous.map((item) =>
          item.id === id ? { ...item, ...chat } : item
        )
      );
    } catch (err) {
      setError(getError(err));
    }
  };

  // Delete an individual conversation.
  const handleDeleteChat = async (
    event: React.MouseEvent,
    id: string
  ) => {
    event.stopPropagation();

    if (deletingId) return;

    const confirmed = window.confirm(
      "Are you sure you want to delete this conversation?"
    );

    if (!confirmed) return;

    try {
      setDeletingId(id);

      await deleteConversation(id);

      const remaining = conversations.filter((chat) => chat.id !== id);

      setConversations(remaining);

      if (activeId === id) {
        if (remaining.length > 0) {
          await handleSelectChat(remaining[0].id);
        } else {
          const newChat = await createConversation();

          setConversations([newChat]);
          setActiveId(newChat.id);
          setMessages([]);
        }
      }
    } catch (err) {
      setError(getError(err));
    } finally {
      setDeletingId("");
    }
  };

const handleAsk = async (event?: React.FormEvent) => {
  event?.preventDefault();

  const currentQuestion = question.trim();

  if (!currentQuestion || !activeId || chatLoading) {
    return;
  }

  const userMessage: ChatMessage = {
    role: "user",
    content: currentQuestion,
    created_at: new Date().toISOString(),
  };

  setMessages((previous) => [...previous, userMessage]);
  setQuestion("");
  setChatLoading(true);
  setError("");

  try {
    // If a PDF is vectorized, use RAG.
    // Otherwise, use normal Ollama chat.
    const useRag = vectorized;

    const response = await askQuestion(
      currentQuestion,
      activeId,
      useRag
    );

    const answer =
      response.answer ??
      response.response ??
      response.message ??
      "No answer was returned.";

    const assistantMessage: ChatMessage = {
      role: "assistant",
      content:
        typeof answer === "string"
          ? answer
          : JSON.stringify(answer, null, 2),
      created_at: new Date().toISOString(),
    };

    setMessages((previous) => [
      ...previous,
      assistantMessage,
    ]);

    const title =
      activeChat?.title === "New chat" || !activeChat?.title
        ? currentQuestion.slice(0, 45)
        : activeChat.title;

    setConversations((previous) =>
      previous.map((chat) =>
        chat.id === activeId
          ? {
              ...chat,
              title,
              updated_at: new Date().toISOString(),
            }
          : chat
      )
    );

    try {
      const updated = await getConversation(activeId);

      setConversations((previous) =>
        previous.map((chat) =>
          chat.id === activeId
            ? { ...chat, ...updated }
            : chat
        )
      );
    } catch {
      // Keep the answer displayed.
    }
  } catch (err) {
    setError(getError(err));
  } finally {
    setChatLoading(false);
  }
};


  return (
    <div className="flex h-screen overflow-hidden bg-[#f7f9f8] text-slate-800">

      {/* Mobile sidebar overlay */}
      {sidebarOpen && (
        <div
          onClick={() => setSidebarOpen(false)}
          className="fixed inset-0 z-30 bg-black/30 lg:hidden"
        />
      )}

      {/* SIDEBAR */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[285px] flex-col border-r border-slate-200 bg-white transition-transform lg:static lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Logo */}
        <div className="flex h-[75px] items-center gap-3 border-b px-5">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-600 text-white">
            <FileText size={22} />
          </div>

          <div>
            <h1 className="text-lg font-bold text-slate-900">
              DocuMind
            </h1>
            <p className="text-[11px] text-slate-400">
              Your PDF knowledge space
            </p>
          </div>

          <button
            onClick={() => setSidebarOpen(false)}
            className="ml-auto lg:hidden"
          >
            <X size={19} />
          </button>
        </div>

        {/* New chat */}
        <div className="p-4">
          <button
            onClick={handleNewChat}
            disabled={chatLoading || historyLoading}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-3 text-sm font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
          >
            <Plus size={18} />
            New Chat
          </button>

          <div className="mt-5 flex items-center justify-between">
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Recent conversations
            </p>

            <span className="rounded-full bg-emerald-50 px-2 py-1 text-xs font-semibold text-emerald-700">
              {conversations.length}/7
            </span>
          </div>

          {/* Search chats */}
          <div className="relative mt-3">
            <Search
              size={15}
              className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400"
            />

            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search conversations"
              className="w-full rounded-lg border bg-slate-50 py-2 pl-9 pr-3 text-xs outline-none focus:border-emerald-400"
            />
          </div>
        </div>

        {/* Conversation list */}
        <div className="flex-1 space-y-1 overflow-y-auto px-3 pb-4">
          {historyLoading ? (
            <div className="flex justify-center py-8 text-xs text-slate-400">
              <Loader2 className="mr-2 animate-spin" size={15} />
              Loading chats...
            </div>
          ) : filteredChats.length === 0 ? (
            <p className="py-8 text-center text-xs text-slate-400">
              No conversations found.
            </p>
          ) : (
            filteredChats.map((chat) => (
              <div
                key={chat.id}
                onClick={() => handleSelectChat(chat.id)}
                className={`group flex cursor-pointer items-center gap-2 rounded-xl px-3 py-3 ${
                  activeId === chat.id
                    ? "bg-emerald-50 text-emerald-800"
                    : "text-slate-600 hover:bg-slate-50"
                }`}
              >
                <MessageSquare
                  size={16}
                  className="shrink-0 text-emerald-600"
                />

                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs font-semibold">
                    {chat.title || "New chat"}
                  </p>

                  <p className="mt-1 text-[10px] text-slate-400">
                    {chat.messages?.length || 0} messages
                  </p>
                </div>

                <button
                  onClick={(event) =>
                    handleDeleteChat(event, chat.id)
                  }
                  disabled={deletingId === chat.id}
                  className="rounded-md p-1.5 text-slate-300 opacity-0 hover:bg-red-50 hover:text-red-600 group-hover:opacity-100"
                  title="Delete chat"
                >
                  {deletingId === chat.id ? (
                    <Loader2 size={14} className="animate-spin" />
                  ) : (
                    <Trash2 size={14} />
                  )}
                </button>
              </div>
            ))
          )}
        </div>

        {/* Sidebar footer */}
        <div className="border-t p-4">
          <div className="flex items-center gap-3 rounded-xl bg-slate-50 p-3">
            <Sparkles className="text-emerald-600" size={20} />

            <div>
              <p className="text-xs font-semibold">
                Private workspace
              </p>
              <p className="text-[10px] text-slate-400">
                Conversation history
              </p>
            </div>

            <CheckCircle2
              size={17}
              className="ml-auto text-emerald-500"
            />
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="flex min-w-0 flex-1 flex-col">

        {/* Header */}
        <header className="flex h-[75px] shrink-0 items-center gap-3 border-b bg-white px-5 sm:px-7">
          <button
            onClick={() => setSidebarOpen(true)}
            className="text-slate-500 lg:hidden"
          >
            <Menu size={21} />
          </button>

          <div className="min-w-0">
            <h2 className="truncate text-sm font-bold text-slate-900">
              {activeChat?.title || "New conversation"}
            </h2>

            <p className="text-[11px] text-slate-400">
              Chat with your documents
            </p>
          </div>

          <div className="ml-auto flex items-center gap-2 rounded-full bg-emerald-50 px-3 py-2 text-[11px] text-emerald-700">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            API Connected
          </div>
        </header>

        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-6xl space-y-5 p-4 sm:p-7">

            {/* PDF UPLOAD AND VECTORIZE */}
            <section className="grid gap-4 md:grid-cols-2">

              {/* PDF Upload */}
              <div className="rounded-2xl border bg-white p-5 shadow-sm">
                <div className="mb-4 flex items-center gap-3">
                  <div className="rounded-xl bg-emerald-50 p-3 text-emerald-700">
                    <Upload size={20} />
                  </div>

                  <div>
                    <h3 className="text-sm font-bold">
                      Upload Document
                    </h3>
                    <p className="text-[11px] text-slate-400">
                      Select your PDF file
                    </p>
                  </div>
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,application/pdf"
                  className="hidden"
                  onChange={(e) =>
                    handleFileChange(e.target.files?.[0])
                  }
                />

                {!file ? (
                  <button
                    onClick={() => fileInputRef.current?.click()}
                    className="flex min-h-[110px] w-full flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 bg-slate-50 hover:border-emerald-400"
                  >
                    <FileText
                      size={25}
                      className="mb-2 text-emerald-600"
                    />

                    <span className="text-xs font-semibold">
                      Choose PDF file
                    </span>

                    <span className="mt-1 text-[10px] text-slate-400">
                      Only PDF documents
                    </span>
                  </button>
                ) : (
                  <div className="flex items-center gap-3 rounded-xl border border-emerald-100 bg-emerald-50 p-3">
                    <FileText
                      size={22}
                      className="text-emerald-600"
                    />

                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-semibold">
                        {file.name}
                      </p>
                      <p className="text-[10px] text-slate-500">
                        {(file.size / 1024 / 1024).toFixed(2)} MB
                      </p>
                    </div>

                    <button
                      onClick={() => {
                        setFile(null);
                        setVectorized(false);
                      }}
                    >
                      <X size={17} />
                    </button>
                  </div>
                )}

                {file && (
                  <button
                    onClick={handleExtract}
                    disabled={!!processing}
                    className="mt-3 flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 px-4 py-3 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
                  >
                    {processing === "extract" ? (
                      <Loader2 size={15} className="animate-spin" />
                    ) : (
                      <FileText size={15} />
                    )}

                    Extract PDF Content
                  </button>
                )}
              </div>

              {/* Vectorization */}
              <div className="rounded-2xl border bg-white p-5 shadow-sm">
                <div className="mb-4 flex items-center gap-3">
                  <div className="rounded-xl bg-violet-50 p-3 text-violet-700">
                    <Database size={20} />
                  </div>

                  <div>
                    <h3 className="text-sm font-bold">
                      Vector Database
                    </h3>
                    <p className="text-[11px] text-slate-400">
                      Prepare document for semantic search
                    </p>
                  </div>
                </div>

                <div className="rounded-xl bg-violet-50 p-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <p className="text-xs font-semibold">
                        Create Embeddings
                      </p>
                      <p className="mt-1 text-[10px] text-slate-500">
                        all-MiniLM-L6-v2
                      </p>
                    </div>

                    <span
                      className={`rounded-full px-3 py-1 text-[10px] font-semibold ${
                        vectorized
                          ? "bg-emerald-100 text-emerald-700"
                          : "bg-white text-slate-500"
                      }`}
                    >
                      {vectorized ? "Ready" : "Not Ready"}
                    </span>
                  </div>

                  <button
                    onClick={handleVectorize}
                    disabled={!file || !!processing || vectorized}
                    className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-violet-600 px-4 py-3 text-xs font-semibold text-white hover:bg-violet-700 disabled:opacity-40"
                  >
                    {processing === "vectorize" ? (
                      <Loader2 size={15} className="animate-spin" />
                    ) : (
                      <Database size={15} />
                    )}

                    {vectorized
                      ? "Vectorization Completed"
                      : "Start Vectorization"}
                  </button>
                </div>
              </div>
            </section>

            {/* CHAT SECTION */}
            <section className="flex min-h-[480px] flex-col overflow-hidden rounded-2xl border bg-white shadow-sm">

              {/* Chat header */}
              <div className="flex items-center gap-3 border-b px-5 py-4">
                <div className="rounded-xl bg-emerald-50 p-2.5 text-emerald-700">
                  <MessageSquare size={20} />
                </div>

                <div>
                  <h3 className="text-sm font-bold">
                    Chat with your PDF
                  </h3>

                  <p className="text-[11px] text-slate-400">
                    {messages.length} messages
                  </p>
                </div>

                <button
                  onClick={handleNewChat}
                  disabled={chatLoading}
                  className="ml-auto flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-semibold hover:bg-emerald-50 disabled:opacity-50"
                >
                  <Plus size={15} />
                  New Chat
                </button>
              </div>

              {/* Messages */}
              <div className="flex-1 space-y-5 bg-[#fbfcfb] p-4 sm:p-6">

                {messages.length === 0 && !chatLoading && (
                  <div className="flex min-h-[280px] flex-col items-center justify-center text-center">
                    <div className="mb-4 rounded-2xl bg-emerald-50 p-4 text-emerald-600">
                      <Sparkles size={28} />
                    </div>

                    <h3 className="text-sm font-bold">
                      Where should we start?
                    </h3>

                    <p className="mt-2 max-w-sm text-xs leading-6 text-slate-400">
                      Upload your PDF, extract its content, and
                      vectorize it. Then ask questions about your
                      document.
                    </p>

                    <div className="mt-5 flex flex-wrap justify-center gap-2">
                      {[
                        "Summarize this document",
                        "Explain the key points",
                        "Find important tables",
                      ].map((prompt) => (
                        <button
                          key={prompt}
                          onClick={() => setQuestion(prompt)}
                          className="rounded-full border bg-white px-3 py-2 text-[10px] text-slate-500 hover:border-emerald-400 hover:text-emerald-700"
                        >
                          {prompt}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {messages.map((message, index) => (
                  <div
                    key={message.id || index}
                    className={`flex items-start gap-3 ${
                      message.role === "user"
                        ? "flex-row-reverse"
                        : ""
                    }`}
                  >
                    <div
                      className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full ${
                        message.role === "user"
                          ? "bg-slate-200 text-slate-700"
                          : "bg-emerald-100 text-emerald-700"
                      }`}
                    >
                      {message.role === "user" ? (
                        <User size={16} />
                      ) : (
                        <Bot size={17} />
                      )}
                    </div>

                    <div
                      className={`max-w-[88%] rounded-2xl px-4 py-3 text-xs leading-7 ${
                        message.role === "user"
                          ? "whitespace-pre-wrap rounded-tr-md bg-emerald-600 text-white"
                          : "rounded-tl-md border bg-white text-slate-700 shadow-sm"
                      }`}
                    >
                      {message.role === "user" ? (
                        message.content
                      ) : (
                        <div className="prose prose-sm max-w-none prose-headings:text-slate-900 prose-p:leading-7 prose-li:leading-7">
                          <ReactMarkdown
                            remarkPlugins={[remarkGfm]}
                          >
                            {message.content}
                          </ReactMarkdown>
                        </div>
                      )}
                    </div>
                  </div>
                ))}

                {chatLoading && (
                  <div className="flex items-start gap-3">
                    <div className="flex h-9 w-9 items-center justify-center rounded-full bg-emerald-100 text-emerald-700">
                      <Bot size={17} />
                    </div>

                    <div className="flex items-center gap-2 rounded-xl border bg-white px-4 py-3 text-xs text-slate-500">
                      <Loader2
                        size={15}
                        className="animate-spin text-emerald-600"
                      />
                      Searching your document...
                    </div>
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>

              {/* Message input */}
              <form
                onSubmit={handleAsk}
                className="border-t bg-white p-4 sm:p-5"
              >
                {!vectorized && (
                  
<p className="mb-2 text-[10px] text-slate-500">
  {vectorized
    ? "PDF Chat mode: Answers are based on your uploaded document."
    : "General Chat mode: Ask any question without uploading a PDF."}
</p>

                )}

                <div className="flex items-end gap-2 rounded-xl border bg-slate-50 p-2 focus-within:border-emerald-400 focus-within:bg-white">
                  
<textarea
  value={question}
  onChange={(e) => setQuestion(e.target.value)}
  onKeyDown={(e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleAsk();
    }
  }}
  disabled={chatLoading}
  rows={1}
  placeholder={
    vectorized
      ? "Ask anything about your PDF..."
      : "Ask me anything..."
  }
  className="max-h-32 min-h-[40px] flex-1 resize-y bg-transparent px-2 py-2 text-xs outline-none"
/>


                  
<button
  type="submit"
  disabled={
    !question.trim() ||
    chatLoading ||
    !activeId
  }
  className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-emerald-600 text-white hover:bg-emerald-700 disabled:bg-slate-300"
>
  {chatLoading ? (
    <Loader2 size={17} className="animate-spin" />
  ) : (
    <Send size={17} />
  )}
</button>

                </div>

                <p className="mt-2 text-center text-[9px] text-slate-400">
                  Verify important information against your original PDF.
                </p>
              </form>
            </section>

            {/* ERROR MESSAGE */}
            {error && (
              <div className="flex items-start gap-3 rounded-xl border border-red-100 bg-red-50 p-3 text-xs text-red-700">
                <AlertCircle size={17} className="shrink-0" />

                <p className="flex-1 break-words">
                  {error}
                </p>

                <button onClick={() => setError("")}>
                  <X size={15} />
                </button>
              </div>
            )}

            <footer className="pb-4 text-center text-[10px] text-slate-400">
              DocuMind · PDF Extraction and Retrieval-Augmented Generation
            </footer>
          </div>
        </div>
      </main>
    </div>
  );
}