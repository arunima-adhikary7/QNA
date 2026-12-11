
import { useEffect, useRef, useState } from "react";
import type {
  DragEvent,
  FormEvent,
  KeyboardEvent,
  MouseEvent,
} from "react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  AlertCircle,
  ArrowRight,
  ArrowUp,
  BookOpen,
  Bot,
  Brain,
  Check,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  Layers,
  Loader2,
  Menu,
  MessageSquare,
  Plus,
  Search,
  Sparkles,
  Trash2,
  UploadCloud,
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
  type AnswerMode,
  type ChatMessage,
  type Conversation,
} from "./services/api";

export default function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const initializationRef = useRef(false);
  const activeIdRef = useRef("");
  const interactionVersionRef = useRef(0);

  const [file, setFile] = useState<File | null>(null);
  const [extracted, setExtracted] = useState(false);
  const [vectorized, setVectorized] = useState(false);

  const [processing, setProcessing] = useState<
    "" | "extract" | "vectorize"
  >("");

  const [isDragging, setIsDragging] = useState(false);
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

  const [answerMode, setAnswerMode] = useState<AnswerMode>("llm");
  const [requestMode, setRequestMode] = useState<AnswerMode>("llm");

  // =====================================================
  // HELPERS
  // =====================================================

  const setCurrentChat = (id: string) => {
    activeIdRef.current = id;
    setActiveId(id);
  };

  const activeChat = conversations.find(
    (chat) => chat.id === activeId
  );

  const filteredChats = conversations.filter((chat) =>
    (chat.title || "New chat")
      .toLowerCase()
      .includes(search.toLowerCase())
  );

  const getError = (err: unknown): string => {
    if (typeof err === "object" && err !== null && "response" in err) {
      const response = (
        err as {
          response?: {
            data?: {
              detail?: unknown;
            };
          };
        }
      ).response;

      const detail = response?.data?.detail;

      if (typeof detail === "string") return detail;
      if (detail) return JSON.stringify(detail);
    }

    return err instanceof Error
      ? err.message
      : "Something went wrong.";
  };

  const getEngineLabel = (
    mode?: AnswerMode | null
  ): string => {
    switch (mode) {
      case "llm":
        return "Ollama";

      case "rule_based":
        return "Rule-Based QA";

      case "tfidf":
        return "TF-IDF + Cosine Similarity";

      default:
        return "Mode unavailable";
    }
  };

  const getEngineBadgeClass = (
    mode?: AnswerMode | null
  ): string => {
    if (mode === "llm") {
      return "border-[#d8c8b6] bg-[#fffdf9] text-[#9c4a27]";
    }

    if (mode === "rule_based") {
      return "border-[#b5cfb0] bg-[#e6f2e3] text-[#2f5e2a]";
    }

    if (mode === "tfidf") {
      return "border-[#c7c2e5] bg-[#eeecfa] text-[#51458a]";
    }

    return "border-[#d6c7b6] bg-[#f2e8dc] text-[#756254]";
  };

  const getModeDescription = (mode: AnswerMode): string => {
    switch (mode) {
      case "llm":
        return "Ollama generative synthesis over retrieved chunks";

      case "rule_based":
        return "Deterministic Python keyword & sentence extraction";

      case "tfidf":
        return "TF-IDF vectorization and cosine similarity over Redis chunks";
    }
  };

  const getLoadingMessage = (mode: AnswerMode): string => {
    switch (mode) {
      case "llm":
        return "Synthesizing grounded response...";

      case "rule_based":
        return "Extracting matching passages...";

      case "tfidf":
        return "Searching document with TF-IDF similarity...";
    }
  };

  // =====================================================
  // INITIAL CONVERSATION LOADING
  // =====================================================

  useEffect(() => {
    if (initializationRef.current) return;

    initializationRef.current = true;

    const loadChats = async () => {
      const startingVersion = interactionVersionRef.current;

      try {
        setHistoryLoading(true);
        setError("");

        const chats = await getConversations();
        const recentChats = chats.slice(0, 7);

        setConversations(recentChats);

        if (interactionVersionRef.current !== startingVersion) {
          return;
        }

        if (recentChats.length > 0) {
          const firstChat = recentChats[0];

          setCurrentChat(firstChat.id);

          try {
            const detail = await getConversation(firstChat.id);

            if (
              interactionVersionRef.current === startingVersion &&
              activeIdRef.current === firstChat.id
            ) {
              setMessages(detail.messages || []);

              setConversations((previous) =>
                previous.map((chat) =>
                  chat.id === firstChat.id
                    ? { ...chat, ...detail }
                    : chat
                )
              );
            }
          } catch (detailError) {
            console.error(
              "Could not load initial chat:",
              detailError
            );
          }
        } else {
          const newChat = await createConversation("New chat");

          if (interactionVersionRef.current === startingVersion) {
            setConversations([newChat]);
            setCurrentChat(newChat.id);
            setMessages([]);
          }
        }
      } catch (err) {
        setError(getError(err));
      } finally {
        setHistoryLoading(false);
      }
    };

    void loadChats();
  }, []);

  // =====================================================
  // AUTO SCROLL
  // =====================================================

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, chatLoading]);

  // =====================================================
  // AUTO RESIZE TEXTAREA
  // =====================================================

  useEffect(() => {
    const el = textareaRef.current;

    if (!el) return;

    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [question]);

  // =====================================================
  // PDF SELECTION
  // =====================================================

  const handleFileChange = (selected?: File) => {
    if (!selected) return;

    if (
      selected.type !== "application/pdf" &&
      !selected.name.toLowerCase().endsWith(".pdf")
    ) {
      setError("Please select a valid PDF document.");
      return;
    }

    setFile(selected);
    setExtracted(false);
    setVectorized(false);
    setError("");
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();

    setIsDragging(false);

    const droppedFile = e.dataTransfer.files?.[0];

    handleFileChange(droppedFile);
  };

  const handleClearFile = () => {
    setFile(null);
    setExtracted(false);
    setVectorized(false);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  // =====================================================
  // PDF EXTRACTION
  // =====================================================

  const handleExtract = async () => {
    if (!file) {
      setError("Please select a PDF first.");
      return;
    }

    try {
      setProcessing("extract");
      setError("");

      await extractFull(file);

      setExtracted(true);
      setVectorized(false);
    } catch (err) {
      setError(getError(err));
    } finally {
      setProcessing("");
    }
  };

  // =====================================================
  // VECTORIZATION
  // =====================================================

  const handleVectorize = async () => {
    if (!file) {
      setError("Please select a PDF first.");
      return;
    }

    try {
      setProcessing("vectorize");
      setError("");

      await vectorize();

      setVectorized(true);
    } catch (err) {
      setError(getError(err));
    } finally {
      setProcessing("");
    }
  };

  // =====================================================
  // CREATE NEW CHAT
  // =====================================================

  const handleNewChat = async () => {
    if (chatLoading) return;

    try {
      setError("");

      interactionVersionRef.current++;

      const newChat = await createConversation("New chat");

      setConversations((previous) =>
        [
          newChat,
          ...previous.filter((chat) => chat.id !== newChat.id),
        ].slice(0, 7)
      );

      setCurrentChat(newChat.id);
      setMessages([]);
      setQuestion("");
      setSidebarOpen(false);
    } catch (err) {
      setError(getError(err));
    }
  };

  // =====================================================
  // SELECT PREVIOUS CHAT
  // =====================================================

  const handleSelectChat = async (conversationId: string) => {
    if (!conversationId) return;

    interactionVersionRef.current++;

    const thisVersion = interactionVersionRef.current;

    setCurrentChat(conversationId);
    setMessages([]);
    setQuestion("");
    setError("");
    setSidebarOpen(false);
    setHistoryLoading(true);

    try {
      const conversation = await getConversation(conversationId);

      if (
        interactionVersionRef.current === thisVersion &&
        activeIdRef.current === conversationId
      ) {
        setMessages(
          Array.isArray(conversation.messages)
            ? conversation.messages
            : []
        );

        setConversations((previous) =>
          previous.map((chat) =>
            chat.id === conversationId
              ? { ...chat, ...conversation }
              : chat
          )
        );
      }
    } catch (err) {
      if (interactionVersionRef.current === thisVersion) {
        setError(getError(err));
      }
    } finally {
      if (interactionVersionRef.current === thisVersion) {
        setHistoryLoading(false);
      }
    }
  };

  // =====================================================
  // DELETE CHAT
  // =====================================================

  const handleDeleteChat = async (
    event: MouseEvent<HTMLButtonElement>,
    id: string
  ) => {
    event.stopPropagation();

    if (deletingId || chatLoading) return;

    if (!window.confirm("Delete this conversation permanently?")) {
      return;
    }

    try {
      setDeletingId(id);
      setError("");

      await deleteConversation(id);

      const remaining = conversations.filter(
        (chat) => chat.id !== id
      );

      setConversations(remaining);

      if (activeIdRef.current === id) {
        interactionVersionRef.current++;

        if (remaining.length > 0) {
          const nextChat = remaining[0];

          setCurrentChat(nextChat.id);
          setMessages([]);
          setHistoryLoading(true);

          try {
            const detail = await getConversation(nextChat.id);

            if (activeIdRef.current === nextChat.id) {
              setMessages(detail.messages || []);
            }
          } finally {
            setHistoryLoading(false);
          }
        } else {
          const newChat = await createConversation("New chat");

          setConversations([newChat]);
          setCurrentChat(newChat.id);
          setMessages([]);
        }
      }
    } catch (err) {
      setError(getError(err));
    } finally {
      setDeletingId("");
    }
  };

  // =====================================================
  // ASK QUESTION
  // =====================================================

  const handleAsk = async (
    event?: FormEvent<HTMLFormElement>
  ) => {
    event?.preventDefault();

    const currentQuestion = question.trim();

    if (!currentQuestion || chatLoading) return;

    const requestedMode = answerMode;

    try {
      setError("");

      let conversationId = activeIdRef.current;

      if (!conversationId) {
        const newChat = await createConversation("New chat");

        conversationId = newChat.id;

        setCurrentChat(conversationId);

        setConversations((previous) =>
          [newChat, ...previous].slice(0, 7)
        );
      }

      interactionVersionRef.current++;

      const requestVersion = interactionVersionRef.current;

      const userMessage: ChatMessage = {
        role: "user",
        content: currentQuestion,
        created_at: new Date().toISOString(),
      };

      setMessages((previous) => [
        ...previous,
        userMessage,
      ]);

      setQuestion("");
      setRequestMode(requestedMode);
      setChatLoading(true);

      const response = await askQuestion(
        currentQuestion,
        conversationId,
        requestedMode
      );

      const answer = response.answer;

      if (
        typeof answer !== "string" ||
        !answer.trim()
      ) {
        throw new Error(
          "The backend returned an empty answer."
        );
      }

      // Accept all three backend modes.
      const actualMode: AnswerMode =
        response.answer_mode === "llm" ||
        response.answer_mode === "rule_based" ||
        response.answer_mode === "tfidf"
          ? response.answer_mode
          : requestedMode;

      const assistantMessage: ChatMessage = {
        role: "assistant",
        content: answer,
        created_at: new Date().toISOString(),
        answer_mode: actualMode,
        engine:
          response.engine ?? getEngineLabel(actualMode),
      };

      if (
        activeIdRef.current === conversationId &&
        interactionVersionRef.current === requestVersion
      ) {
        setMessages((previous) => [
          ...previous,
          assistantMessage,
        ]);
      }

      const existingChat = conversations.find(
        (chat) => chat.id === conversationId
      );

      const title =
        !existingChat || existingChat.title === "New chat"
          ? currentQuestion.slice(0, 48)
          : existingChat.title;

      setConversations((previous) =>
        previous.map((chat) =>
          chat.id === conversationId
            ? {
                ...chat,
                title,
                updated_at: new Date().toISOString(),
              }
            : chat
        )
      );

      // Refresh persisted conversation history.
      void getConversation(conversationId)
        .then((updated) => {
          setConversations((previous) =>
            previous.map((chat) =>
              chat.id === conversationId
                ? { ...chat, ...updated }
                : chat
            )
          );

          if (
            activeIdRef.current === conversationId &&
            interactionVersionRef.current === requestVersion
          ) {
            setMessages((previous) => {
              const hasPersistedAnswer = updated.messages?.some(
                (message) =>
                  message.role === "assistant" &&
                  message.content === answer
              );

              if (hasPersistedAnswer) {
                return updated.messages;
              }

              return previous;
            });
          }
        })
        .catch((historyError) => {
          console.warn(
            "History refresh failed:",
            historyError
          );
        });
    } catch (err) {
      setError(getError(err));
    } finally {
      setChatLoading(false);
    }
  };

  // =====================================================
  // ENTER TO SEND
  // =====================================================

  const handleKeyDown = (
    e: KeyboardEvent<HTMLTextAreaElement>
  ) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleAsk();
    }
  };

  // =====================================================
  // UI
  // =====================================================

  return (
    <div className="flex h-screen overflow-hidden bg-[#ece3d6] text-[#1f1411] antialiased selection:bg-[#9c4a27]/20 selection:text-[#1f1411]">

      {/* MOBILE OVERLAY */}

      {sidebarOpen && (
        <div
          onClick={() => setSidebarOpen(false)}
          className="fixed inset-0 z-30 bg-[#140c0a]/60 backdrop-blur-xs lg:hidden"
        />
      )}

      {/* SIDEBAR */}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[290px] flex-col border-r border-[#33221d] bg-[#1e1310] text-[#f5ede4] shadow-2xl transition-transform duration-300 ease-out lg:static lg:translate-x-0 lg:shadow-none ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-[72px] items-center gap-3.5 border-b border-[#2f1f1a] px-6">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#c87d55] to-[#8f4726] text-white shadow-md shadow-black/30">
            <BookOpen size={19} strokeWidth={2.2} />
          </div>

          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-[17px] font-bold tracking-tight text-[#fffaf5]">
                DocuMind
              </h1>

              <span className="rounded-md border border-[#4a332b] bg-[#2c1d18] px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-[#e0a985]">
                Studio
              </span>
            </div>

            <p className="text-[11px] font-medium text-[#9e897b]">
              Semantic Research Workspace
            </p>
          </div>

          <button
            onClick={() => setSidebarOpen(false)}
            className="ml-auto rounded-lg p-1.5 text-[#a89385] transition hover:bg-[#2d1e19] hover:text-white lg:hidden"
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        {/* NEW CHAT AND SEARCH */}

        <div className="space-y-4 p-4">
          <button
            onClick={handleNewChat}
            disabled={chatLoading}
            className="group flex w-full items-center justify-center gap-2 rounded-xl bg-[#b85d34] px-4 py-2.5 text-xs font-semibold tracking-wide text-white shadow-md shadow-black/25 transition-all hover:bg-[#cc6b3f] active:scale-[0.99] disabled:opacity-50"
          >
            <Plus
              size={16}
              className="transition-transform duration-200 group-hover:rotate-90"
            />
            New Research Thread
          </button>

          <div className="relative">
            <Search
              size={14}
              className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-[#8c7769]"
            />

            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter threads..."
              className="w-full rounded-xl border border-[#36241e] bg-[#281a16] py-2 pl-9 pr-3 text-xs text-[#f5ede4] outline-none transition placeholder:text-[#7d685b] focus:border-[#b85d34] focus:bg-[#2e1e19] focus:ring-2 focus:ring-[#b85d34]/20"
            />
          </div>

          <div className="flex items-center justify-between px-1 pt-1">
            <span className="text-[10px] font-bold uppercase tracking-[0.09em] text-[#8c7769]">
              Recent Threads
            </span>

            <span className="rounded-md border border-[#36241e] bg-[#281a16] px-2 py-0.5 font-mono text-[10px] font-semibold text-[#d4a373]">
              {conversations.length} / 7
            </span>
          </div>
        </div>

        {/* CONVERSATION LIST */}

        <div className="flex-1 space-y-1 overflow-y-auto px-3 pb-4">
          {historyLoading && conversations.length === 0 ? (
            <div className="flex items-center justify-center py-10 text-xs text-[#8c7769]">
              <Loader2 className="mr-2 animate-spin" size={14} />
              Loading workspace...
            </div>
          ) : filteredChats.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[#36241e] px-4 py-8 text-center">
              <p className="text-xs font-medium text-[#a89385]">
                No matching threads
              </p>

              <p className="mt-1 text-[11px] text-[#7d685b]">
                Start a new thread above
              </p>
            </div>
          ) : (
            filteredChats.map((chat) => {
              const isActive = activeId === chat.id;

              return (
                <div
                  key={chat.id}
                  onClick={() => void handleSelectChat(chat.id)}
                  className={`group relative flex cursor-pointer items-center gap-3 rounded-xl px-3 py-2.5 transition-all ${
                    isActive
                      ? "bg-[#33221c] text-[#fffaf5] shadow-sm ring-1 ring-[#4d352c]"
                      : "text-[#b8a496] hover:bg-[#281a16] hover:text-[#f5ede4]"
                  }`}
                >
                  {isActive && (
                    <span className="absolute bottom-2.5 left-0 top-2.5 w-1 rounded-r-full bg-[#d4845a]" />
                  )}

                  <MessageSquare
                    size={15}
                    className={`shrink-0 ${
                      isActive
                        ? "text-[#e09a72]"
                        : "text-[#7d685b]"
                    }`}
                  />

                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-semibold leading-snug">
                      {chat.title || "New chat"}
                    </p>

                    <p className="mt-0.5 text-[10px] text-[#8c7769]">
                      {chat.messages?.length || 0}{" "}
                      {(chat.messages?.length || 0) === 1
                        ? "exchange"
                        : "exchanges"}
                    </p>
                  </div>

                  <button
                    onClick={(event) =>
                      void handleDeleteChat(event, chat.id)
                    }
                    disabled={
                      deletingId === chat.id || chatLoading
                    }
                    className="rounded-lg p-1.5 text-[#8c7769] opacity-0 transition hover:bg-red-950/80 hover:text-red-400 group-hover:opacity-100"
                    title="Delete thread"
                  >
                    {deletingId === chat.id ? (
                      <Loader2
                        size={13}
                        className="animate-spin"
                      />
                    ) : (
                      <Trash2 size={13} />
                    )}
                  </button>
                </div>
              );
            })
          )}
        </div>

        {/* SIDEBAR FOOTER */}

        <div className="border-t border-[#2f1f1a] p-4">
          <div className="flex items-center gap-3 rounded-xl border border-[#382620] bg-[#261814] p-3">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#382620] text-[#e09a72]">
              <Layers size={15} />
            </div>

            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-semibold text-[#f5ede4]">
                Local RAG Pipeline
              </p>

              <p className="truncate font-mono text-[10px] text-[#8c7769]">
                all-MiniLM-L6-v2
              </p>
            </div>

            <CheckCircle2
              size={15}
              className="shrink-0 text-[#6da365]"
            />
          </div>
        </div>
      </aside>

      {/* MAIN WORKSPACE */}

      <main className="flex min-w-0 flex-1 flex-col">

        {/* TOP HEADER */}

        <header className="sticky top-0 z-20 flex h-[72px] shrink-0 items-center justify-between gap-4 border-b border-[#d6c7b6] bg-[#f7f1e8]/95 px-5 backdrop-blur-md sm:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              className="rounded-xl border border-[#cfc0ae] bg-[#fffdf9] p-2 text-[#3e2723] shadow-2xs transition hover:bg-[#efe6da] lg:hidden"
              aria-label="Open menu"
            >
              <Menu size={18} />
            </button>

            <div className="min-w-0">
              <h2 className="truncate text-[15px] font-bold tracking-tight text-[#1f1411]">
                {activeChat?.title || "New research thread"}
              </h2>

              <p className="truncate text-[11px] font-medium text-[#756254]">
                Grounded document synthesis &amp; retrieval
              </p>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2.5">
            {file && (
              <div className="hidden items-center gap-2 rounded-full border border-[#cfc0ae] bg-[#fffdf9] px-3.5 py-1.5 text-[11px] font-semibold text-[#3e2723] shadow-2xs sm:flex">
                <FileText
                  size={13}
                  className="text-[#9c4a27]"
                />

                <span className="max-w-[160px] truncate">
                  {file.name}
                </span>

                <span
                  className={`h-2 w-2 rounded-full ${
                    vectorized
                      ? "bg-[#3d7a37]"
                      : extracted
                        ? "bg-amber-600"
                        : "bg-[#9c8978]"
                  }`}
                />
              </div>
            )}

            <div className="flex items-center gap-2 rounded-full border border-[#c8d6c3] bg-[#edf4ea] px-3.5 py-1.5 text-[11px] font-bold text-[#2f5e2a] shadow-2xs">
              <span className="relative flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#3d7a37] opacity-65" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-[#3d7a37]" />
              </span>

              Engine Ready
            </div>
          </div>
        </header>

        {/* SCROLLABLE BODY */}

        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto flex max-w-5xl flex-col gap-5 p-4 sm:p-7">

            {/* ERROR BANNER */}

            {error && (
              <div className="flex items-center justify-between gap-3 rounded-2xl border border-red-300 bg-red-50 px-4 py-3 text-xs text-red-900 shadow-sm">
                <div className="flex items-center gap-2.5">
                  <AlertCircle
                    size={16}
                    className="shrink-0 text-red-600"
                  />

                  <span className="font-semibold">
                    {error}
                  </span>
                </div>

                <button
                  onClick={() => setError("")}
                  className="rounded-lg p-1 text-red-700 hover:bg-red-100"
                >
                  <X size={14} />
                </button>
              </div>
            )}

            {/* DOCUMENT INGESTION */}

            <section
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`rounded-2xl border bg-[#fffdf9] p-5 shadow-[0_6px_24px_rgba(31,20,17,0.07)] transition-all ${
                isDragging
                  ? "border-[#9c4a27] bg-[#fdf5ee] ring-4 ring-[#9c4a27]/15"
                  : "border-[#d4c4b2]"
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                className="hidden"
                onChange={(e) =>
                  handleFileChange(e.target.files?.[0])
                }
              />

              <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
                <div className="flex min-w-0 flex-1 items-center gap-4">
                  <div
                    className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl border transition ${
                      vectorized
                        ? "border-[#b8d1b2] bg-[#e6f2e3] text-[#2f5e2a]"
                        : "border-[#d8c8b6] bg-[#f3eadf] text-[#7c3b1e]"
                    }`}
                  >
                    {vectorized ? (
                      <CheckCircle2 size={22} />
                    ) : (
                      <UploadCloud size={22} />
                    )}
                  </div>

                  {!file ? (
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-sm font-bold text-[#1f1411]">
                          Knowledge Source
                        </h3>

                        <span className="rounded-full border border-[#dfd1c1] bg-[#f4ece2] px-2.5 py-0.5 text-[10px] font-bold text-[#6e5849]">
                          PDF Format
                        </span>
                      </div>

                      <p className="mt-0.5 text-xs text-[#6e5849]">
                        Drag &amp; drop a PDF here, or{" "}
                        <button
                          type="button"
                          onClick={() =>
                            fileInputRef.current?.click()
                          }
                          className="font-bold text-[#9c4a27] underline decoration-[#9c4a27]/50 underline-offset-4 transition hover:text-[#753418]"
                        >
                          browse local files
                        </button>
                      </p>
                    </div>
                  ) : (
                    <div className="flex min-w-0 flex-1 items-center justify-between gap-3 rounded-xl border border-[#d6c7b6] bg-[#f5ede3] px-3.5 py-2.5">
                      <div className="flex min-w-0 items-center gap-3">
                        <FileText
                          size={18}
                          className="shrink-0 text-[#9c4a27]"
                        />

                        <div className="min-w-0">
                          <p className="truncate text-xs font-bold text-[#1f1411]">
                            {file.name}
                          </p>

                          <div className="mt-0.5 flex items-center gap-2 text-[10px] font-medium text-[#6e5849]">
                            <span>
                              {(file.size / 1024 / 1024).toFixed(2)} MB
                            </span>

                            <span>•</span>

                            <span
                              className={`font-bold ${
                                vectorized
                                  ? "text-[#2f5e2a]"
                                  : extracted
                                    ? "text-[#9c4a27]"
                                    : "text-[#6e5849]"
                              }`}
                            >
                              {vectorized
                                ? "Indexed & Searchable"
                                : extracted
                                  ? "Text Extracted"
                                  : "Awaiting Extraction"}
                            </span>
                          </div>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={handleClearFile}
                        disabled={!!processing}
                        className="rounded-lg p-1.5 text-[#6e5849] transition hover:bg-[#e4d6c5] hover:text-[#1f1411] disabled:opacity-40"
                        title="Remove file"
                      >
                        <X size={15} />
                      </button>
                    </div>
                  )}
                </div>

                {/* PIPELINE BUTTONS */}

                <div className="flex flex-wrap items-center gap-2.5 border-t border-[#e6dbd0] pt-3 lg:border-t-0 lg:pt-0">
                  {!file ? (
                    <button
                      type="button"
                      onClick={() =>
                        fileInputRef.current?.click()
                      }
                      className="flex items-center gap-2 rounded-xl border border-[#cbbba8] bg-[#f4ece2] px-4 py-2.5 text-xs font-bold text-[#2b1d19] shadow-2xs transition hover:border-[#9c4a27] hover:bg-[#ebe0d3]"
                    >
                      <UploadCloud
                        size={15}
                        className="text-[#9c4a27]"
                      />
                      Select PDF
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={handleExtract}
                        disabled={!!processing}
                        className={`flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold transition ${
                          extracted
                            ? "border border-[#cbbba8] bg-[#f2e8dc] text-[#2b1d19]"
                            : "bg-[#261915] text-white shadow-sm hover:bg-[#140c0a]"
                        } disabled:opacity-45`}
                      >
                        {processing === "extract" ? (
                          <Loader2
                            size={14}
                            className="animate-spin"
                          />
                        ) : extracted ? (
                          <Check
                            size={14}
                            className="text-[#2f5e2a]"
                          />
                        ) : (
                          <span className="font-mono text-[10px] text-[#e09a72]">
                            01
                          </span>
                        )}

                        {extracted ? "Extracted" : "Extract Text"}
                      </button>

                      <ArrowRight
                        size={14}
                        className="hidden text-[#9c8978] sm:block"
                      />

                      <button
                        type="button"
                        onClick={handleVectorize}
                        disabled={
                          !file || !!processing || vectorized
                        }
                        className={`flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold transition ${
                          vectorized
                            ? "border border-[#b5cfb0] bg-[#e6f2e3] text-[#264d22]"
                            : "bg-[#9c4a27] text-white shadow-sm hover:bg-[#803b1d]"
                        } disabled:opacity-45`}
                      >
                        {processing === "vectorize" ? (
                          <Loader2
                            size={14}
                            className="animate-spin"
                          />
                        ) : vectorized ? (
                          <Check size={14} />
                        ) : (
                          <Database size={14} />
                        )}

                        {vectorized
                          ? "Vectorized"
                          : "Build Index"}
                      </button>
                    </>
                  )}
                </div>
              </div>
            </section>

            {/* CONVERSATION STAGE */}

            <section className="flex min-h-[540px] flex-col overflow-hidden rounded-2xl border border-[#d4c4b2] bg-[#fffdf9] shadow-[0_10px_35px_rgba(31,20,17,0.08)]">

              {/* STAGE HEADER */}

              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#dfd3c5] bg-[#f7f1e8] px-5 py-3.5 sm:px-6">
                <div className="flex items-center gap-3">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#d8c8b6] bg-[#fffdf9] text-[#9c4a27] shadow-2xs">
                    <Sparkles size={17} />
                  </div>

                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-xs font-bold tracking-tight text-[#1f1411]">
                        Synthesis Console
                      </h3>

                      <span className="rounded-md border border-[#d8c8b6] bg-[#fffdf9] px-2 py-0.5 font-mono text-[10px] font-bold text-[#5c483b]">
                        {messages.length} msgs
                      </span>
                    </div>

                    <p className="text-[11px] font-medium text-[#756254]">
                      {getModeDescription(answerMode)}
                    </p>
                  </div>
                </div>

                {/* THREE ENGINE SWITCHER */}

                <div className="flex flex-wrap items-center gap-1 rounded-xl border border-[#cfc0ae] bg-[#e9dfd2] p-1">

                  {/* LLM */}

                  <button
                    type="button"
                    onClick={() => setAnswerMode("llm")}
                    disabled={chatLoading}
                    className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-bold transition-all ${
                      answerMode === "llm"
                        ? "bg-[#261915] text-white shadow-xs"
                        : "text-[#5c483b] hover:text-[#1f1411]"
                    } disabled:opacity-50`}
                  >
                    <Brain
                      size={14}
                      className={
                        answerMode === "llm"
                          ? "text-[#e09a72]"
                          : "opacity-75"
                      }
                    />
                    LLM
                  </button>

                  {/* RULE BASED */}

                  <button
                    type="button"
                    onClick={() => setAnswerMode("rule_based")}
                    disabled={chatLoading}
                    className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-bold transition-all ${
                      answerMode === "rule_based"
                        ? "bg-[#9c4a27] text-white shadow-xs"
                        : "text-[#5c483b] hover:text-[#1f1411]"
                    } disabled:opacity-50`}
                  >
                    <Cpu
                      size={14}
                      className={
                        answerMode === "rule_based"
                          ? "text-white"
                          : "opacity-75"
                      }
                    />
                    Rule-Based
                  </button>

                  {/* TF-IDF */}

                  <button
                    type="button"
                    onClick={() => setAnswerMode("tfidf")}
                    disabled={chatLoading}
                    className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-bold transition-all ${
                      answerMode === "tfidf"
                        ? "bg-[#51458a] text-white shadow-xs"
                        : "text-[#5c483b] hover:text-[#1f1411]"
                    } disabled:opacity-50`}
                  >
                    <Database
                      size={14}
                      className={
                        answerMode === "tfidf"
                          ? "text-white"
                          : "opacity-75"
                      }
                    />
                    TF-IDF
                  </button>
                </div>
              </div>

              {/* MESSAGES */}

              <div className="flex-1 space-y-6 bg-[#f5efe6] px-4 py-6 sm:px-8">
                {messages.length === 0 && !chatLoading ? (
                  <div className="mx-auto flex min-h-[310px] max-w-md flex-col items-center justify-center text-center">
                    <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-[#d6c7b6] bg-[#fffdf9] text-[#9c4a27] shadow-sm">
                      <BookOpen
                        size={24}
                        strokeWidth={1.85}
                      />
                    </div>

                    <h3 className="text-base font-bold tracking-tight text-[#1f1411]">
                      Interrogate your document
                    </h3>

                    <p className="mt-1.5 text-xs leading-relaxed text-[#6e5849]">
                      Upload and index a PDF above, then ask
                      analytical questions, extract structured
                      summaries, or verify specific clauses.
                    </p>

                    <div className="mt-6 flex flex-wrap justify-center gap-2">
                      {[
                        "Provide an executive summary",
                        "Extract key findings & metrics",
                        "List critical definitions",
                      ].map((prompt) => (
                        <button
                          key={prompt}
                          type="button"
                          onClick={() => {
                            setQuestion(prompt);
                            textareaRef.current?.focus();
                          }}
                          className="rounded-xl border border-[#cfc0ae] bg-[#fffdf9] px-3.5 py-2 text-[11px] font-semibold text-[#3e2723] shadow-2xs transition hover:-translate-y-0.5 hover:border-[#9c4a27] hover:bg-[#fdf6ee]"
                        >
                          {prompt}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  messages.map((message, index) => {
                    const isUser = message.role === "user";

                    return (
                      <div
                        key={message.id || index}
                        className={`flex items-start gap-3.5 ${
                          isUser ? "flex-row-reverse" : ""
                        }`}
                      >
                        <div
                          className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-xl text-xs shadow-xs ${
                            isUser
                              ? "bg-[#261915] text-white"
                              : "border border-[#d4c4b2] bg-[#fffdf9] text-[#9c4a27]"
                          }`}
                        >
                          {isUser ? (
                            <User size={15} />
                          ) : (
                            <Bot size={16} />
                          )}
                        </div>

                        <div
                          className={`${
                            isUser
                              ? "items-end"
                              : "items-start"
                          } flex max-w-[85%] flex-col sm:max-w-[78%]`}
                        >
                          <div className="mb-1 flex items-center gap-2 px-1 text-[10px] font-bold uppercase tracking-wider text-[#756254]">
                            <span>
                              {isUser ? "You" : "DocuMind"}
                            </span>

                            {!isUser && (
                              <span
                                className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${
                                  getEngineBadgeClass(
                                    message.answer_mode
                                  )
                                }`}
                              >
                                {message.engine ??
                                  getEngineLabel(message.answer_mode)}
                              </span>
                            )}
                          </div>

                          <div
                            className={`rounded-2xl px-4 py-3.5 text-[13.5px] leading-relaxed shadow-xs ${
                              isUser
                                ? "rounded-tr-sm bg-[#261915] text-[#fffaf5]"
                                : "rounded-tl-sm border border-[#d6c7b6] bg-[#fffdf9] text-[#1f1411]"
                            }`}
                          >
                            {isUser ? (
                              <p className="whitespace-pre-wrap">
                                {message.content}
                              </p>
                            ) : (
                              <div className="prose prose-sm max-w-none text-[#1f1411] prose-headings:font-bold prose-headings:tracking-tight prose-headings:text-[#1f1411] prose-p:leading-relaxed prose-a:text-[#9c4a27] prose-strong:text-[#1f1411] prose-code:rounded-md prose-code:bg-[#f2e8dc] prose-code:px-1.5 prose-code:py-0.5 prose-code:font-mono prose-code:text-xs prose-code:text-[#7c3b1e] prose-pre:rounded-xl prose-pre:border prose-pre:border-[#d6c7b6] prose-pre:bg-[#f7f1e8] prose-blockquote:border-l-[#9c4a27] prose-blockquote:text-[#5c483b] prose-th:bg-[#f2e8dc] prose-th:px-3 prose-th:py-2 prose-td:border-[#dfd3c5] prose-td:px-3 prose-td:py-2">
                                <ReactMarkdown
                                  remarkPlugins={[remarkGfm]}
                                >
                                  {message.content}
                                </ReactMarkdown>
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    );
                  })
                )}

                {/* THINKING INDICATOR */}

                {chatLoading && (
                  <div className="flex items-start gap-3.5">
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[#d4c4b2] bg-[#fffdf9] text-[#9c4a27] shadow-2xs">
                      <Bot size={16} />
                    </div>

                    <div className="flex items-center gap-2.5 rounded-2xl rounded-tl-sm border border-[#d6c7b6] bg-[#fffdf9] px-4 py-3 text-xs font-semibold text-[#5c483b] shadow-xs">
                      <Loader2
                        size={14}
                        className="animate-spin text-[#9c4a27]"
                      />

                      <span>
                        {getLoadingMessage(requestMode)}
                      </span>
                    </div>
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>

              {/* COMPOSER */}

              <div className="border-t border-[#dfd3c5] bg-[#f7f1e8] p-4 sm:px-6 sm:py-4">
                <form
                  onSubmit={handleAsk}
                  className="mx-auto flex max-w-4xl items-end gap-2.5 rounded-2xl border border-[#c7b6a3] bg-[#fffdf9] p-2 shadow-sm transition focus-within:border-[#9c4a27] focus-within:ring-4 focus-within:ring-[#9c4a27]/15"
                >
                  <textarea
                    ref={textareaRef}
                    rows={1}
                    value={question}
                    onChange={(e) =>
                      setQuestion(e.target.value)
                    }
                    onKeyDown={handleKeyDown}
                    placeholder="Ask a question about your document..."
                    disabled={chatLoading}
                    className="max-h-[140px] flex-1 resize-none bg-transparent px-3 py-2 text-xs leading-relaxed text-[#1f1411] outline-none placeholder:text-[#8c7769] sm:text-sm"
                  />

                  <button
                    type="submit"
                    disabled={
                      !question.trim() || chatLoading
                    }
                    className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#9c4a27] text-white shadow-sm transition hover:bg-[#803b1d] active:scale-95 disabled:cursor-not-allowed disabled:bg-[#cbbba8] disabled:opacity-60"
                    title="Send message"
                  >
                    {chatLoading ? (
                      <Loader2
                        size={16}
                        className="animate-spin"
                      />
                    ) : (
                      <ArrowUp
                        size={17}
                        strokeWidth={2.4}
                      />
                    )}
                  </button>
                </form>

                <div className="mx-auto mt-2 flex max-w-4xl items-center justify-between px-1 text-[10px] font-medium text-[#756254]">
                  <span>
                    Press{" "}
                    <kbd className="font-mono font-bold text-[#3e2723]">
                      Enter
                    </kbd>{" "}
                    to send ·{" "}
                    <kbd className="font-mono font-bold text-[#3e2723]">
                      Shift + Enter
                    </kbd>{" "}
                    for new line
                  </span>

                  <span
                    className={
                      vectorized
                        ? "font-bold text-[#2f5e2a]"
                        : "text-[#756254]"
                    }
                  >
                    {vectorized
                      ? "● Vector index active"
                      : "Tip: Build index for semantic retrieval"}
                  </span>
                </div>
              </div>
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}

