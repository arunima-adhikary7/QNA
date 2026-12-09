
import { useEffect, useRef, useState } from "react";
import type { FormEvent, MouseEvent } from "react";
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
  Brain,
  Settings2,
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

  const initializationRef = useRef(false);
  const activeIdRef = useRef("");
  const interactionVersionRef = useRef(0);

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

  // NEW: Answer engine selection
  const [answerMode, setAnswerMode] = useState<AnswerMode>("llm");

  const setCurrentChat = (id: string) => {
    activeIdRef.current = id;
    setActiveId(id);
  };

  const activeChat = conversations.find((chat) => chat.id === activeId);

  const filteredChats = conversations.filter((chat) =>
    (chat.title || "New chat")
      .toLowerCase()
      .includes(search.toLowerCase())
  );

  // -----------------------------------------------------
  // ERROR HANDLING
  // -----------------------------------------------------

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

    return err instanceof Error ? err.message : "Something went wrong.";
  };

  // -----------------------------------------------------
  // INITIAL CONVERSATION LOADING
  // -----------------------------------------------------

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
            console.error("Could not load initial chat:", detailError);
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

  // -----------------------------------------------------
  // AUTO SCROLL
  // -----------------------------------------------------

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, chatLoading]);

  // -----------------------------------------------------
  // PDF SELECTION
  // -----------------------------------------------------

  const handleFileChange = (selected?: File) => {
    if (!selected) return;

    if (
      selected.type !== "application/pdf" &&
      !selected.name.toLowerCase().endsWith(".pdf")
    ) {
      setError("Please select a valid PDF file.");
      return;
    }

    setFile(selected);
    setVectorized(false);
    setError("");
  };

  // -----------------------------------------------------
  // PDF EXTRACTION
  // -----------------------------------------------------

  const handleExtract = async () => {
    if (!file) {
      setError("Please select a PDF first.");
      return;
    }

    try {
      setProcessing("extract");
      setError("");

      await extractFull(file);

      setVectorized(false);
    } catch (err) {
      setError(getError(err));
    } finally {
      setProcessing("");
    }
  };

  // -----------------------------------------------------
  // VECTORIZE
  // -----------------------------------------------------

  const handleVectorize = async () => {
    if (!file) {
      setError("Please select a PDF first.");
      return;
    }

    try {
      setProcessing("vectorize");
      setError("");

      const result = await vectorize();
      console.log("VECTORIZE RESPONSE:", result);

      setVectorized(true);
    } catch (err) {
      setError(getError(err));
    } finally {
      setProcessing("");
    }
  };

  // -----------------------------------------------------
  // CREATE NEW CHAT
  // -----------------------------------------------------

  const handleNewChat = async () => {
    if (chatLoading) return;

    try {
      setError("");
      interactionVersionRef.current++;

      const newChat = await createConversation("New chat");

      setConversations((previous) =>
        [newChat, ...previous.filter((chat) => chat.id !== newChat.id)].slice(0, 7)
      );

      setCurrentChat(newChat.id);
      setMessages([]);
      setQuestion("");
      setSidebarOpen(false);
    } catch (err) {
      setError(getError(err));
    }
  };

  // -----------------------------------------------------
  // SELECT PREVIOUS CHAT
  // -----------------------------------------------------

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

  // -----------------------------------------------------
  // DELETE CHAT
  // -----------------------------------------------------

  const handleDeleteChat = async (
    event: MouseEvent<HTMLButtonElement>,
    id: string
  ) => {
    event.stopPropagation();

    if (deletingId || chatLoading) return;

    if (!window.confirm("Are you sure you want to delete this conversation?")) {
      return;
    }

    try {
      setDeletingId(id);
      setError("");

      await deleteConversation(id);

      const remaining = conversations.filter((chat) => chat.id !== id);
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

  // -----------------------------------------------------
  // ASK QUESTION
  // -----------------------------------------------------

  const handleAsk = async (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault();

    const currentQuestion = question.trim();

    if (!currentQuestion || chatLoading) return;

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

      setMessages((previous) => [...previous, userMessage]);
      setQuestion("");
      setChatLoading(true);

      // NEW: Send selected answer mode to the backend
      const response = await askQuestion(
        currentQuestion,
        conversationId,
        answerMode
      );

      console.log("QUESTION:", currentQuestion);
      console.log("CONVERSATION ID:", conversationId);
      console.log("ANSWER MODE:", answerMode);
      console.log("BACKEND RESPONSE:", response);

      const answer = response.answer;

      if (typeof answer !== "string" || !answer.trim()) {
        throw new Error("The backend returned an empty answer.");
      }

      const assistantMessage: ChatMessage = {
        role: "assistant",
        content: answer,
        created_at: new Date().toISOString(),
      };

      if (
        activeIdRef.current === conversationId &&
        interactionVersionRef.current === requestVersion
      ) {
        setMessages((previous) => [...previous, assistantMessage]);
      }

      const currentChat = conversations.find(
        (chat) => chat.id === conversationId
      );

      const title =
        !currentChat || currentChat.title === "New chat"
          ? currentQuestion.slice(0, 45)
          : currentChat.title;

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

      void getConversation(conversationId)
        .then((updated) => {
          setConversations((previous) =>
            previous.map((chat) =>
              chat.id === conversationId
                ? { ...chat, ...updated }
                : chat
            )
          );
        })
        .catch((historyError) => {
          console.warn("History refresh failed:", historyError);
        });
    } catch (err) {
      setError(getError(err));
    } finally {
      setChatLoading(false);
    }
  };

  // -----------------------------------------------------
  // UI
  // -----------------------------------------------------

  return (
    <div className="flex h-screen overflow-hidden bg-[#f7f9f8] text-slate-800">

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
        <div className="flex h-[75px] items-center gap-3 border-b px-5">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-600 text-white">
            <FileText size={22} />
          </div>

          <div>
            <h1 className="text-lg font-bold text-slate-900">DocuMind</h1>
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

        <div className="p-4">
          <button
            onClick={handleNewChat}
            disabled={chatLoading}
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

        <div className="flex-1 space-y-1 overflow-y-auto px-3 pb-4">
          {historyLoading && conversations.length === 0 ? (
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
                <MessageSquare size={16} className="shrink-0 text-emerald-600" />

                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs font-semibold">
                    {chat.title || "New chat"}
                  </p>
                  <p className="mt-1 text-[10px] text-slate-400">
                    {chat.messages?.length || 0} messages
                  </p>
                </div>

                <button
                  onClick={(event) => handleDeleteChat(event, chat.id)}
                  disabled={deletingId === chat.id || chatLoading}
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

        <div className="border-t p-4">
          <div className="flex items-center gap-3 rounded-xl bg-slate-50 p-3">
            <Sparkles className="text-emerald-600" size={20} />
            <div>
              <p className="text-xs font-semibold">Private workspace</p>
              <p className="text-[10px] text-slate-400">Conversation history</p>
            </div>
            <CheckCircle2 size={17} className="ml-auto text-emerald-500" />
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="flex min-w-0 flex-1 flex-col">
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

            {/* PDF UPLOAD AND VECTOR DATABASE */}

            <section className="grid gap-4 md:grid-cols-2">
              <div className="rounded-2xl border bg-white p-5 shadow-sm">
                <div className="mb-4 flex items-center gap-3">
                  <div className="rounded-xl bg-emerald-50 p-3 text-emerald-700">
                    <Upload size={20} />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold">Upload Document</h3>
                    <p className="text-[11px] text-slate-400">Select your PDF file</p>
                  </div>
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,application/pdf"
                  className="hidden"
                  onChange={(e) => handleFileChange(e.target.files?.[0])}
                />

                {!file ? (
                  <button
                    onClick={() => fileInputRef.current?.click()}
                    className="flex min-h-[110px] w-full flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 bg-slate-50 hover:border-emerald-400"
                  >
                    <FileText size={25} className="mb-2 text-emerald-600" />
                    <span className="text-xs font-semibold">Choose PDF file</span>
                    <span className="mt-1 text-[10px] text-slate-400">
                      Only PDF documents
                    </span>
                  </button>
                ) : (
                  <div className="flex items-center gap-3 rounded-xl border border-emerald-100 bg-emerald-50 p-3">
                    <FileText size={22} className="text-emerald-600" />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-semibold">{file.name}</p>
                      <p className="text-[10px] text-slate-500">
                        {(file.size / 1024 / 1024).toFixed(2)} MB
                      </p>
                    </div>
                    <button
                      onClick={() => {
                        setFile(null);
                        setVectorized(false);
                        if (fileInputRef.current) fileInputRef.current.value = "";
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

              <div className="rounded-2xl border bg-white p-5 shadow-sm">
                <div className="mb-4 flex items-center gap-3">
                  <div className="rounded-xl bg-violet-50 p-3 text-violet-700">
                    <Database size={20} />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold">Vector Database</h3>
                    <p className="text-[11px] text-slate-400">
                      Prepare document for semantic search
                    </p>
                  </div>
                </div>

                <div className="rounded-xl bg-violet-50 p-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <p className="text-xs font-semibold">Create Embeddings</p>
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
                    {vectorized ? "Vectorization Completed" : "Start Vectorization"}
                  </button>
                </div>
              </div>
            </section>

            {/* CHAT */}

            <section className="flex min-h-[480px] flex-col overflow-hidden rounded-2xl border bg-white shadow-sm">

              {/* CHAT HEADER */}

              <div className="flex flex-wrap items-center gap-3 border-b px-5 py-4">
                <div className="rounded-xl bg-emerald-50 p-2.5 text-emerald-700">
                  <MessageSquare size={20} />
                </div>

                <div>
                  <h3 className="text-sm font-bold">Chat with your PDF</h3>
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

              {/* NEW: ANSWER ENGINE SELECTOR */}

              <div className="border-b bg-white px-5 py-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <Settings2 size={17} className="text-slate-500" />
                    <div>
                      <p className="text-xs font-bold text-slate-800">
                        Answer Engine
                      </p>
                      <p className="text-[10px] text-slate-400">
                        Choose how your PDF answers are generated
                      </p>
                    </div>
                  </div>

                  <div className="flex rounded-xl border bg-slate-50 p-1">
                    <button
                      type="button"
                      onClick={() => setAnswerMode("llm")}
                      disabled={chatLoading}
                      className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition ${
                        answerMode === "llm"
                          ? "bg-emerald-600 text-white shadow-sm"
                          : "text-slate-600 hover:bg-white"
                      } disabled:cursor-not-allowed disabled:opacity-50`}
                    >
                      <Brain size={15} />
                      LLM
                    </button>

                    <button
                      type="button"
                      onClick={() => setAnswerMode("rule_based")}
                      disabled={chatLoading}
                      className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition ${
                        answerMode === "rule_based"
                          ? "bg-violet-600 text-white shadow-sm"
                          : "text-slate-600 hover:bg-white"
                      } disabled:cursor-not-allowed disabled:opacity-50`}
                    >
                      <Settings2 size={15} />
                      Rule-Based
                    </button>
                  </div>
                </div>

                <div className="mt-3 flex items-start gap-2 rounded-lg bg-slate-50 px-3 py-2">
                  {answerMode === "llm" ? (
                    <>
                      <Brain size={14} className="mt-0.5 shrink-0 text-emerald-600" />
                      <p className="text-[10px] leading-5 text-slate-500">
                        <span className="font-semibold text-emerald-700">
                          LLM mode:
                        </span>{" "}
                        Uses Ollama to generate answers from retrieved PDF content.
                      </p>
                    </>
                  ) : (
                    <>
                      <Settings2 size={14} className="mt-0.5 shrink-0 text-violet-600" />
                      <p className="text-[10px] leading-5 text-slate-500">
                        <span className="font-semibold text-violet-700">
                          Rule-Based mode:
                        </span>{" "}
                        Uses Python matching and sentence extraction on retrieved PDF content. Ollama is not used.
                      </p>
                    </>
                  )}
                </div>
              </div>

              {/* CHAT MESSAGES */}

              <div className="flex-1 space-y-5 bg-[#fbfcfb] p-4 sm:p-6">
                {messages.length === 0 && !chatLoading && (
                  <div className="flex min-h-[280px] flex-col items-center justify-center text-center">
                    <div className="mb-4 rounded-2xl bg-emerald-50 p-4 text-emerald-600">
                      <Sparkles size={28} />
                    </div>

                    <h3 className="text-sm font-bold">Where should we start?</h3>

                    <p className="mt-2 max-w-sm text-xs leading-6 text-slate-400">
                      Ask questions about your indexed PDF. Your answers will include source information when available.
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
                      message.role === "user" ? "flex-row-reverse" : ""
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
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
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
                      <Loader2 size={15} className="animate-spin text-emerald-600" />
                      {answerMode === "llm"
                        ? "Generating answer with Ollama..."
                        : "Finding an answer using rule-based matching..."}
                    </div>
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>

              {/* QUESTION INPUT */}

              <form
                onSubmit={handleAsk}
                className="border-t bg-white p-4 sm:p-5"
              >
                <p className="mb-2 text-[10px] text-slate-500">
                  Document Q&A: Ask questions about your indexed PDF.
                </p>

                <div className="flex items-end gap-2 rounded-xl border bg-slate-50 p-2 focus-within:border-emerald-400 focus-within:bg-white">
                  <textarea
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        void handleAsk();
                      }
                    }}
                    disabled={chatLoading}
                    rows={1}
                    placeholder="Ask a question about your document..."
                    className="max-h-32 min-h-[40px] flex-1 resize-y bg-transparent px-2 py-2 text-xs outline-none"
                  />

                  <button
                    type="submit"
                    disabled={!question.trim() || chatLoading}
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
                <p className="flex-1 break-words">{error}</p>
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
