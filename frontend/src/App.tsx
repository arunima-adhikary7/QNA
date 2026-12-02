
import { useRef, useState } from "react";
import {
  FileText,
  Upload,
  Database,
  MessageSquare,
  Search,
  Loader2,
  CheckCircle2,
  AlertCircle,
  Sparkles,
  X,
  Send,
  Bot,
  User,
} from "lucide-react";

import {
  extractFull,
  vectorize,
  askQuestion,
  type ApiResponse,
} from "./services/api";

type Status = "idle" | "loading" | "success" | "error";

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [activeAction, setActiveAction] = useState("");
  const [error, setError] = useState("");
  const [vectorized, setVectorized] = useState(false);

  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [chatLoading, setChatLoading] = useState(false);

  const runAction = async (
    action: string,
    callback: () => Promise<ApiResponse>
  ) => {
    setStatus("loading");
    setActiveAction(action);
    setError("");

    try {
      const data = await callback();

      setStatus("success");

      return data;
    } catch (err: unknown) {
      const message =
        typeof err === "object" &&
        err !== null &&
        "response" in err &&
        typeof err.response === "object" &&
        err.response !== null &&
        "data" in err.response
          ? JSON.stringify(err.response.data)
          : err instanceof Error
            ? err.message
            : "Something went wrong.";

      setError(message);
      setStatus("error");

      return null;
    }
  };

  const handleFileChange = (selected: File | undefined) => {
    if (!selected) return;

    if (
      selected.type !== "application/pdf" &&
      !selected.name.toLowerCase().endsWith(".pdf")
    ) {
      setError("Please select a PDF file.");
      setStatus("error");
      return;
    }

    setFile(selected);
    setVectorized(false);
    setMessages([]);
    setError("");
    setStatus("idle");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleUploadAndExtract = async () => {
    if (!file) return;

    const result = await runAction(
      "upload",
      () => extractFull(file)
    );

    if (result) {
      setStatus("success");
    }
  };

  const handleVectorize = async () => {
    const result = await runAction(
      "vectorize",
      vectorize
    );

    if (result) {
      setVectorized(true);
    }
  };

  const handleAsk = async () => {
    const currentQuestion = question.trim();

    if (!currentQuestion || chatLoading || !vectorized) return;

    setQuestion("");

    setMessages((previous) => [
      ...previous,
      {
        role: "user",
        content: currentQuestion,
      },
    ]);

    setChatLoading(true);
    setError("");

    try {
      const response = await askQuestion(currentQuestion);

      const answer =
        response.answer ??
        response.response ??
        response.message ??
        JSON.stringify(response, null, 2);

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content:
            typeof answer === "string"
              ? answer
              : JSON.stringify(answer, null, 2),
        },
      ]);
    } catch (err: unknown) {
      const message =
        err instanceof Error
          ? err.message
          : "Unable to get an answer.";

      setError(message);
    } finally {
      setChatLoading(false);
    }
  };

  const isProcessing = status === "loading";

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center gap-3 px-5 py-5">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-600 text-white">
            <FileText size={23} />
          </div>

          <div >
            <h1 className="text-xl font-bold tracking-tight text-slate-900 ">
              DocuMind
            </h1>
            <p className="text-xs text-slate-400">
              Chat with your PDF
            </p>
          </div>

          <div className="ml-auto flex items-center gap-2 rounded-full border border-slate-200 px-3 py-2 text-xs font-medium text-slate-600">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            API configured
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-7 px-5 py-8">
        {/* UPLOAD PDF */}

        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="mb-5 flex items-center gap-3">
            <div className="rounded-xl bg-indigo-50 p-3 text-indigo-600">
              <Upload size={22} />
            </div>

            <div>
              <h2 className="font-semibold text-slate-900">
                Upload your PDF
              </h2>
              <p className="text-xs text-slate-400">
                Select a document to extract its content
              </p>
            </div>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            className="hidden"
            onChange={(event) =>
              handleFileChange(event.target.files?.[0])
            }
          />

          {!file ? (
            <button
              onClick={() => fileInputRef.current?.click()}
              className="flex min-h-44 w-full flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 bg-slate-50 px-4 text-center transition hover:border-indigo-400 hover:bg-indigo-50/40"
            >
              <div className="mb-3 rounded-full bg-white p-4 text-indigo-600 shadow-sm">
                <FileText size={27} />
              </div>

              <p className="text-sm font-semibold text-slate-700">
                Choose a PDF file
              </p>

              <p className="mt-1 text-xs text-slate-400">
                Click to browse your computer
              </p>
            </button>
          ) : (
            <div className="flex items-center justify-between rounded-xl border border-indigo-100 bg-indigo-50 p-4">
              <div className="flex min-w-0 items-center gap-3">
                <div className="rounded-lg bg-white p-2 text-indigo-600">
                  <FileText size={22} />
                </div>

                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-indigo-900">
                    {file.name}
                  </p>

                  <p className="text-xs text-indigo-600">
                    {(file.size / 1024 / 1024).toFixed(2)} MB
                  </p>
                </div>
              </div>

              <button
                onClick={() => {
                  setFile(null);
                  setVectorized(false);
                  setMessages([]);
                  setStatus("idle");
                  setError("");
                }}
                disabled={isProcessing}
                className="rounded-lg p-2 text-indigo-600 hover:bg-indigo-100 disabled:opacity-40"
                aria-label="Remove PDF"
              >
                <X size={19} />
              </button>
            </div>
          )}

          {file && (
            <button
              onClick={handleUploadAndExtract}
              disabled={isProcessing}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isProcessing && activeAction === "upload" ? (
                <Loader2 size={18} className="animate-spin" />
              ) : (
                <FileText size={18} />
              )}

              Extract PDF content
            </button>
          )}
        </section>

        {/* VECTORIZATION */}

        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="mb-5 flex items-center gap-3">
            <div className="rounded-xl bg-violet-50 p-3 text-violet-600">
              <Database size={22} />
            </div>

            <div>
              <h2 className="font-semibold text-slate-900">
                Vector database
              </h2>

              <p className="text-xs text-slate-400">
                Convert extracted content into searchable embeddings
              </p>
            </div>
          </div>

          <div className="flex flex-col justify-between gap-4 rounded-xl bg-violet-50/70 p-5 sm:flex-row sm:items-center">
            <div>
              <h3 className="font-semibold text-slate-900">
                Create embeddings
              </h3>

              <p className="mt-1 text-sm text-slate-500">
                Prepare your PDF for semantic search and question answering.
              </p>

              <p className="mt-2 text-xs text-slate-500">
                Model: all-MiniLM-L6-v2
              </p>
            </div>

            <button
              onClick={handleVectorize}
              disabled={!file || isProcessing || vectorized}
              className="flex shrink-0 items-center justify-center gap-2 rounded-xl bg-violet-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-violet-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {isProcessing && activeAction === "vectorize" ? (
                <Loader2 size={18} className="animate-spin" />
              ) : vectorized ? (
                <CheckCircle2 size={18} />
              ) : (
                <Database size={18} />
              )}

              {vectorized ? "Vectorized" : "Start vectorization"}
            </button>
          </div>

          {vectorized && (
            <p className="mt-3 flex items-center gap-2 text-sm font-medium text-emerald-600">
              <CheckCircle2 size={17} />
              Your document is ready for questions.
            </p>
          )}
        </section>

        {/* CHAT SECTION */}

        <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
          <div className="flex items-center gap-3 border-b border-slate-100 p-6">
            <div className="rounded-xl bg-emerald-50 p-3 text-emerald-600">
              <MessageSquare size={22} />
            </div>

            <div>
              <h2 className="font-semibold text-slate-900">
                Chat with your PDF
              </h2>

              <p className="text-xs text-slate-400">
                Ask questions and get answers from your document
              </p>
            </div>
          </div>

          <div className="flex min-h-80 flex-col gap-4 bg-slate-50/70 p-5">
            {messages.length === 0 && (
              <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
                <div className="mb-4 rounded-full bg-white p-5 text-emerald-600 shadow-sm">
                  <Sparkles size={27} />
                </div>

                <h3 className="font-semibold text-slate-800">
                  Ask your document anything
                </h3>

                <p className="mt-2 max-w-sm text-sm leading-6 text-slate-400">
                  Upload your PDF and complete vectorization to start
                  asking questions about its content.
                </p>
              </div>
            )}

            {messages.map((message, index) => (
              <div
                key={index}
                className={`flex items-start gap-3 ${
                  message.role === "user"
                    ? "flex-row-reverse"
                    : "flex-row"
                }`}
              >
                <div
                  className={`rounded-full p-2 ${
                    message.role === "user"
                      ? "bg-indigo-100 text-indigo-600"
                      : "bg-emerald-100 text-emerald-600"
                  }`}
                >
                  {message.role === "user" ? (
                    <User size={17} />
                  ) : (
                    <Bot size={17} />
                  )}
                </div>

                <div
                  className={`max-w-[85%] whitespace-pre-wrap rounded-2xl px-4 py-3 text-sm leading-6 ${
                    message.role === "user"
                      ? "bg-indigo-600 text-white"
                      : "border border-slate-200 bg-white text-slate-700"
                  }`}
                >
                  {message.content}
                </div>
              </div>
            ))}

            {chatLoading && (
              <div className="flex items-center gap-3">
                <div className="rounded-full bg-emerald-100 p-2 text-emerald-600">
                  <Bot size={17} />
                </div>

                <div className="flex items-center gap-2 rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-500">
                  <Loader2 size={16} className="animate-spin" />
                  Searching your document...
                </div>
              </div>
            )}
          </div>

          <form
            onSubmit={(event) => {
              event.preventDefault();
              handleAsk();
            }}
            className="border-t border-slate-100 bg-white p-4"
          >
            <div className="flex items-center gap-3">
              <div className="relative flex-1">
                <Search
                  size={18}
                  className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-400"
                />

                <input
                  value={question}
                  onChange={(event) =>
                    setQuestion(event.target.value)
                  }
                  disabled={!vectorized || chatLoading}
                  placeholder={
                    vectorized
                      ? "Ask something about your PDF..."
                      : "Upload and vectorize a PDF first..."
                  }
                  className="w-full rounded-xl border border-slate-200 py-3 pl-11 pr-4 text-sm outline-none transition focus:border-emerald-500 focus:ring-2 focus:ring-emerald-100 disabled:bg-slate-50 disabled:text-slate-400"
                />
              </div>

              <button
                type="submit"
                disabled={
                  !vectorized ||
                  !question.trim() ||
                  chatLoading
                }
                className="flex items-center justify-center gap-2 rounded-xl bg-emerald-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Send size={17} />
                <span className="hidden sm:inline">Send</span>
              </button>
            </div>
          </form>
        </section>

        {/* ERROR / STATUS */}

        {(error || status === "success") && (
          <div
            className={`flex items-start gap-3 rounded-xl p-4 text-sm ${
              error
                ? "border border-red-100 bg-red-50 text-red-700"
                : "border border-emerald-100 bg-emerald-50 text-emerald-700"
            }`}
          >
            {error ? (
              <AlertCircle size={19} className="shrink-0" />
            ) : (
              <CheckCircle2 size={19} className="shrink-0" />
            )}

            <div className="min-w-0">
              <p className="font-semibold">
                {error ? "Something went wrong" : "Operation completed"}
              </p>

              {error && (
                <p className="mt-1 break-words">{error}</p>
              )}

              {!error && (
                <p className="mt-1">
                  {activeAction === "upload"
                    ? "PDF extraction completed."
                    : activeAction === "vectorize"
                      ? "Vectorization completed."
                      : "Your request completed successfully."}
                </p>
              )}
            </div>
          </div>
        )}

        <footer className="border-t border-slate-200 py-5 text-center text-xs text-slate-400">
          DocuMind · PDF Extraction and RAG Workspace
        </footer>
      </main>
    </div>
  );
}

export default App;
