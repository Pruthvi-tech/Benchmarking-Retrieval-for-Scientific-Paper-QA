import {
  AlertCircle,
  BookOpenCheck,
  ChevronDown,
  ChevronUp,
  Clock,
  Cpu,
  Quote,
  Send,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { apiClient, ApiError } from "../api/client";
import { CollapsiblePanel, ErrorAlert } from "../components/StatePanels";
import type {
  BenchmarkQuestionItem,
  ConfigMetadataResponse,
  FaithfulnessEvalResult,
  PaperSummary,
  RAGQuestionResponse,
} from "../types/api";

export function AskResearchAIPage() {
  const [searchParams] = useSearchParams();
  const initialPaperId = searchParams.get("paperId") || "";
  const initialQuestionId = searchParams.get("questionId") || "";
  const initialQuestionText = searchParams.get("questionText") || "";

  const [configMeta, setConfigMeta] = useState<ConfigMetadataResponse | null>(null);
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [paperSearch, setPaperSearch] = useState("");
  const [selectedPaperId, setSelectedPaperId] = useState(initialPaperId);
  const [paperQuestions, setPaperQuestions] = useState<BenchmarkQuestionItem[]>([]);
  const [selectedQuestionId, setSelectedQuestionId] = useState<string | null>(
    initialQuestionId || null
  );
  const [questionText, setQuestionText] = useState(initialQuestionText);

  const [chunkingStrategy, setChunkingStrategy] = useState("fixed");
  const [retrievalMethod, setRetrievalMethod] = useState("hybrid");
  const [embeddingModel, setEmbeddingModel] = useState("all-MiniLM-L6-v2");
  const [topK, setTopK] = useState(5);
  const [generationMode, setGenerationMode] = useState<"extractive" | "gemini">("extractive");

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RAGQuestionResponse | null>(null);
  const [expandedChunks, setExpandedChunks] = useState<Record<string, boolean>>({});
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);

  const [judgeProvider, setJudgeProvider] = useState<"gemini" | "mock">("mock");
  const [judging, setJudging] = useState(false);
  const [judgeError, setJudgeError] = useState<string | null>(null);
  const [judgeResult, setJudgeResult] = useState<FaithfulnessEvalResult | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    apiClient
      .getConfig(ctrl.signal)
      .then((cfg) => setConfigMeta(cfg))
      .catch(() => {});
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      apiClient
        .getPapers({ page: 1, pageSize: 25, search: paperSearch }, ctrl.signal)
        .then((res) => {
          setPapers(res.items);
          if (!selectedPaperId && res.items.length > 0) {
            setSelectedPaperId(res.items[0].paper_id);
          }
        })
        .catch(() => {});
    }, 200);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [paperSearch, selectedPaperId]);

  useEffect(() => {
    if (!selectedPaperId) return;
    const ctrl = new AbortController();
    apiClient
      .getPaperQuestions(selectedPaperId, ctrl.signal)
      .then((res) => {
        setPaperQuestions(res.questions);
        if (initialQuestionId && res.questions.some((q) => q.question_id === initialQuestionId)) {
          const match = res.questions.find((q) => q.question_id === initialQuestionId);
          if (match && !questionText) setQuestionText(match.question_text);
        }
      })
      .catch(() => setPaperQuestions([]));
    return () => ctrl.abort();
  }, [selectedPaperId]);

  const allowedChunkingForEmbedding = useMemo(() => {
    if (!configMeta) {
      return embeddingModel === "BAAI/bge-small-en-v1.5"
        ? ["section_aware"]
        : ["fixed", "section_aware", "semantic"];
    }
    return configMeta.embedding_chunking_matrix[embeddingModel] || ["section_aware"];
  }, [configMeta, embeddingModel]);

  const invalidComboSelected =
    (retrievalMethod === "dense" || retrievalMethod === "hybrid") &&
    !allowedChunkingForEmbedding.includes(chunkingStrategy);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting || !selectedPaperId || !questionText.trim()) return;

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setSubmitting(true);
    setError(null);
    setJudgeResult(null);
    setJudgeError(null);

    try {
      const resp = await apiClient.askQuestion(
        {
          question_text: questionText.trim(),
          paper_id: selectedPaperId,
          question_id: selectedQuestionId,
          chunking_strategy: chunkingStrategy,
          retrieval_method: retrievalMethod,
          embedding_model: embeddingModel,
          top_k: topK,
          max_context_tokens: 1800,
          generation_mode: generationMode,
          temperature: 0.0,
        },
        ctrl.signal
      );
      setResult(resp);
      setExpandedChunks({});
    } catch (err) {
      if (err instanceof ApiError && err.isAborted) return;
      setError(err instanceof Error ? err.message : "Failed to run RAG pipeline.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleExplicitFaithfulness = async () => {
    if (!result || judging || result.retrieved_chunks.length === 0) return;
    setJudging(true);
    setJudgeError(null);
    try {
      const res = await apiClient.evaluateFaithfulness({
        question_id: result.question_id || "custom_user_question",
        paper_id: result.paper_id,
        question_text: result.question_text,
        generated_answer: result.generated_answer,
        retrieved_passages: result.retrieved_chunks.map((c) => ({
          chunk_id: c.chunk_id,
          paper_id: c.paper_id,
          section_title: c.section_title,
          content: c.content,
          rank: c.rank,
          score: c.score,
        })),
        retrieval_config: {
          chunking_strategy: result.chunking_strategy,
          retrieval_method: result.retrieval_method,
          embedding_model: result.embedding_model,
          top_k: result.top_k,
        },
        judge_provider: judgeProvider,
      });
      setJudgeResult(res);
    } catch (err) {
      setJudgeError(err instanceof Error ? err.message : "Faithfulness audit failed.");
    } finally {
      setJudging(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="border-b border-[#DCE1D8] pb-4">
        <h1 className="font-serif text-2xl font-bold tracking-tight text-[#283B35]">
          Ask Research AI
        </h1>
        <p className="mt-1 text-sm text-[#748079]">
          Select a paper and ask a benchmark or custom question using Offline Extractive or Gemini generation.
        </p>
      </div>

      {/* Two-Column Academic Research Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Paper, Question & Retrieval Controls */}
        <form
          onSubmit={handleSubmit}
          className="space-y-4 rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)] lg:col-span-5"
        >
          <h2 className="font-serif text-base font-bold text-[#283B35]">
            1. Paper &amp; Question Selection
          </h2>

          <div>
            <label htmlFor="paper-search" className="block text-xs font-medium text-[#283B35]">
              Filter Papers
            </label>
            <input
              id="paper-search"
              type="text"
              value={paperSearch}
              onChange={(e) => setPaperSearch(e.target.value)}
              placeholder="Search title or arXiv ID..."
              className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 px-3 py-2 text-sm text-[#283B35] focus:border-[#287963] focus:bg-[#FFFEFA] focus:outline-none focus:ring-2 focus:ring-[#287963]/20"
            />
          </div>

          <div>
            <label htmlFor="paper-select" className="block text-xs font-medium text-[#283B35]">
              Selected Paper
            </label>
            <select
              id="paper-select"
              value={selectedPaperId}
              onChange={(e) => {
                setSelectedPaperId(e.target.value);
                setSelectedQuestionId(null);
              }}
              className="mt-1 w-full min-w-0 truncate rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-2 text-sm text-[#283B35] focus:border-[#287963] focus:outline-none focus:ring-2 focus:ring-[#287963]/20"
            >
              {papers.map((p) => (
                <option key={p.paper_id} value={p.paper_id}>
                  [{p.paper_id}] {p.title}
                </option>
              ))}
            </select>
          </div>

          {paperQuestions.length > 0 && (
            <div>
              <div className="text-xs font-medium text-[#283B35]">
                Benchmark Questions ({paperQuestions.length})
              </div>
              <div className="mt-1.5 flex max-h-36 flex-col gap-1.5 overflow-y-auto pr-1">
                {paperQuestions.map((q) => (
                  <button
                    key={q.question_id}
                    type="button"
                    onClick={() => {
                      setSelectedQuestionId(q.question_id);
                      setQuestionText(q.question_text);
                    }}
                    className={`rounded-lg border px-2.5 py-1.5 text-left text-xs transition-colors ${
                      selectedQuestionId === q.question_id
                        ? "border-[#287963] bg-[#E6F1E9] text-[#283B35]"
                        : "border-[#DCE1D8] bg-[#F4F3ED]/60 text-[#283B35] hover:bg-[#E6F1E9]/50"
                    }`}
                  >
                    {q.question_text}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div>
            <div className="flex items-center justify-between">
              <label htmlFor="qa-question-input" className="block text-xs font-medium text-[#283B35]">
                Scientific Question
              </label>
              {selectedQuestionId && (
                <button
                  type="button"
                  onClick={() => setSelectedQuestionId(null)}
                  className="text-[11px] font-medium text-[#287963] hover:underline"
                >
                  Use custom question
                </button>
              )}
            </div>
            <textarea
              id="qa-question-input"
              rows={3}
              required
              value={questionText}
              onChange={(e) => setQuestionText(e.target.value)}
              placeholder="Select a benchmark question above or type your own..."
              className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-2 text-sm text-[#283B35] focus:border-[#287963] focus:outline-none focus:ring-2 focus:ring-[#287963]/20"
            />
          </div>

          <h2 className="border-t border-[#DCE1D8] pt-3 font-serif text-base font-bold text-[#283B35]">
            2. Retrieval &amp; Generator Controls
          </h2>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="chunking-select" className="block text-xs font-medium text-[#283B35]">
                Chunking
              </label>
              <select
                id="chunking-select"
                value={chunkingStrategy}
                onChange={(e) => setChunkingStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-sm text-[#283B35]"
              >
                <option value="fixed">Fixed-size</option>
                <option value="section_aware">Section-aware</option>
                <option value="semantic">Semantic</option>
              </select>
            </div>

            <div>
              <label htmlFor="retrieval-select" className="block text-xs font-medium text-[#283B35]">
                Retrieval
              </label>
              <select
                id="retrieval-select"
                value={retrievalMethod}
                onChange={(e) => setRetrievalMethod(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-sm text-[#283B35]"
              >
                <option value="hybrid">Hybrid RRF</option>
                <option value="bm25">BM25</option>
                <option value="dense">Dense FAISS</option>
              </select>
            </div>

            <div>
              <label htmlFor="embedding-select" className="block text-xs font-medium text-[#283B35]">
                Embedding
              </label>
              <select
                id="embedding-select"
                value={embeddingModel}
                onChange={(e) => setEmbeddingModel(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-sm text-[#283B35]"
              >
                <option value="all-MiniLM-L6-v2">MiniLM-L6-v2</option>
                <option value="BAAI/bge-small-en-v1.5">BGE-small-en-v1.5 (Section-aware)</option>
              </select>
            </div>

            <div>
              <label htmlFor="topk-select" className="block text-xs font-medium text-[#283B35]">
                Top-K
              </label>
              <select
                id="topk-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-sm text-[#283B35]"
              >
                <option value={1}>1</option>
                <option value={3}>3</option>
                <option value={5}>5</option>
                <option value={10}>10</option>
              </select>
            </div>
          </div>

          {invalidComboSelected && (
            <div className="flex items-start gap-2 rounded-lg border border-[#D8C79B] bg-[#FAF6E8] p-2.5 text-xs text-[#4E3B16]">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#9A7120]" />
              <span>
                <strong>Unsupported combination:</strong>{" "}
                <code className="font-mono">{embeddingModel}</code> supports{" "}
                <code className="font-mono">{allowedChunkingForEmbedding.join(", ")}</code> only.
              </span>
            </div>
          )}

          <div>
            <label className="block text-xs font-medium text-[#283B35]">Generator</label>
            <div className="mt-1.5 grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setGenerationMode("extractive")}
                className={`rounded-lg border px-3 py-2 text-left text-xs font-medium transition-colors ${
                  generationMode === "extractive"
                    ? "border-[#287963] bg-[#E6F1E9] text-[#283B35]"
                    : "border-[#DCE1D8] bg-[#FFFEFA] text-[#748079] hover:bg-[#F4F3ED]"
                }`}
              >
                <div className="font-semibold text-[#283B35]">Offline Extractive</div>
                <div className="text-[10px] font-normal text-[#748079]">Local · No API quota</div>
              </button>
              <button
                type="button"
                onClick={() => setGenerationMode("gemini")}
                className={`rounded-lg border px-3 py-2 text-left text-xs font-medium transition-colors ${
                  generationMode === "gemini"
                    ? "border-[#287963] bg-[#E6F1E9] text-[#283B35]"
                    : "border-[#DCE1D8] bg-[#FFFEFA] text-[#748079] hover:bg-[#F4F3ED]"
                }`}
              >
                <div className="font-semibold text-[#283B35]">Gemini 3.5 Flash Lite</div>
                <div className="text-[10px] font-normal text-[#748079]">1 API call</div>
              </button>
            </div>
          </div>

          <div className="flex items-center gap-2 pt-1">
            <button
              type="submit"
              disabled={submitting || !selectedPaperId || !questionText.trim()}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-[#287963] px-4 py-2.5 text-sm font-semibold text-[#FFFEFA] transition-colors hover:bg-[#1F614F] focus:outline-none focus:ring-2 focus:ring-[#287963] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Send className="h-4 w-4" />
              {submitting ? "Generating Answer..." : "Run RAG Pipeline"}
            </button>
            {submitting && (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-2.5 text-xs font-medium text-[#283B35] hover:bg-[#F4F3ED]"
              >
                <XCircle className="h-4 w-4" />
                Cancel
              </button>
            )}
          </div>
        </form>

        {/* Right Academic Workspace Output */}
        <div className="space-y-4 lg:col-span-7">
          {error && <ErrorAlert title="RAG Execution Error" message={error} />}

          {!result && !submitting && !error && (
            <div className="flex h-full min-h-[340px] flex-col items-center justify-center rounded-xl border border-dashed border-[#DCE1D8] bg-[#FFFEFA] p-8 text-center">
              <BookOpenCheck className="mb-3 h-8 w-8 text-[#287963]" />
              <h3 className="font-serif text-base font-bold text-[#283B35]">
                Ready to Answer Scientific Questions
              </h3>
              <p className="mt-1 max-w-md text-xs leading-relaxed text-[#748079]">
                Choose a paper and question on the left, then run the pipeline to inspect the grounded answer, evidence citations, and reference scores.
              </p>
            </div>
          )}

          {result && (
            <div className="space-y-4">
              {/* Generated Answer Card */}
              <div className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="rounded-full border border-[#C5DACD] bg-[#E6F1E9] px-2.5 py-0.5 text-xs font-semibold text-[#287963]">
                    {result.generation_mode === "extractive_baseline" ? "Offline Extractive" : "Gemini 3.5 Flash Lite"}
                  </span>
                  <span className="text-xs text-[#748079]">
                    {result.has_ground_truth ? "Benchmark Question" : "Custom Question"}
                  </span>
                </div>

                {/* Academic Typography Answer Display */}
                <div className="mt-3 rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-4 font-serif text-[15px] leading-relaxed text-[#283B35]">
                  {result.generated_answer}
                </div>

                {result.is_abstention && (
                  <p className="mt-2.5 text-xs text-[#4E3B16]">
                    Abstention returned because top-{result.top_k} chunks lacked sufficient supporting evidence.
                  </p>
                )}

                {/* Clickable Inline Citations */}
                {result.evidence_citations.length > 0 && (
                  <div className="mt-3 flex flex-wrap items-center gap-2">
                    <span className="flex items-center gap-1 text-xs font-medium text-[#748079]">
                      <Quote className="h-3.5 w-3.5" /> Cited Evidence:
                    </span>
                    {result.evidence_citations.map((cit) => (
                      <button
                        key={cit.evidence_id + cit.chunk_id}
                        type="button"
                        onClick={() => {
                          setHighlightedChunkId(cit.chunk_id);
                          setExpandedChunks((prev) => ({ ...prev, [cit.chunk_id]: true }));
                        }}
                        className="rounded-md border border-[#C5DACD] bg-[#E6F1E9] px-2 py-0.5 font-mono text-xs font-semibold text-[#287963] hover:bg-[#D5E9DC]"
                      >
                        [{cit.evidence_id}] {cit.chunk_id}
                      </button>
                    ))}
                  </div>
                )}

                {/* Evaluation Scores (EM, F1, Precision, Recall) */}
                {result.answer_evaluation && result.answer_evaluation.evaluated && (
                  <div className="mt-4 rounded-lg border border-[#C5DACD] bg-[#E6F1E9]/60 p-3 text-xs">
                    <div className="mb-2 font-semibold text-[#283B35]">
                      Answer Evaluation Against Ground Truth
                    </div>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <div className="rounded border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5">
                        <div className="text-[10px] uppercase text-[#748079]">Exact Match</div>
                        <div className="font-semibold tabular-nums text-[#283B35]">
                          {result.answer_evaluation.exact_match?.toFixed(2)}
                        </div>
                      </div>
                      <div className="rounded border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5">
                        <div className="text-[10px] uppercase text-[#748079]">Token F1</div>
                        <div className="font-semibold tabular-nums text-[#287963]">
                          {result.answer_evaluation.f1?.toFixed(4)}
                        </div>
                      </div>
                      <div className="rounded border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5">
                        <div className="text-[10px] uppercase text-[#748079]">Precision</div>
                        <div className="font-semibold tabular-nums text-[#283B35]">
                          {result.answer_evaluation.precision?.toFixed(4)}
                        </div>
                      </div>
                      <div className="rounded border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5">
                        <div className="text-[10px] uppercase text-[#748079]">Recall</div>
                        <div className="font-semibold tabular-nums text-[#283B35]">
                          {result.answer_evaluation.recall?.toFixed(4)}
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Ranked Retrieved Evidence Chunks */}
              <div className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
                <h2 className="font-serif text-base font-bold text-[#283B35]">
                  Retrieved Evidence ({result.retrieved_chunks.length})
                </h2>
                <div className="mt-3 space-y-2">
                  {result.retrieved_chunks.map((ch) => {
                    const isOpen = !!expandedChunks[ch.chunk_id];
                    const isHighlighted = highlightedChunkId === ch.chunk_id;
                    return (
                      <div
                        key={ch.chunk_id}
                        className={`rounded-lg border transition-colors ${
                          isHighlighted
                            ? "border-[#287963] bg-[#E6F1E9]/60"
                            : "border-[#DCE1D8] bg-[#F4F3ED]/60"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedChunks((prev) => ({
                              ...prev,
                              [ch.chunk_id]: !prev[ch.chunk_id],
                            }))
                          }
                          className="flex w-full items-center justify-between gap-2 px-3.5 py-2.5 text-left text-xs"
                        >
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="rounded bg-[#283B35] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#FFFEFA]">
                              {ch.evidence_id || `#${ch.rank}`}
                            </span>
                            <span className="font-mono font-semibold text-[#283B35]">{ch.chunk_id}</span>
                            <span className="text-[#748079]">· {ch.section_title || "Section"}</span>
                            <span className="text-[#748079]">· {ch.score.toFixed(4)}</span>
                          </div>
                          {isOpen ? (
                            <ChevronUp className="h-4 w-4 shrink-0 text-[#748079]" />
                          ) : (
                            <ChevronDown className="h-4 w-4 shrink-0 text-[#748079]" />
                          )}
                        </button>
                        {isOpen && (
                          <div className="border-t border-[#DCE1D8] bg-[#FFFEFA] px-3.5 py-3 text-xs leading-relaxed text-[#283B35] whitespace-pre-wrap">
                            {ch.content}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Collapsed Latency, Token Usage & Advanced Diagnostics */}
              <CollapsiblePanel
                title="Latency, Token Usage & Advanced Diagnostics"
                subtitle={`${result.total_latency_ms} ms total · ~${result.context_token_count_estimate} ctx tokens · ${result.token_usage?.total_tokens ?? 0} API tokens`}
              >
                <div className="space-y-4">
                  <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-4">
                    <div className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-2.5">
                      <div className="flex items-center gap-1 text-[#748079]">
                        <Clock className="h-3 w-3" /> Retrieval
                      </div>
                      <div className="mt-0.5 font-semibold tabular-nums text-[#283B35]">
                        {result.retrieval_latency_ms} ms
                      </div>
                    </div>
                    <div className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-2.5">
                      <div className="flex items-center gap-1 text-[#748079]">
                        <Clock className="h-3 w-3" /> Generation
                      </div>
                      <div className="mt-0.5 font-semibold tabular-nums text-[#283B35]">
                        {result.generation_latency_ms} ms
                      </div>
                    </div>
                    <div className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-2.5">
                      <div className="flex items-center gap-1 text-[#748079]">
                        <Cpu className="h-3 w-3" /> Context Size
                      </div>
                      <div className="mt-0.5 font-semibold tabular-nums text-[#283B35]">
                        ~{result.context_token_count_estimate} tok
                      </div>
                    </div>
                    <div className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-2.5">
                      <div className="text-[#748079]">API Tokens</div>
                      <div className="mt-0.5 font-semibold tabular-nums text-[#283B35]">
                        {result.token_usage?.total_tokens ?? 0}
                      </div>
                    </div>
                  </div>

                  <div className="text-xs text-[#748079]">
                    Model: <code className="font-mono text-[#283B35]">{result.generator_model}</code>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#DCE1D8] pt-3">
                    <div className="flex items-center gap-2 text-xs">
                      <ShieldCheck className="h-4 w-4 text-[#287963]" />
                      <span className="font-medium text-[#283B35]">Optional Faithfulness Check:</span>
                      <select
                        aria-label="Faithfulness Judge Provider"
                        value={judgeProvider}
                        onChange={(e) => setJudgeProvider(e.target.value as "gemini" | "mock")}
                        className="rounded border border-[#DCE1D8] bg-[#FFFEFA] px-2 py-1 text-xs text-[#283B35]"
                      >
                        <option value="mock">Mock Judge (Offline)</option>
                        <option value="gemini">Gemini Judge (1 API call)</option>
                      </select>
                    </div>
                    <button
                      type="button"
                      disabled={judging}
                      onClick={handleExplicitFaithfulness}
                      className="rounded-lg border border-[#C5DACD] bg-[#E6F1E9] px-3 py-1.5 text-xs font-semibold text-[#287963] hover:bg-[#D5E9DC] disabled:opacity-50"
                    >
                      {judging ? "Evaluating..." : "Evaluate Faithfulness"}
                    </button>
                  </div>

                  {judgeError && <ErrorAlert message={judgeError} />}

                  {judgeResult && (
                    <div className="rounded-lg border border-[#C5DACD] bg-[#E6F1E9]/60 p-3 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-[#283B35]">
                          Verdict: {judgeResult.faithfulness_verdict} ({judgeResult.faithfulness_score}) · Relevance: {judgeResult.relevance_score}
                        </span>
                        <span className="font-mono text-[11px] text-[#287963]">
                          {judgeResult.judge_provider}
                        </span>
                      </div>
                      <p className="mt-1.5 text-[#283B35]">{judgeResult.brief_justification}</p>
                    </div>
                  )}
                </div>
              </CollapsiblePanel>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
