import { ChevronRight, Clock, Search } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient, ApiError } from "../api/client";
import { InfoTooltip } from "../components/InfoTooltip";
import { CollapsiblePanel, ErrorAlert, SkeletonGrid } from "../components/StatePanels";
import type {
  BenchmarkQuestionItem,
  PaperSummary,
  RetrieveEvidenceResponse,
} from "../types/api";
import { formatChunking, formatRetrieval } from "../utils/formatters";

const CUSTOM_QUESTION_VALUE = "__custom__";

export function RetrievalAnalysisPage() {
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [selectedPaperId, setSelectedPaperId] = useState("");
  const [paperQuestions, setPaperQuestions] = useState<BenchmarkQuestionItem[]>([]);
  const [loadingQuestions, setLoadingQuestions] = useState(false);
  const [selectedQuestionKey, setSelectedQuestionKey] = useState<string>(CUSTOM_QUESTION_VALUE);
  const [query, setQuery] = useState("");

  const [chunkingStrategy, setChunkingStrategy] = useState("section_aware");
  const [retrievalMethod, setRetrievalMethod] = useState("hybrid");
  const [embeddingModel, setEmbeddingModel] = useState("all-MiniLM-L6-v2");
  const [topK, setTopK] = useState(5);

  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searchResult, setSearchResult] = useState<RetrieveEvidenceResponse | null>(null);

  const [benchmarks, setBenchmarks] = useState<Record<string, unknown> | null>(null);
  const [comparisons, setComparisons] = useState<{
    cohort_summary: Record<string, number>;
    dense_retrieval_bugfix_impact: {
      available: boolean;
      root_cause_summary?: string;
      configs: Array<{
        config_id: string;
        retrieval_method: string;
        full_606_before: { tier2_recall_at_k: number; tier2_hit_at_k: number; tier2_mrr: number };
        full_606_after: { tier2_recall_at_k: number; tier2_hit_at_k: number; tier2_mrr: number };
        full_606_delta: { tier2_recall_at_k: number; tier2_hit_at_k: number; tier2_mrr: number };
      }>;
    };
  } | null>(null);
  const [loadingSaved, setLoadingSaved] = useState(true);
  const [savedError, setSavedError] = useState<string | null>(null);

  const loadSaved = useCallback(() => {
    const ctrl = new AbortController();
    setLoadingSaved(true);
    setSavedError(null);
    Promise.all([
      apiClient.getPapers({ page: 1, pageSize: 25 }, ctrl.signal),
      apiClient.getRetrievalBenchmarks(ctrl.signal),
      apiClient.getRetrievalComparisons(ctrl.signal),
    ])
      .then(([pRes, bRes, cRes]) => {
        setPapers(pRes.items);
        if (pRes.items.length > 0) setSelectedPaperId(pRes.items[0].paper_id);
        setBenchmarks(bRes.frozen_step4_1_matrix);
        setComparisons(cRes);
        setLoadingSaved(false);
      })
      .catch((err) => {
        if (!err?.isAborted) {
          setSavedError(err?.message || "Failed to load saved retrieval benchmarks.");
          setLoadingSaved(false);
        }
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => loadSaved(), [loadSaved]);

  // Fetch actual benchmark questions whenever the selected paper changes; clear stale state immediately.
  useEffect(() => {
    if (!selectedPaperId) {
      setPaperQuestions([]);
      setSelectedQuestionKey(CUSTOM_QUESTION_VALUE);
      setQuery("");
      setSearchResult(null);
      setSearchError(null);
      return;
    }

    const ctrl = new AbortController();
    setPaperQuestions([]);
    setSelectedQuestionKey(CUSTOM_QUESTION_VALUE);
    setQuery("");
    setSearchResult(null);
    setSearchError(null);
    setLoadingQuestions(true);

    apiClient
      .getPaperQuestions(selectedPaperId, ctrl.signal)
      .then((res) => {
        setPaperQuestions(res.questions);
        if (res.questions.length > 0) {
          setSelectedQuestionKey(res.questions[0].question_id);
          setQuery(res.questions[0].question_text);
        } else {
          setSelectedQuestionKey(CUSTOM_QUESTION_VALUE);
          setQuery("");
        }
        setLoadingQuestions(false);
      })
      .catch((err) => {
        if (!err?.isAborted) {
          setPaperQuestions([]);
          setSelectedQuestionKey(CUSTOM_QUESTION_VALUE);
          setLoadingQuestions(false);
        }
      });

    return () => ctrl.abort();
  }, [selectedPaperId]);

  const handlePaperChange = (newPaperId: string) => {
    // Clear stale questions & results synchronously before effect runs
    setPaperQuestions([]);
    setSelectedQuestionKey(CUSTOM_QUESTION_VALUE);
    setQuery("");
    setSearchResult(null);
    setSearchError(null);
    setSelectedPaperId(newPaperId);
  };

  const handleQuestionSelect = (value: string) => {
    setSelectedQuestionKey(value);
    if (value === CUSTOM_QUESTION_VALUE) {
      setQuery("");
      return;
    }
    const found = paperQuestions.find((q) => q.question_id === value);
    if (found) {
      setQuery(found.question_text);
    }
  };

  const handleRetrieve = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPaperId || !query.trim() || searching) return;
    setSearching(true);
    setSearchError(null);
    try {
      const res = await apiClient.retrieveOnly({
        query: query.trim(),
        paper_id: selectedPaperId,
        chunking_strategy: chunkingStrategy,
        retrieval_method: retrievalMethod,
        embedding_model: embeddingModel,
        top_k: topK,
      });
      setSearchResult(res);
    } catch (err) {
      if (err instanceof ApiError && err.isAborted) return;
      setSearchError(err instanceof Error ? err.message : "Retrieval search failed.");
    } finally {
      setSearching(false);
    }
  };

  const frozenConfigs = (benchmarks?.configurations ?? {}) as Record<
    string,
    {
      strategy: string;
      retrieval_method: string;
      evaluated_questions_count: number;
      tier2_broad_evidence_matches: {
        mean_recall_at_5: number;
        hit_rate_at_5: number;
        mrr: number;
      };
      tier1_strict_exact_matches: {
        mean_recall_at_5: number;
      };
    }
  >;
  const matrixRows = Object.entries(frozenConfigs).map(([name, cfg]) => ({
    label: cfg.strategy && cfg.retrieval_method
      ? `${formatChunking(cfg.strategy)} · ${formatRetrieval(cfg.retrieval_method)}`
      : name,
    broad_recall_at_5: Number((cfg.tier2_broad_evidence_matches.mean_recall_at_5 * 100).toFixed(2)),
    strict_recall_at_5: Number((cfg.tier1_strict_exact_matches.mean_recall_at_5 * 100).toFixed(2)),
    mrr: Number((cfg.tier2_broad_evidence_matches.mrr * 100).toFixed(2)),
  }));

  const bugfixChartData =
    comparisons?.dense_retrieval_bugfix_impact.configs
      .filter((c) => c.retrieval_method === "dense" || c.retrieval_method === "hybrid")
      .map((c) => ({
        config: c.config_id
          .replace("ofat_", "")
          .replace("_all_MiniLM_L6_v2", "")
          .replace("BAAI_bge_small_en_v1.5", "bge")
          .replace("section_aware_", "sec_"),
        beforeRecall: Number((c.full_606_before.tier2_recall_at_k * 100).toFixed(2)),
        afterRecall: Number((c.full_606_after.tier2_recall_at_k * 100).toFixed(2)),
      })) ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3 border-b border-[#DCE1D8] pb-4">
        <div>
          <h1 className="font-serif text-2xl font-bold tracking-tight text-[#283B35]">
            Retrieval Analysis
          </h1>
          <p className="mt-1 text-sm text-[#748079]">
            Inspect ranked passages for benchmark or custom questions and compare full-corpus retrieval accuracy.
          </p>
        </div>
        <span className="rounded-full border border-[#C5DACD] bg-[#E6F1E9] px-3 py-1 text-xs font-medium text-[#287963]">
          Retrieval-only · Zero Gemini API calls
        </span>
      </div>

      {/* Interactive Retrieval Panel */}
      <section className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
        <h2 className="font-serif text-base font-bold text-[#283B35]">
          Interactive Evidence Retrieval
        </h2>
        <form onSubmit={handleRetrieve} className="mt-3 space-y-3">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <div>
              <label htmlFor="ret-paper" className="block text-xs font-medium text-[#283B35]">
                Paper
              </label>
              <select
                id="ret-paper"
                value={selectedPaperId}
                onChange={(e) => handlePaperChange(e.target.value)}
                className="mt-1 w-full min-w-0 truncate rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-xs text-[#283B35]"
              >
                {papers.map((p) => (
                  <option key={p.paper_id} value={p.paper_id}>
                    [{p.paper_id}] {p.title}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="ret-question" className="block text-xs font-medium text-[#283B35]">
                Benchmark Question {loadingQuestions ? "(loading...)" : `(${paperQuestions.length})`}
              </label>
              <select
                id="ret-question"
                aria-label="Benchmark Question"
                value={selectedQuestionKey}
                onChange={(e) => handleQuestionSelect(e.target.value)}
                className="mt-1 w-full min-w-0 truncate rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-xs text-[#283B35]"
              >
                {paperQuestions.map((q) => (
                  <option key={q.question_id} value={q.question_id}>
                    [{q.question_type}] {q.question_text}
                  </option>
                ))}
                <option value={CUSTOM_QUESTION_VALUE}>Custom question...</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <div>
              <label htmlFor="ret-chunker" className="block text-xs font-medium text-[#283B35]">
                Chunking
              </label>
              <select
                id="ret-chunker"
                value={chunkingStrategy}
                onChange={(e) => setChunkingStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-xs text-[#283B35]"
              >
                <option value="section_aware">Section-aware</option>
                <option value="fixed">Fixed-size</option>
                <option value="semantic">Semantic</option>
              </select>
            </div>
            <div>
              <label htmlFor="ret-method" className="block text-xs font-medium text-[#283B35]">
                Retrieval
              </label>
              <select
                id="ret-method"
                value={retrievalMethod}
                onChange={(e) => setRetrievalMethod(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-xs text-[#283B35]"
              >
                <option value="hybrid">Hybrid RRF</option>
                <option value="bm25">BM25</option>
                <option value="dense">Dense FAISS</option>
              </select>
            </div>
            <div>
              <label htmlFor="ret-emb" className="block text-xs font-medium text-[#283B35]">
                Embedding
              </label>
              <select
                id="ret-emb"
                value={embeddingModel}
                onChange={(e) => setEmbeddingModel(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-xs text-[#283B35]"
              >
                <option value="all-MiniLM-L6-v2">MiniLM-L6-v2</option>
                <option value="BAAI/bge-small-en-v1.5">BGE-small-en-v1.5</option>
              </select>
            </div>
            <div>
              <label htmlFor="ret-k" className="block text-xs font-medium text-[#283B35]">
                Top-K
              </label>
              <select
                id="ret-k"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-2 text-xs text-[#283B35]"
              >
                <option value={1}>1</option>
                <option value={3}>3</option>
                <option value={5}>5</option>
                <option value={10}>10</option>
              </select>
            </div>
          </div>

          <div className="flex flex-col gap-3 sm:flex-row">
            <input
              type="text"
              aria-label="Retrieval query"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setSelectedQuestionKey(CUSTOM_QUESTION_VALUE);
              }}
              placeholder="Select a benchmark question above or enter a custom retrieval query..."
              className="flex-1 rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 px-3 py-2 text-sm text-[#283B35] focus:border-[#287963] focus:bg-[#FFFEFA] focus:outline-none"
            />
            <button
              type="submit"
              disabled={searching || !selectedPaperId || !query.trim()}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-[#287963] px-4 py-2 text-xs font-semibold text-[#FFFEFA] hover:bg-[#1F614F] disabled:opacity-50"
            >
              <Search className="h-3.5 w-3.5" />
              {searching ? "Retrieving..." : "Retrieve Evidence"}
            </button>
          </div>
        </form>

        {searchError && (
          <div className="mt-3">
            <ErrorAlert message={searchError} />
          </div>
        )}

        {/* Expandable Ranked Evidence Sections */}
        {searchResult && (
          <div className="mt-4 space-y-2 border-t border-[#DCE1D8] pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-[#283B35]">
                Ranked Evidence ({searchResult.candidates_count} chunks ·{" "}
                {formatChunking(searchResult.chunking_strategy)} ·{" "}
                {formatRetrieval(searchResult.retrieval_method)})
              </span>
              <span className="inline-flex items-center gap-1 rounded border border-[#DCE1D8] bg-[#F4F3ED] px-2 py-0.5 font-mono text-[#283B35]">
                <Clock className="h-3 w-3 text-[#287963]" /> {searchResult.retrieval_latency_ms} ms
              </span>
            </div>
            {searchResult.candidates.map((c, idx) => (
              <details
                key={c.chunk_id}
                open={idx === 0}
                className="group rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 text-xs"
              >
                <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3.5 py-2.5 text-left select-none">
                  <div className="flex flex-wrap items-center gap-2 font-semibold text-[#283B35]">
                    <span className="rounded bg-[#283B35] px-1.5 py-0.5 font-mono text-[10px] text-[#FFFEFA]">
                      Rank #{c.rank}
                    </span>
                    <code className="font-mono text-[#287963]">{c.chunk_id}</code>
                    <span className="font-normal text-[#748079]">· {c.section_title || "Section"}</span>
                    <span className="font-mono font-normal text-[#748079]">· {c.score.toFixed(4)}</span>
                  </div>
                  <ChevronRight className="h-4 w-4 shrink-0 text-[#748079] transition-transform group-open:rotate-90" />
                </summary>
                <div className="border-t border-[#DCE1D8] bg-[#FFFEFA] px-3.5 py-3 leading-relaxed text-[#283B35] whitespace-pre-wrap">
                  {c.content}
                </div>
              </details>
            ))}
          </div>
        )}
      </section>

      {loadingSaved ? (
        <SkeletonGrid count={2} />
      ) : savedError ? (
        <ErrorAlert message={savedError} onRetry={loadSaved} />
      ) : (
        <div className="space-y-4">
          <section className="min-w-0 rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
            <div className="flex items-center gap-1">
              <h2 className="font-serif text-base font-bold text-[#283B35]">
                Full-Corpus 606q Retrieval Benchmarks
              </h2>
              <InfoTooltip
                label="Recall@K & MRR"
                explanation="Recall@K measures the fraction of gold evidence chunks retrieved in top K; MRR measures reciprocal rank of the first relevant chunk."
              />
            </div>
            <p className="mt-0.5 text-xs text-[#748079]">
              Strict exact alignment vs. broad overlap matching across all benchmark strategies
            </p>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={matrixRows} margin={{ top: 4, right: 8, left: -10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#DCE1D8" />
                  <XAxis dataKey="label" interval={0} tick={{ fontSize: 10, fill: "#283B35" }} angle={-20} textAnchor="end" height={68} />
                  <YAxis tick={{ fontSize: 11, fill: "#748079" }} unit="%" />
                  <Tooltip />
                  <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 11 }} />
                  <Bar isAnimationActive={false} dataKey="broad_recall_at_5" name="Broad Recall@5" fill="#287963" radius={[3, 3, 0, 0]} />
                  <Bar isAnimationActive={false} dataKey="strict_recall_at_5" name="Strict Recall@5" fill="#3D5A80" radius={[3, 3, 0, 0]} />
                  <Bar isAnimationActive={false} dataKey="mrr" name="Broad MRR" fill="#A97142" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <CollapsiblePanel
            title="Technical Diagnostics: Dense Retrieval Fix & Cohort Definitions"
            subtitle="Expand to inspect pre/post IDSelectorArray fix results and Common-484 vs. strategy-specific cohort sizes"
          >
            <div className="space-y-4">
              <p className="text-xs leading-relaxed text-[#748079]">
                <strong className="text-[#283B35]">Cohort Definitions:</strong> Common Single-Chunk Broad Cohort includes <strong className="text-[#283B35]">484 questions</strong> matched consistently across all three chunkers; strategy-specific eligible counts are <strong className="text-[#283B35]">554 (Fixed-size)</strong>, <strong className="text-[#283B35]">553 (Section-aware)</strong>, and <strong className="text-[#283B35]">484 (Semantic)</strong>.
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={bugfixChartData} margin={{ top: 4, right: 8, left: -10, bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#DCE1D8" />
                    <XAxis dataKey="config" interval={0} tick={{ fontSize: 10, fill: "#283B35" }} angle={-20} textAnchor="end" height={60} />
                    <YAxis tick={{ fontSize: 11, fill: "#748079" }} unit="%" />
                    <Tooltip />
                    <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 11 }} />
                    <Bar isAnimationActive={false} dataKey="beforeRecall" name="Pre-Fix Recall@K (%)" fill="#B8C4BC" radius={[3, 3, 0, 0]} />
                    <Bar isAnimationActive={false} dataKey="afterRecall" name="Post-Fix Recall@K (%)" fill="#287963" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </CollapsiblePanel>
        </div>
      )}
    </div>
  );
}
