import { Award, CheckSquare, ChevronLeft, ChevronRight, History } from "lucide-react";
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
import { apiClient } from "../api/client";
import { MetricCard } from "../components/MetricCard";
import {
  CollapsiblePanel,
  EmptyState,
  ErrorAlert,
  SkeletonGrid,
} from "../components/StatePanels";
import type { ExperimentListItem, ExperimentResultsPageResponse } from "../types/api";
import { formatConfigLabel, formatExperimentIdLabel } from "../utils/formatters";

export function AnswerEvaluationPage() {
  const [benchmarks, setBenchmarks] = useState<{
    step4_2_answer_benchmark_matrix: {
      benchmarks?: {
        human_inter_annotator_agreement?: {
          overall?: { mean_em: number; mean_f1: number; mean_precision: number; mean_recall: number };
        };
      };
    };
    historical_progression: Record<string, Record<string, unknown>>;
    ofat_answer_evaluation_by_config: Array<{
      config_id: string;
      experiment_id: string;
      chunking_strategy: string;
      retrieval_method: string;
      embedding_model: string;
      top_k: number;
      answer_evaluation: {
        mean_em: number;
        mean_f1: number;
        mean_precision: number;
        mean_recall: number;
      };
    }>;
  } | null>(null);
  const [experiments, setExperiments] = useState<ExperimentListItem[]>([]);
  const [selectedExpId, setSelectedExpId] = useState("");
  const [questionTypeFilter, setQuestionTypeFilter] = useState("");
  const [page, setPage] = useState(1);
  const [resultsPage, setResultsPage] = useState<ExperimentResultsPageResponse | null>(null);

  const [scorePred, setScorePred] = useState("Cannot be answered from the provided context.");
  const [scoreQid, setScoreQid] = useState("");
  const [scoring, setScoring] = useState(false);
  const [scoreError, setScoreError] = useState<string | null>(null);
  const [scoreRes, setScoreRes] = useState<{
    has_ground_truth: boolean;
    evaluation_source: string;
    exact_match: number | null;
    f1: number | null;
    precision?: number | null;
    recall?: number | null;
    message: string;
  } | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadInitial = useCallback(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    Promise.all([apiClient.getAnswerBenchmarks(ctrl.signal), apiClient.getExperiments(ctrl.signal)])
      .then(([b, e]) => {
        setBenchmarks(b);
        setExperiments(e.experiments);
        if (e.experiments.length > 0) {
          setSelectedExpId(e.experiments[0].experiment_id);
        }
        setLoading(false);
      })
      .catch((err) => {
        if (!err?.isAborted) {
          setError(err?.message || "Failed to load answer evaluation benchmarks.");
          setLoading(false);
        }
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => loadInitial(), [loadInitial]);

  useEffect(() => {
    if (!selectedExpId) return;
    const ctrl = new AbortController();
    apiClient
      .getExperimentResults(
        selectedExpId,
        { page, pageSize: 10, questionType: questionTypeFilter || undefined },
        ctrl.signal
      )
      .then((res) => setResultsPage(res))
      .catch(() => {});
    return () => ctrl.abort();
  }, [selectedExpId, page, questionTypeFilter]);

  const handleScoreCheck = async (e: React.FormEvent) => {
    e.preventDefault();
    if (scoring) return;
    setScoring(true);
    setScoreError(null);
    try {
      const res = await apiClient.scoreAnswer({
        predicted_answer: scorePred,
        question_id: scoreQid.trim() || null,
      });
      setScoreRes(res);
    } catch (err) {
      setScoreError(err instanceof Error ? err.message : "Failed to compute answer score.");
    } finally {
      setScoring(false);
    }
  };

  if (loading) return <SkeletonGrid count={4} />;
  if (error || !benchmarks) {
    return <ErrorAlert message={error || "Answer evaluation unavailable."} onRetry={loadInitial} />;
  }

  const bestCfg = [...benchmarks.ofat_answer_evaluation_by_config].sort(
    (a, b) => b.answer_evaluation.mean_f1 - a.answer_evaluation.mean_f1
  )[0];
  const humanRef =
    benchmarks.step4_2_answer_benchmark_matrix?.benchmarks?.human_inter_annotator_agreement?.overall;

  const chartData = benchmarks.ofat_answer_evaluation_by_config.map((c) => ({
    name: `${c.chunking_strategy === "section_aware" ? "Sec" : c.chunking_strategy === "fixed" ? "Fix" : "Sem"}·${c.retrieval_method.toUpperCase()}·K${c.top_k}${c.embedding_model.includes("bge") ? "·BGE" : ""}`,
    em: Number((c.answer_evaluation.mean_em * 100).toFixed(2)),
    f1: Number((c.answer_evaluation.mean_f1 * 100).toFixed(2)),
    precision: Number((c.answer_evaluation.mean_precision * 100).toFixed(2)),
    recall: Number((c.answer_evaluation.mean_recall * 100).toFixed(2)),
  }));

  const histEntries = Object.entries(benchmarks.historical_progression || {});

  return (
    <div className="space-y-6">
      <div className="border-b border-[#DCE1D8] pb-4">
        <h1 className="font-serif text-2xl font-bold tracking-tight text-[#283B35]">
          Answer Evaluation
        </h1>
        <p className="mt-1 text-sm text-[#748079]">
          Normalized Exact Match and Token F1 scores measured against multi-annotator QASPER human references.
        </p>
      </div>

      {/* Primary EM & F1 Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Peak Pilot Exact Match"
          value={bestCfg ? `${(bestCfg.answer_evaluation.mean_em * 100).toFixed(1)}%` : "N/A"}
          subtitle={bestCfg ? formatConfigLabel(bestCfg) : undefined}
          icon={<Award className="h-4 w-4" />}
        />
        <MetricCard
          label="Peak Pilot Token F1"
          value={bestCfg ? `${(bestCfg.answer_evaluation.mean_f1 * 100).toFixed(2)}%` : "N/A"}
          subtitle={
            bestCfg
              ? `Precision ${(bestCfg.answer_evaluation.mean_precision * 100).toFixed(1)}% · Recall ${(bestCfg.answer_evaluation.mean_recall * 100).toFixed(1)}%`
              : undefined
          }
          icon={<CheckSquare className="h-4 w-4" />}
          highlight
        />
        <MetricCard
          label="Human Reference EM (606q)"
          value={humanRef ? `${(humanRef.mean_em * 100).toFixed(2)}%` : "N/A"}
          subtitle="Multi-annotator reference (N=446)"
        />
        <MetricCard
          label="Human Reference F1 (606q)"
          value={humanRef ? `${(humanRef.mean_f1 * 100).toFixed(2)}%` : "N/A"}
          subtitle="Annotator agreement benchmark"
        />
      </div>

      {/* Short Explanation of Exact Match */}
      <p className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] px-4 py-3 text-xs leading-relaxed text-[#748079]">
        <strong className="text-[#283B35]">About Exact Match:</strong> Exact Match requires 100% character-for-character equality after normalization. Valid scientific paraphrases or helpful extra details often score 0.0 EM even when Token F1 and Recall are high.
      </p>

      {/* Answer Quality Comparison Chart */}
      <section className="min-w-0 rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
        <h2 className="font-serif text-base font-bold text-[#283B35]">
          Answer Quality Across Pilot Configurations (20q Cohort)
        </h2>
        <p className="mt-0.5 text-xs text-[#748079]">
          Normalized Exact Match, Token F1, Precision, and Recall (%)
        </p>
        <div className="mt-4 h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 6, right: 8, left: -10, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#DCE1D8" />
              <XAxis
                dataKey="name"
                interval={0}
                tick={{ fontSize: 10, fill: "#748079" }}
                angle={-22}
                textAnchor="end"
                height={68}
              />
              <YAxis tick={{ fontSize: 11, fill: "#748079" }} unit="%" />
              <Tooltip />
              <Legend verticalAlign="top" height={34} wrapperStyle={{ fontSize: 11 }} />
              <Bar isAnimationActive={false} dataKey="em" name="Exact Match (%)" fill="#A97142" radius={[3, 3, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="f1" name="Token F1 (%)" fill="#287963" radius={[3, 3, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="precision" name="Precision (%)" fill="#6C8B82" radius={[3, 3, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="recall" name="Recall (%)" fill="#3D5A80" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Per-Question Answer Comparisons */}
      <section className="min-w-0 rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="font-serif text-base font-bold text-[#283B35]">
              Individual Answer Comparisons (20q Pilot)
            </h2>
            <p className="text-xs text-[#748079]">
              Generated answers alongside QASPER human reference answers
            </p>
          </div>
          <div className="flex min-w-0 w-full flex-wrap gap-2 sm:w-auto">
            <select
              aria-label="Select experiment"
              value={selectedExpId}
              onChange={(e) => {
                setSelectedExpId(e.target.value);
                setPage(1);
              }}
              className="min-w-0 w-full max-w-full truncate rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5 text-xs text-[#283B35] sm:w-auto sm:max-w-xs"
            >
              {experiments.map((ex) => (
                <option key={ex.experiment_id} value={ex.experiment_id}>
                  {formatExperimentIdLabel(ex.experiment_id)}
                </option>
              ))}
            </select>
            <select
              aria-label="Filter answer type"
              value={questionTypeFilter}
              onChange={(e) => {
                setQuestionTypeFilter(e.target.value);
                setPage(1);
              }}
              className="min-w-0 w-full max-w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5 text-xs text-[#283B35] sm:w-auto"
            >
              <option value="">All Question Types</option>
              <option value="extractive">Extractive</option>
              <option value="abstractive">Abstractive</option>
              <option value="yes_no">Yes / No</option>
              <option value="unanswerable">Unanswerable</option>
            </select>
          </div>
        </div>

        {!resultsPage || resultsPage.items.length === 0 ? (
          <div className="mt-4">
            <EmptyState
              title="No question records found"
              description="Select another configuration or clear the filter."
            />
          </div>
        ) : (
          <div className="mt-4 space-y-3">
            {resultsPage.items.map((row) => (
              <div
                key={row.result_id}
                className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-4 text-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] font-medium uppercase text-[#748079]">
                    {row.question_type || "unknown"} · Paper {row.paper_id}
                  </span>
                  <div className="flex items-center gap-3 font-semibold tabular-nums text-[#283B35]">
                    <span>EM: {row.exact_match.toFixed(2)}</span>
                    <span className="text-[#287963]">F1: {row.token_f1.toFixed(4)}</span>
                  </div>
                </div>
                <p className="mt-1.5 font-serif text-sm font-semibold text-[#283B35]">
                  {row.question_text}
                </p>
                <div className="mt-2.5 grid grid-cols-1 gap-2.5 md:grid-cols-2">
                  <div className="rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] p-3">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-[#287963]">
                      Generated Answer
                    </div>
                    <p className="mt-1 leading-relaxed text-[#283B35]">
                      {row.generated_answer || "(empty)"}
                    </p>
                  </div>
                  <div className="rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] p-3">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-[#3D5A80]">
                      Reference Answers ({row.reference_answers.length})
                    </div>
                    {row.reference_answers.length === 0 ? (
                      <p className="mt-1 text-[#748079]">Unanswerable (no reference span)</p>
                    ) : (
                      <ul className="mt-1 list-disc space-y-1 pl-4 leading-relaxed text-[#283B35]">
                        {row.reference_answers.map((ra, i) => (
                          <li key={i}>{ra}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              </div>
            ))}

            <div className="flex items-center justify-between pt-2 text-xs text-[#283B35]">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-1.5 font-medium hover:bg-[#E6F1E9] disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <span className="text-[#748079]">
                Page {page} of {resultsPage.total_pages}
              </span>
              <button
                type="button"
                disabled={page >= resultsPage.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-1.5 font-medium hover:bg-[#E6F1E9] disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Collapsed Advanced Evaluation Controls & Historical Progression */}
      <CollapsiblePanel
        title="Advanced Evaluation Controls & Historical Progression"
        subtitle="Test ad-hoc answer scoring against QASPER references or view historical baseline progression"
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <h3 className="font-serif text-sm font-bold text-[#283B35]">
              Reference-Based Answer Scorer
            </h3>
            <p className="mt-0.5 text-xs text-[#748079]">
              Supply a frozen QASPER Question ID to score a candidate answer, or leave blank to verify custom-question handling.
            </p>
            <form onSubmit={handleScoreCheck} className="mt-3 space-y-2.5">
              <input
                type="text"
                aria-label="Optional QASPER question_id"
                value={scoreQid}
                onChange={(e) => setScoreQid(e.target.value)}
                placeholder="Optional QASPER question_id..."
                className="w-full rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-2 font-mono text-xs text-[#283B35]"
              />
              <div className="flex gap-2">
                <input
                  type="text"
                  aria-label="Predicted answer"
                  value={scorePred}
                  onChange={(e) => setScorePred(e.target.value)}
                  placeholder="Predicted answer..."
                  className="flex-1 rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-2 text-xs text-[#283B35]"
                />
                <button
                  type="submit"
                  disabled={scoring}
                  className="shrink-0 rounded-lg bg-[#287963] px-4 py-2 text-xs font-semibold text-[#FFFEFA] hover:bg-[#1F614F] disabled:opacity-50"
                >
                  {scoring ? "Scoring..." : "Check Score"}
                </button>
              </div>
            </form>
            {scoreError && <div className="mt-2"><ErrorAlert message={scoreError} /></div>}
            {scoreRes && (
              <div className="mt-3 rounded-lg border border-[#DCE1D8] bg-[#E6F1E9]/50 p-3 text-xs text-[#283B35]">
                <div>
                  <strong>Source:</strong> {scoreRes.evaluation_source} ·{" "}
                  <strong>Ground Truth:</strong> {String(scoreRes.has_ground_truth)}
                  {scoreRes.has_ground_truth && (
                    <> · <strong>EM:</strong> {scoreRes.exact_match?.toFixed(2)} · <strong>F1:</strong> {scoreRes.f1?.toFixed(4)}</>
                  )}
                </div>
                <div className="mt-1 text-[#748079]">{scoreRes.message}</div>
              </div>
            )}
          </div>

          <div>
            <div className="flex items-center gap-2">
              <History className="h-4 w-4 text-[#287963]" />
              <h3 className="font-serif text-sm font-bold text-[#283B35]">
                Historical Baseline Progression
              </h3>
            </div>
            <div className="mt-3 space-y-2.5">
              {histEntries.map(([key, item]) => (
                <div
                  key={key}
                  className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-3 text-xs"
                >
                  <div className="font-semibold text-[#283B35]">
                    {formatExperimentIdLabel(String(item.experiment_id || key))}
                  </div>
                  <div className="mt-1 flex gap-4 text-[#283B35]">
                    <span>EM: <strong className="tabular-nums">{Number(item.mean_em ?? 0).toFixed(4)}</strong></span>
                    <span>F1: <strong className="tabular-nums text-[#287963]">{Number(item.mean_f1 ?? 0).toFixed(4)}</strong></span>
                  </div>
                  {Boolean(item.note) && (
                    <p className="mt-1 text-[11px] text-[#748079]">{String(item.note)}</p>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      </CollapsiblePanel>
    </div>
  );
}
