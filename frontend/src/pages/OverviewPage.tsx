import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Cpu,
  FileText,
  Layers,
  MessageSquareText,
  ShieldAlert,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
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
  DisclosureBanner,
  ErrorAlert,
  SkeletonGrid,
} from "../components/StatePanels";
import type {
  CorpusStatsResponse,
  Step52DashboardResponse,
} from "../types/api";
import { formatChunking, formatConfigLabel, formatRetrieval } from "../utils/formatters";

export function OverviewPage() {
  const [stats, setStats] = useState<CorpusStatsResponse | null>(null);
  const [dashboard, setDashboard] = useState<Step52DashboardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    Promise.all([
      apiClient.getCorpusStats(ctrl.signal),
      apiClient.getDashboard(ctrl.signal),
    ])
      .then(([s, d]) => {
        setStats(s);
        setDashboard(d);
        setLoading(false);
      })
      .catch((err) => {
        if (!err?.isAborted) {
          setError(err?.message || "Failed to load overview metrics.");
          setLoading(false);
        }
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => loadData(), [loadData]);

  if (loading) {
    return (
      <div className="space-y-5">
        <SkeletonGrid count={4} />
        <SkeletonGrid count={2} />
      </div>
    );
  }

  if (error || !dashboard || !stats) {
    return (
      <ErrorAlert
        title="Overview Dashboard Unavailable"
        message={error || "Dashboard data could not be loaded from backend."}
        onRetry={loadData}
      />
    );
  }

  const bestObserved = [...dashboard.configurations].sort(
    (a, b) => b.answer_evaluation.mean_f1 - a.answer_evaluation.mean_f1
  )[0];

  const chunkingChartData = dashboard.groups_comparison.group_A_chunking_strategy.map((c) => ({
    label: formatChunking(c.chunking_strategy),
    recall606: Number((c.retrieval_full_606.common_484_tier2_recall_at_k * 100).toFixed(2)),
    mrr606: Number((c.retrieval_full_606.common_484_tier2_mrr * 100).toFixed(2)),
    f120q: Number((c.answer_evaluation.mean_f1 * 100).toFixed(2)),
  }));

  const retrievalChartData = dashboard.groups_comparison.group_B_retrieval_method.map((c) => ({
    label: formatRetrieval(c.retrieval_method),
    recall606: Number((c.retrieval_full_606.common_484_tier2_recall_at_k * 100).toFixed(2)),
    mrr606: Number((c.retrieval_full_606.common_484_tier2_mrr * 100).toFixed(2)),
    f120q: Number((c.answer_evaluation.mean_f1 * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-6">
      {/* Page Header & Primary Navigation Shortcuts */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DCE1D8] pb-4">
        <div>
          <h1 className="font-serif text-2xl font-bold tracking-tight text-[#283B35] sm:text-3xl">
            Research Overview
          </h1>
          <p className="mt-1 text-sm text-[#748079]">
            Scientific-paper retrieval and question answering benchmark across {stats.total_papers} QASPER papers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to="/ask"
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#287963] px-3.5 py-2 text-xs font-semibold text-[#FFFEFA] transition-colors hover:bg-[#1F614F] focus:outline-none focus:ring-2 focus:ring-[#287963]"
          >
            <MessageSquareText className="h-3.5 w-3.5" />
            Ask Research AI
          </Link>
          <Link
            to="/experiments"
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3.5 py-2 text-xs font-semibold text-[#283B35] transition-colors hover:bg-[#E6F1E9] focus:outline-none focus:ring-2 focus:ring-[#287963]"
          >
            Compare Experiments
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>

      {/* Four Main Statistics */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Scientific Papers"
          value={stats.total_papers}
          subtitle="Frozen QASPER benchmark"
          icon={<BookOpen className="h-4 w-4" />}
        />
        <MetricCard
          label="Benchmark Questions"
          value={stats.total_questions}
          subtitle={`${stats.total_ground_truths.toLocaleString()} human annotations`}
          icon={<FileText className="h-4 w-4" />}
        />
        <MetricCard
          label="Indexed Chunks"
          value={stats.total_chunks.toLocaleString()}
          subtitle="Fixed, Section-aware & Semantic"
          icon={<Layers className="h-4 w-4" />}
        />
        <MetricCard
          label="Configurations Tested"
          value={`${dashboard.overview.completed_configurations} / ${dashboard.overview.total_ofat_configurations}`}
          subtitle="Controlled retrieval & QA study"
          icon={<Cpu className="h-4 w-4" />}
          highlight
        />
      </div>

      {/* Highlight Best Observed Answer-Generation Configuration */}
      {bestObserved && (
        <DisclosureBanner
          title={`Best Observed Pilot Configuration: ${formatConfigLabel(bestObserved)}`}
          tone="green"
        >
          Highest 20-question pilot answer score (<strong>F1 = {bestObserved.answer_evaluation.mean_f1.toFixed(4)}</strong>,{" "}
          <strong>EM = {bestObserved.answer_evaluation.mean_em.toFixed(2)}</strong>) alongside{" "}
          <strong>Recall@5 = {bestObserved.retrieval_full_606.common_484_tier2_recall_at_k.toFixed(4)}</strong> on the full corpus. Note that fixed-size chunks include higher token volume (~{Math.round(bestObserved.context_packing_pilot_20.mean_context_tokens_estimate)} tokens) than finer strategies.
        </DisclosureBanner>
      )}

      {/* Chunking & Retrieval Comparison Charts */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section className="min-w-0 rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
          <h2 className="font-serif text-base font-bold text-[#283B35]">
            Chunking Strategy Comparison
          </h2>
          <p className="mt-0.5 text-xs text-[#748079]">
            Hybrid RRF · MiniLM-L6-v2 · Top-K=5 (%)
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chunkingChartData} layout="vertical" margin={{ top: 4, right: 16, left: 20, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DCE1D8" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#748079" }} unit="%" domain={[0, 80]} />
                <YAxis type="category" dataKey="label" tick={{ fontSize: 11, fill: "#283B35" }} width={96} />
                <Tooltip />
                <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 11 }} />
                <Bar isAnimationActive={false} dataKey="recall606" name="606q Recall@5" fill="#287963" radius={[0, 3, 3, 0]} />
                <Bar isAnimationActive={false} dataKey="mrr606" name="606q MRR" fill="#3D5A80" radius={[0, 3, 3, 0]} />
                <Bar isAnimationActive={false} dataKey="f120q" name="20q Pilot F1" fill="#A97142" radius={[0, 3, 3, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="min-w-0 rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
          <h2 className="font-serif text-base font-bold text-[#283B35]">
            Retrieval Method Comparison
          </h2>
          <p className="mt-0.5 text-xs text-[#748079]">
            Section-aware · MiniLM-L6-v2 · Top-K=5 (%)
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={retrievalChartData} layout="vertical" margin={{ top: 4, right: 16, left: 16, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DCE1D8" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#748079" }} unit="%" domain={[0, 80]} />
                <YAxis type="category" dataKey="label" tick={{ fontSize: 11, fill: "#283B35" }} width={86} />
                <Tooltip />
                <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 11 }} />
                <Bar isAnimationActive={false} dataKey="recall606" name="606q Recall@5" fill="#287963" radius={[0, 3, 3, 0]} />
                <Bar isAnimationActive={false} dataKey="mrr606" name="606q MRR" fill="#3D5A80" radius={[0, 3, 3, 0]} />
                <Bar isAnimationActive={false} dataKey="f120q" name="20q Pilot F1" fill="#A97142" radius={[0, 3, 3, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Collapsed Research Hypotheses & Methodological Limitations */}
      <CollapsiblePanel
        title="Research Hypotheses & Methodological Limitations"
        subtitle={`Expand to view ${dashboard.hypothesis_verification.length} verified study hypotheses and ${dashboard.research_limitations.length} documented scope limitations`}
      >
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div>
            <div className="mb-3 flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-[#287963]" />
              <h3 className="font-serif text-sm font-bold text-[#283B35]">
                Research Hypothesis Findings
              </h3>
            </div>
            <div className="space-y-2.5">
              {dashboard.hypothesis_verification.map((h, i) => (
                <div key={i} className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[#283B35]">{h.hypothesis}</span>
                    <span className="rounded border border-[#C5DACD] bg-[#E6F1E9] px-2 py-0.5 text-[10px] font-semibold uppercase text-[#287963]">
                      {h.verdict.replace(/_/g, " ")}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-[#748079]">{h.evidence}</p>
                </div>
              ))}
            </div>
          </div>

          <div>
            <div className="mb-3 flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-[#9A7120]" />
              <h3 className="font-serif text-sm font-bold text-[#283B35]">
                Methodological Limitations
              </h3>
            </div>
            <div className="space-y-2.5">
              {dashboard.research_limitations.map((lim) => (
                <div key={lim.id} className="rounded-lg border border-[#D8C79B]/60 bg-[#FAF6E8]/70 p-3">
                  <div className="text-xs font-semibold text-[#283B35]">{lim.title}</div>
                  <p className="mt-1 text-xs leading-relaxed text-[#748079]">{lim.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </CollapsiblePanel>
    </div>
  );
}
