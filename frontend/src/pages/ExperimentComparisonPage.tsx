import { ArrowUpDown, Award, Download, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { apiClient } from "../api/client";
import {
  CollapsiblePanel,
  DisclosureBanner,
  ErrorAlert,
  SkeletonGrid,
} from "../components/StatePanels";
import type { DashboardConfigRecord, Step52DashboardResponse } from "../types/api";
import {
  formatChunking,
  formatConfigLabel,
  formatEmbedding,
  formatRetrieval,
} from "../utils/formatters";

type SortField =
  | "mean_f1"
  | "mean_em"
  | "recall_606"
  | "mrr_606"
  | "top_k";

export function ExperimentComparisonPage() {
  const [dashboard, setDashboard] = useState<Step52DashboardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [groupFilter, setGroupFilter] = useState("ALL");
  const [searchFilter, setSearchFilter] = useState("");
  const [sortField, setSortField] = useState<SortField>("mean_f1");
  const [sortAsc, setSortAsc] = useState(false);
  const [selectedForCompare, setSelectedForCompare] = useState<string[]>([
    "ofat_fixed_hybrid_all_MiniLM_L6_v2_k5",
    "ofat_section_aware_hybrid_all_MiniLM_L6_v2_k5",
  ]);

  const loadData = useCallback(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    apiClient
      .getDashboard(ctrl.signal)
      .then((d) => {
        setDashboard(d);
        setLoading(false);
      })
      .catch((err) => {
        if (!err?.isAborted) {
          setError(err?.message || "Failed to load experiment comparison matrix.");
          setLoading(false);
        }
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => loadData(), [loadData]);

  const getMetricValue = (c: DashboardConfigRecord, field: SortField): number => {
    switch (field) {
      case "mean_f1":
        return c.answer_evaluation.mean_f1;
      case "mean_em":
        return c.answer_evaluation.mean_em;
      case "recall_606":
        return c.retrieval_full_606.common_484_tier2_recall_at_k;
      case "mrr_606":
        return c.retrieval_full_606.common_484_tier2_mrr;
      case "top_k":
        return c.top_k;
    }
  };

  const filteredConfigs = useMemo(() => {
    if (!dashboard) return [];
    const list = dashboard.configurations.filter((c) => {
      const matchesGroup =
        groupFilter === "ALL" || c.experiment_groups.includes(groupFilter);
      const q = searchFilter.trim().toLowerCase();
      const readable = formatConfigLabel(c).toLowerCase();
      const matchesQuery =
        !q ||
        readable.includes(q) ||
        c.chunking_strategy.toLowerCase().includes(q) ||
        c.retrieval_method.toLowerCase().includes(q) ||
        c.embedding_model.toLowerCase().includes(q);
      return matchesGroup && matchesQuery;
    });
    return [...list].sort((a, b) => {
      const diff = getMetricValue(a, sortField) - getMetricValue(b, sortField);
      return sortAsc ? diff : -diff;
    });
  }, [dashboard, groupFilter, searchFilter, sortField, sortAsc]);

  const toggleSelect = (cid: string) => {
    setSelectedForCompare((prev) =>
      prev.includes(cid)
        ? prev.filter((x) => x !== cid)
        : prev.length >= 4
        ? [...prev.slice(1), cid]
        : [...prev, cid]
    );
  };

  const exportCsv = () => {
    if (!filteredConfigs.length) return;
    const headers = [
      "chunking_strategy",
      "retrieval_method",
      "embedding_model",
      "top_k",
      "full_606_common_484_recall_at_k",
      "full_606_common_484_mrr",
      "pilot_20_mean_em",
      "pilot_20_mean_f1",
      "pilot_20_mean_context_tokens",
      "generation_total_tokens",
      "pilot_20_retrieval_latency_ms",
    ];
    const rows = filteredConfigs.map((c) =>
      [
        formatChunking(c.chunking_strategy),
        formatRetrieval(c.retrieval_method),
        formatEmbedding(c.embedding_model),
        c.top_k,
        c.retrieval_full_606.common_484_tier2_recall_at_k,
        c.retrieval_full_606.common_484_tier2_mrr,
        c.answer_evaluation.mean_em,
        c.answer_evaluation.mean_f1,
        c.context_packing_pilot_20.mean_context_tokens_estimate,
        c.generation_token_usage.total_tokens,
        c.latency_ms.mean_retrieval_ms,
      ].join(",")
    );
    const blob = new Blob([[headers.join(","), ...rows].join("\n")], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "researchqa_experiments_comparison.csv";
    link.click();
    URL.revokeObjectURL(url);
  };

  if (loading) return <SkeletonGrid count={4} />;
  if (error || !dashboard) {
    return <ErrorAlert message={error || "Failed to load experiments."} onRetry={loadData} />;
  }

  const maxF1 = Math.max(...dashboard.configurations.map((c) => c.answer_evaluation.mean_f1), 0);
  const maxRecall606 = Math.max(
    ...dashboard.configurations.map((c) => c.retrieval_full_606.common_484_tier2_recall_at_k),
    0
  );

  const contextVsF1Data = dashboard.configurations.map((c) => ({
    name: formatConfigLabel(c),
    contextTokens: c.context_packing_pilot_20.mean_context_tokens_estimate,
    f1Pct: Number((c.answer_evaluation.mean_f1 * 100).toFixed(2)),
    totalTokens: c.generation_token_usage.total_tokens,
  }));

  const sideBySideConfigs = dashboard.configurations.filter((c) =>
    selectedForCompare.includes(c.config_id)
  );

  const toggleSort = (field: SortField) => {
    if (sortField === field) setSortAsc((v) => !v);
    else {
      setSortField(field);
      setSortAsc(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DCE1D8] pb-4">
        <div>
          <h1 className="font-serif text-2xl font-bold tracking-tight text-[#283B35]">
            Experiment Comparison
          </h1>
          <p className="mt-1 text-sm text-[#748079]">
            Compare controlled retrieval and answer-generation configurations side by side.
          </p>
        </div>

        <button
          type="button"
          onClick={exportCsv}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3.5 py-2 text-xs font-semibold text-[#283B35] transition-colors hover:bg-[#E6F1E9]"
        >
          <Download className="h-3.5 w-3.5 text-[#287963]" />
          Export CSV
        </button>
      </div>

      <DisclosureBanner title="Evaluation Scopes: Full-Corpus Retrieval vs. 20-Question Pilot" tone="green">
        <strong>Recall@K and MRR</strong> are evaluated across the full 606-question corpus (484 common single-chunk cohort).{" "}
        <strong>Exact Match (EM) and Token F1</strong> are measured on the 20-question generation pilot (<code className="font-mono">seed=42</code>).
      </DisclosureBanner>

      {/* Side-by-Side Comparison Cards */}
      <section className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-serif text-base font-bold text-[#283B35]">
              Side-by-Side Configuration Comparator ({sideBySideConfigs.length} / 4 selected)
            </h2>
            <p className="text-xs text-[#748079]">
              Select rows in the table below to compare up to 4 configurations directly.
            </p>
          </div>
        </div>

        {sideBySideConfigs.length === 0 ? (
          <p className="mt-4 text-xs text-[#748079]">
            No configurations selected. Choose rows from the table below to compare them here.
          </p>
        ) : (
          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
            {sideBySideConfigs.map((c) => {
              const isPeakF1 = c.answer_evaluation.mean_f1 >= maxF1 && maxF1 > 0;
              const isPeakRecall =
                c.retrieval_full_606.common_484_tier2_recall_at_k >= maxRecall606 && maxRecall606 > 0;
              return (
                <article
                  key={c.config_id}
                  className={`flex flex-col justify-between rounded-xl border p-4 text-xs transition-colors ${
                    isPeakF1 || isPeakRecall
                      ? "border-[#287963]/45 bg-[#E6F1E9]/45"
                      : "border-[#DCE1D8] bg-[#F4F3ED]/60"
                  }`}
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-serif text-sm font-bold text-[#283B35]">
                        {formatConfigLabel(c)}
                      </span>
                      <button
                        type="button"
                        onClick={() => toggleSelect(c.config_id)}
                        aria-label={`Remove ${formatConfigLabel(c)}`}
                        className="shrink-0 rounded p-0.5 text-[#748079] hover:bg-[#FFFEFA] hover:text-[#283B35]"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {c.is_baseline && (
                        <span className="rounded-full border border-[#DCE1D8] bg-[#FFFEFA] px-2 py-0.5 text-[10px] font-semibold text-[#283B35]">
                          Baseline
                        </span>
                      )}
                      {isPeakF1 && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#287963] px-2 py-0.5 text-[10px] font-semibold text-[#FFFEFA]">
                          <Award className="h-3 w-3" /> Best 20q F1
                        </span>
                      )}
                      {isPeakRecall && (
                        <span className="inline-flex items-center gap-1 rounded-full border border-[#287963]/40 bg-[#E6F1E9] px-2 py-0.5 text-[10px] font-semibold text-[#287963]">
                          <Award className="h-3 w-3" /> Best 606q Recall
                        </span>
                      )}
                    </div>
                  </div>

                  <dl className="mt-3 space-y-1.5 border-t border-[#DCE1D8] pt-3">
                    <div className="flex justify-between gap-2">
                      <dt className="text-[#748079]">Recall@K (606q)</dt>
                      <dd className="font-semibold tabular-nums text-[#283B35]">
                        {c.retrieval_full_606.common_484_tier2_recall_at_k.toFixed(4)}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-[#748079]">MRR (606q)</dt>
                      <dd className="font-semibold tabular-nums text-[#283B35]">
                        {c.retrieval_full_606.common_484_tier2_mrr.toFixed(4)}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-[#748079]">EM (20q Pilot)</dt>
                      <dd className="tabular-nums text-[#283B35]">
                        {c.answer_evaluation.mean_em.toFixed(2)}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-[#748079]">F1 (20q Pilot)</dt>
                      <dd className="font-semibold tabular-nums text-[#287963]">
                        {c.answer_evaluation.mean_f1.toFixed(4)}
                      </dd>
                    </div>
                  </dl>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Readable Sortable & Filterable Table */}
      <section className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-serif text-base font-bold text-[#283B35]">
              All Experiment Configurations ({filteredConfigs.length})
            </h2>
            <p className="text-xs text-[#748079]">
              Click column headers to sort; select checkboxes to populate comparator cards above.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <input
              type="text"
              aria-label="Filter configurations"
              value={searchFilter}
              onChange={(e) => setSearchFilter(e.target.value)}
              placeholder="Filter configurations..."
              className="rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-3 py-1.5 text-xs text-[#283B35] focus:border-[#287963] focus:outline-none focus:ring-2 focus:ring-[#287963]/20"
            />
            <select
              aria-label="Filter Experiment Group"
              value={groupFilter}
              onChange={(e) => setGroupFilter(e.target.value)}
              className="rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5 text-xs text-[#283B35]"
            >
              <option value="ALL">All Study Groups</option>
              <option value="A">Chunking Strategy</option>
              <option value="B">Retrieval Method</option>
              <option value="C">Top-K Scaling</option>
              <option value="D">Embedding Model</option>
            </select>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="min-w-full divide-y divide-[#DCE1D8] text-left text-xs">
            <thead className="bg-[#F4F3ED] text-[#748079]">
              <tr>
                <th className="px-2 py-2.5 font-semibold">Compare</th>
                <th className="px-3 py-2.5 font-semibold">Chunking</th>
                <th className="px-3 py-2.5 font-semibold">Retrieval</th>
                <th className="px-3 py-2.5 font-semibold">Embedding</th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => toggleSort("top_k")}
                    className="inline-flex items-center gap-1 hover:text-[#287963]"
                  >
                    Top-K <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => toggleSort("recall_606")}
                    className="inline-flex items-center gap-1 hover:text-[#287963]"
                  >
                    Recall@K (606q) <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => toggleSort("mrr_606")}
                    className="inline-flex items-center gap-1 hover:text-[#287963]"
                  >
                    MRR (606q) <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => toggleSort("mean_em")}
                    className="inline-flex items-center gap-1 hover:text-[#287963]"
                  >
                    EM (20q) <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => toggleSort("mean_f1")}
                    className="inline-flex items-center gap-1 hover:text-[#287963]"
                  >
                    F1 (20q) <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DCE1D8]/70">
              {filteredConfigs.map((c) => {
                const isPeakF1 = c.answer_evaluation.mean_f1 >= maxF1 && maxF1 > 0;
                const isPeakRecall =
                  c.retrieval_full_606.common_484_tier2_recall_at_k >= maxRecall606 && maxRecall606 > 0;
                return (
                  <tr
                    key={c.config_id}
                    className={`transition-colors ${
                      selectedForCompare.includes(c.config_id)
                        ? "bg-[#E6F1E9]/45"
                        : "hover:bg-[#F4F3ED]/60"
                    }`}
                  >
                    <td className="px-2 py-2.5 text-center">
                      <input
                        type="checkbox"
                        aria-label={`Select ${formatConfigLabel(c)} for comparison`}
                        checked={selectedForCompare.includes(c.config_id)}
                        onChange={() => toggleSelect(c.config_id)}
                        className="rounded border-[#DCE1D8] text-[#287963] focus:ring-[#287963]"
                      />
                    </td>
                    <td className="px-3 py-2.5 font-medium text-[#283B35]">
                      {formatChunking(c.chunking_strategy)}
                    </td>
                    <td className="px-3 py-2.5 text-[#283B35]">
                      {formatRetrieval(c.retrieval_method)}
                    </td>
                    <td className="px-3 py-2.5 text-[#748079]">
                      {formatEmbedding(c.embedding_model)}
                    </td>
                    <td className="px-3 py-2.5 tabular-nums text-[#283B35]">
                      {c.top_k}
                    </td>
                    <td className="px-3 py-2.5 tabular-nums">
                      <span
                        className={
                          isPeakRecall
                            ? "rounded bg-[#E6F1E9] px-1.5 py-0.5 font-semibold text-[#287963]"
                            : "text-[#283B35]"
                        }
                      >
                        {c.retrieval_full_606.common_484_tier2_recall_at_k.toFixed(4)}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 tabular-nums text-[#283B35]">
                      {c.retrieval_full_606.common_484_tier2_mrr.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 tabular-nums text-[#283B35]">
                      {c.answer_evaluation.mean_em.toFixed(2)}
                    </td>
                    <td className="px-3 py-2.5 tabular-nums">
                      <span
                        className={
                          isPeakF1
                            ? "rounded bg-[#E6F1E9] px-1.5 py-0.5 font-semibold text-[#287963]"
                            : "font-semibold text-[#287963]"
                        }
                      >
                        {c.answer_evaluation.mean_f1.toFixed(4)}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Collapsed Token Usage & Advanced Experiment Details */}
      <CollapsiblePanel
        title="Token Usage, Context Size & Latency Details"
        subtitle="Expand to inspect API token consumption, retrieval latency, and Context Tokens vs. F1 scatter analysis"
      >
        <div className="space-y-5">
          <div>
            <h3 className="font-serif text-sm font-bold text-[#283B35]">
              Context Size vs. Pilot F1 (r = {dashboard.cross_dimensional_relationships.pearson_r_context_tokens_vs_mean_f1 ?? "N/A"})
            </h3>
            <p className="mt-0.5 text-xs text-[#748079]">
              Mean packed context tokens vs. 20-question F1 across all configurations
            </p>
            <div className="mt-3 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#DCE1D8" />
                  <XAxis type="number" dataKey="contextTokens" name="Context Tokens" unit=" tok" tick={{ fontSize: 11, fill: "#748079" }} />
                  <YAxis type="number" dataKey="f1Pct" name="Pilot F1" unit="%" tick={{ fontSize: 11, fill: "#748079" }} />
                  <ZAxis type="number" dataKey="totalTokens" range={[90, 320]} name="API Tokens" />
                  <Tooltip cursor={{ strokeDasharray: "3 3", stroke: "#748079" }} />
                  <Scatter isAnimationActive={false} name="Configurations" data={contextVsF1Data} fill="#287963" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-[#DCE1D8] text-left text-xs">
              <thead className="bg-[#F4F3ED] text-[#748079]">
                <tr>
                  <th className="px-3 py-2 font-semibold">Configuration</th>
                  <th className="px-3 py-2 font-semibold">Context Tokens (Mean)</th>
                  <th className="px-3 py-2 font-semibold">Retrieval Latency</th>
                  <th className="px-3 py-2 font-semibold">Generation API Tokens</th>
                  <th className="px-3 py-2 font-semibold">Answered / Abstained</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#DCE1D8]/70">
                {filteredConfigs.map((c) => (
                  <tr key={c.config_id}>
                    <td className="px-3 py-2 font-medium text-[#283B35]">{formatConfigLabel(c)}</td>
                    <td className="px-3 py-2 tabular-nums text-[#283B35]">
                      {c.context_packing_pilot_20.mean_context_tokens_estimate}
                    </td>
                    <td className="px-3 py-2 tabular-nums text-[#748079]">
                      {c.latency_ms.mean_retrieval_ms} ms
                    </td>
                    <td className="px-3 py-2 tabular-nums text-[#748079]">
                      {c.generation_token_usage.total_tokens.toLocaleString()}
                    </td>
                    <td className="px-3 py-2 tabular-nums text-[#283B35]">
                      {c.execution_counts.answered_completed_count} / {c.execution_counts.abstained_count}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </CollapsiblePanel>
    </div>
  );
}
