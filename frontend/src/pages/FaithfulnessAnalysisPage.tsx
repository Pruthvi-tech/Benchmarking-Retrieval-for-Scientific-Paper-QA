import { ChevronRight, Scale, ShieldAlert, ShieldCheck } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import { MetricCard } from "../components/MetricCard";
import { EmptyState, ErrorAlert, SkeletonGrid } from "../components/StatePanels";
import type { SavedFaithfulnessExperiment } from "../types/api";
import { formatExperimentIdLabel } from "../utils/formatters";

export function FaithfulnessAnalysisPage() {
  const [experiments, setExperiments] = useState<SavedFaithfulnessExperiment[]>([]);
  const [selectedExpId, setSelectedExpId] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    apiClient
      .getSavedFaithfulness(undefined, ctrl.signal)
      .then((fRes) => {
        setExperiments(fRes.experiments);
        if (fRes.experiments.length > 0) {
          setSelectedExpId(fRes.experiments[0].experiment_id);
        }
        setLoading(false);
      })
      .catch((err) => {
        if (!err?.isAborted) {
          setError(err?.message || "Failed to load saved faithfulness results.");
          setLoading(false);
        }
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => loadData(), [loadData]);

  if (loading) return <SkeletonGrid count={4} />;
  if (error) return <ErrorAlert message={error} onRetry={loadData} />;

  const totalAudited = experiments.reduce((acc, e) => acc + (e.sample_count ?? 0), 0);
  const faithfulCount = experiments.reduce(
    (acc, e) => acc + (e.summary?.verdict_distribution?.FAITHFUL ?? 0),
    0
  );
  const partialCount = experiments.reduce(
    (acc, e) => acc + (e.summary?.verdict_distribution?.PARTIALLY_FAITHFUL ?? 0),
    0
  );
  const unfaithfulCount = experiments.reduce(
    (acc, e) => acc + (e.summary?.verdict_distribution?.UNFAITHFUL ?? 0),
    0
  );
  const meanRelevance =
    experiments.length > 0
      ? experiments.reduce((acc, e) => acc + (e.summary?.mean_relevance_score ?? 0), 0) /
        experiments.length
      : 0;

  const selected = experiments.find((e) => e.experiment_id === selectedExpId) || experiments[0];

  return (
    <div className="space-y-6">
      <div className="border-b border-[#DCE1D8] pb-4">
        <h1 className="font-serif text-2xl font-bold tracking-tight text-[#283B35]">
          Faithfulness Analysis
        </h1>
        <p className="mt-1 text-sm text-[#748079]">
          Saved automated LLM-as-a-Judge faithfulness verdicts and claim-level audit details.
        </p>
      </div>

      {/* Four Main Faithfulness Metric Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Total Judge Audits"
          value={totalAudited}
          subtitle={`${experiments.length} audited configurations`}
          icon={<ShieldCheck className="h-4 w-4" />}
          highlight
        />
        <MetricCard
          label="Judge-Rated Faithful"
          value={`${faithfulCount} / ${totalAudited}`}
          subtitle="Automated Gemini verdicts"
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <MetricCard
          label="Partial / Unfaithful"
          value={`${partialCount} / ${unfaithfulCount}`}
          subtitle="Partially faithful vs. unfaithful"
          icon={<Scale className="h-4 w-4" />}
        />
        <MetricCard
          label="Mean Judge Relevance"
          value={meanRelevance.toFixed(2)}
          subtitle="Average question relevance score"
        />
      </div>

      {/* Compact Methodological Note */}
      <p className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] px-4 py-2.5 text-xs text-[#748079]">
        Gemini was used for both generation and judging. Ratings are automated and not independently human-verified.
      </p>

      {/* Summary Table with Readable Configuration Names */}
      <section className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
        <h2 className="font-serif text-base font-bold text-[#283B35]">
          Faithfulness Summary by Configuration
        </h2>
        <div className="mt-3 overflow-x-auto">
          <table className="min-w-full divide-y divide-[#DCE1D8] text-left text-xs">
            <thead className="bg-[#F4F3ED] text-[#748079]">
              <tr>
                <th className="px-3 py-2.5 font-semibold">Configuration</th>
                <th className="px-3 py-2.5 font-semibold">Faithful / Partial / Unfaithful</th>
                <th className="px-3 py-2.5 font-semibold">Mean Score</th>
                <th className="px-3 py-2.5 font-semibold">Mean Relevance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DCE1D8]/70">
              {experiments.map((ex) => {
                const vd = ex.summary?.verdict_distribution || {};
                const isActive = selected?.experiment_id === ex.experiment_id;
                return (
                  <tr
                    key={ex.experiment_id}
                    onClick={() => setSelectedExpId(ex.experiment_id)}
                    className={`cursor-pointer transition-colors ${
                      isActive ? "bg-[#E6F1E9]/80" : "hover:bg-[#F4F3ED]/60"
                    }`}
                  >
                    <td className="px-3 py-2.5 font-medium text-[#283B35]">
                      {formatExperimentIdLabel(ex.experiment_id)}
                    </td>
                    <td className="px-3 py-2.5 tabular-nums text-[#283B35]">
                      {vd.FAITHFUL ?? 0} / {vd.PARTIALLY_FAITHFUL ?? 0} / {vd.UNFAITHFUL ?? 0}
                    </td>
                    <td className="px-3 py-2.5 font-semibold tabular-nums text-[#287963]">
                      {ex.summary?.mean_faithfulness_score?.toFixed(2)}
                    </td>
                    <td className="px-3 py-2.5 tabular-nums text-[#283B35]">
                      {ex.summary?.mean_relevance_score?.toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Expandable Detailed Judge Reasoning & Claims */}
      <section className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-serif text-base font-bold text-[#283B35]">
              Detailed Judge Reasoning ({selected?.results.length ?? 0} samples)
            </h2>
            <p className="text-xs text-[#748079]">
              Expand any row to inspect the judge rationale, claim support, and supporting chunk IDs
            </p>
          </div>
          <select
            aria-label="Select faithfulness experiment"
            value={selected?.experiment_id || ""}
            onChange={(e) => setSelectedExpId(e.target.value)}
            className="min-w-0 w-full max-w-full truncate rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1.5 text-xs text-[#283B35] sm:w-auto sm:max-w-xs"
          >
            {experiments.map((ex) => (
              <option key={ex.experiment_id} value={ex.experiment_id}>
                {formatExperimentIdLabel(ex.experiment_id)}
              </option>
            ))}
          </select>
        </div>

        {!selected || selected.results.length === 0 ? (
          <div className="mt-4">
            <EmptyState
              title="No saved judge verdicts"
              description="Select a configuration from the table above."
            />
          </div>
        ) : (
          <div className="mt-4 space-y-2.5">
            {selected.results.map((r) => (
              <details
                key={r.question_id}
                className="group rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 text-xs"
              >
                <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2 px-4 py-3 select-none">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full border border-[#287963]/30 bg-[#E6F1E9] px-2.5 py-0.5 text-[11px] font-semibold text-[#287963]">
                      {r.faithfulness_verdict} ({r.faithfulness_score})
                    </span>
                    <span className="text-[#283B35] font-medium">
                      Relevance: {r.relevance_score}
                    </span>
                    <span className="font-mono text-[#748079]">
                      Paper {r.paper_id} · {r.question_id.slice(0, 12)}
                    </span>
                  </div>
                  <ChevronRight className="h-4 w-4 shrink-0 text-[#748079] transition-transform group-open:rotate-90" />
                </summary>

                <div className="space-y-3 border-t border-[#DCE1D8] bg-[#FFFEFA] p-4">
                  <p className="leading-relaxed text-[#283B35]">
                    <strong className="font-serif">Judge Rationale:</strong> {r.brief_justification}
                  </p>

                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    <div className="rounded-lg border border-[#287963]/25 bg-[#F4F3ED]/40 p-3">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-[#287963]">
                        Supported Claims ({r.supported_claims.length})
                      </div>
                      {r.supported_claims.length === 0 ? (
                        <p className="mt-1 text-[#748079]">None listed</p>
                      ) : (
                        <ul className="mt-1 list-disc space-y-1 pl-4 leading-relaxed text-[#283B35]">
                          {r.supported_claims.map((c, idx) => (
                            <li key={idx}>{c}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                    <div className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/40 p-3">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-[#9E4747]">
                        Unsupported Claims ({r.unsupported_claims.length})
                      </div>
                      {r.unsupported_claims.length === 0 ? (
                        <p className="mt-1 text-[#748079]">None flagged</p>
                      ) : (
                        <ul className="mt-1 list-disc space-y-1 pl-4 leading-relaxed text-[#283B35]">
                          {r.unsupported_claims.map((c, idx) => (
                            <li key={idx}>{c}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[#748079]">
                    <span className="font-semibold text-[#283B35]">Evidence Chunks:</span>
                    {r.supporting_evidence_ids.length === 0 ? (
                      <span>None</span>
                    ) : (
                      r.supporting_evidence_ids.map((cid) => (
                        <code
                          key={cid}
                          className="rounded border border-[#DCE1D8] bg-[#F4F3ED] px-1.5 py-0.5 font-mono text-[#283B35]"
                        >
                          {cid}
                        </code>
                      ))
                    )}
                  </div>
                </div>
              </details>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
