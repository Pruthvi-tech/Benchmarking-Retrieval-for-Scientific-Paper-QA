import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { apiClient, ApiError } from "../api/client";
import type {
  ConfigMetadataResponse,
  CorpusStatsResponse,
  HealthStatusResponse,
  PaginatedPapersResponse,
  PaperDetailResponse,
  PaperQuestionsResponse,
  RAGQuestionResponse,
  RetrieveEvidenceResponse,
  Step52DashboardResponse,
} from "../types/api";

const mockHealth: HealthStatusResponse = {
  status: "ok",
  environment: "development",
  database_available: true,
  database_counts: { papers: 175, questions: 606, chunks: 18028, experiments: 12 },
  embeddings_and_indices: [],
  generator_providers: {
    configured_provider: "gemini",
    extractive_offline: { available: true },
    gemini: { available: true, default_model: "gemini-3.5-flash-lite", min_interval_seconds: 6.05 },
    groq: { available: false },
  },
  gemini_rate_limit_min_interval_seconds: 6.05,
  bulk_experiments_auto_start: false,
};

const mockConfig: ConfigMetadataResponse = {
  environment: "development",
  supported_chunking_strategies: ["fixed", "section_aware", "semantic"],
  supported_retrieval_methods: ["bm25", "dense", "hybrid"],
  supported_embedding_models: ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"],
  embedding_chunking_matrix: {
    "all-MiniLM-L6-v2": ["fixed", "section_aware", "semantic"],
    "BAAI/bge-small-en-v1.5": ["section_aware"],
  },
  supported_generation_modes: ["extractive", "gemini"],
  default_embedding_model: "all-MiniLM-L6-v2",
  default_generation_mode: "extractive",
  default_gemini_model: "gemini-3.5-flash-lite",
  gemini_configured: true,
  groq_configured: false,
  gemini_min_interval_seconds: 6.05,
  default_top_k: 5,
  max_top_k: 20,
  default_max_context_tokens: 1800,
  bulk_experiments_auto_start: false,
};

const mockStats: CorpusStatsResponse = {
  total_papers: 175,
  total_questions: 606,
  total_ground_truths: 1061,
  total_chunks: 18028,
  chunks_by_strategy: { fixed: 3200, section_aware: 3407, semantic: 11421 },
  questions_by_type: { extractive: 381, abstractive: 112, yes_no: 74, unanswerable: 39 },
  papers_by_split: { test: 175 },
  total_experiments: 12,
  completed_experiments: 12,
};

const makeCfg = (cid: string, chunk: string, ret: string, k: number, f1: number, em = 0.25) => ({
  config_id: cid,
  experiment_id: `exp_ofat_v2_${cid}_n20`,
  experiment_groups: ["A", "B", "C", "D"],
  is_baseline: cid.includes("section_aware_hybrid_all_MiniLM_L6_v2_k5"),
  chunking_strategy: chunk,
  retrieval_method: ret,
  embedding_model: "all-MiniLM-L6-v2",
  top_k: k,
  max_context_tokens: 1800,
  notes: "test",
  status: "completed",
  execution_counts: {
    requested_questions: 20,
    total_evaluated_questions: 20,
    answered_completed_count: 13,
    abstained_count: 7,
    generation_failed_count: 0,
    budget_stopped_count: 0,
  },
  retrieval_full_606: {
    strategy_broad_evaluated: 553,
    strategy_tier2_recall_at_k: 0.42,
    strategy_tier2_hit_at_k: 0.74,
    strategy_tier2_mrr: 0.45,
    common_484_tier2_recall_at_k: 0.4137,
    common_484_tier2_hit_at_k: 0.7459,
    common_484_tier2_mrr: 0.4747,
  },
  retrieval_pilot_20: {
    strategy_broad_evaluated: 17,
    strategy_tier2_recall_at_k: 0.46,
    strategy_tier2_hit_at_k: 0.76,
    strategy_tier2_mrr: 0.54,
    common_14_tier2_recall_at_k: 0.42,
    common_14_tier2_hit_at_k: 0.78,
    common_14_tier2_mrr: 0.55,
  },
  context_packing_pilot_20: {
    mean_packed_chunks: 4.9,
    mean_context_tokens_estimate: 1440.2,
    questions_with_budget_truncation: 2,
  },
  answer_evaluation: {
    mean_em: em,
    mean_f1: f1,
    mean_precision: f1 - 0.01,
    mean_recall: f1 + 0.05,
    by_answer_type: {},
  },
  latency_ms: { mean_retrieval_ms: 38.8, mean_generation_ms: 5953, mean_total_ms: 5992 },
  generation_token_usage: {
    api_calls_with_usage: 20,
    total_prompt_tokens: 36487,
    total_candidates_tokens: 1382,
    total_tokens: 37869,
  },
  faithfulness_sample_5: {
    sample_count: 5,
    valid_count: 5,
    mean_faithfulness_score: 1.0,
    mean_relevance_score: 1.0,
    verdict_distribution: { FAITHFUL: 5, PARTIALLY_FAITHFUL: 0, UNFAITHFUL: 0 },
    judge_total_tokens: 9995,
  },
});

const fixedCfg = makeCfg("ofat_fixed_hybrid_all_MiniLM_L6_v2_k5", "fixed", "hybrid", 5, 0.3861, 0.3);
const baseCfg = makeCfg("ofat_section_aware_hybrid_all_MiniLM_L6_v2_k5", "section_aware", "hybrid", 5, 0.3619, 0.25);

const mockDashboard: Step52DashboardResponse = {
  schema_version: "step5_2_dashboard_v1",
  generated_at_utc: "2026-12-06T18:16:16Z",
  overview: {
    total_ofat_configurations: 10,
    completed_configurations: 10,
    generation_cohort_size: 20,
    full_retrieval_corpus_size: 606,
    common_single_chunk_broad_cohort_606: 484,
    common_single_chunk_broad_cohort_20: 14,
    supplementary_semantic_fragmented_cohort: 70,
    generator_and_judge_model: "gemini-3.5-flash-lite",
    cumulative_tokens: { generation_tokens: 332432, judge_tokens: 94410, combined_tokens: 426842 },
    bulk_experiments_auto_start: false,
  },
  configurations: [fixedCfg, baseCfg],
  groups_comparison: {
    group_A_chunking_strategy: [fixedCfg, baseCfg],
    group_B_retrieval_method: [baseCfg],
    group_C_top_k: [baseCfg],
    group_D_embedding_hybrid: [baseCfg],
    group_D_embedding_dense_control: [],
  },
  cross_dimensional_relationships: {
    descriptive_note: "Descriptive only",
    pearson_r_pilot_common14_recall_vs_mean_f1: 0.5638,
    pearson_r_context_tokens_vs_mean_f1: 0.3726,
    pearson_r_prompt_tokens_vs_mean_f1: 0.3258,
    pearson_r_total_latency_ms_vs_mean_f1: -0.3822,
    per_config_tradeoff_matrix: [],
  },
  rankings: {},
  dense_retrieval_bugfix_impact: {
    available: true,
    root_cause_summary: "Cached per-paper IDSelectorArray fix.",
    configs: [
      {
        config_id: "ofat_section_aware_dense_all_MiniLM_L6_v2_k5",
        retrieval_method: "dense",
        chunking_strategy: "section_aware",
        embedding_model: "all-MiniLM-L6-v2",
        top_k: 5,
        full_606_before: { tier2_recall_at_k: 0.0163, tier2_hit_at_k: 0.0705, tier2_mrr: 0.0654, mean_retrieval_latency_ms: 9.9 },
        full_606_after: { tier2_recall_at_k: 0.2703, tier2_hit_at_k: 0.566, tier2_mrr: 0.3195, mean_retrieval_latency_ms: 9.0 },
        full_606_delta: { tier2_recall_at_k: 0.254, tier2_hit_at_k: 0.4955, tier2_mrr: 0.2541 },
        pilot_20_before_hit_at_k: 0.0588,
        pilot_20_after_hit_at_k: 0.5882,
      },
    ],
  },
  historical_progression: { step5_1: { experiment_id: baseCfg.experiment_id, mean_em: 0.25, mean_f1: 0.3619 } },
  hypothesis_verification: [{ hypothesis: "H3: Top-K scaling", verdict: "supported", evidence: "Monotonic recall increase" }],
  human_validation: { status: "pending_human_labels", blind_protocol: true, total_exported_samples: 20, genuine_human_labels_submitted: 0, agreement: null },
  research_limitations: [{ id: "L1", title: "606q vs 20q cohort", detail: "Different evaluation scales" }],
};

const mockPapers: PaginatedPapersResponse = {
  total: 2,
  page: 1,
  page_size: 20,
  total_pages: 1,
  items: [
    {
      paper_id: "1804.05918",
      title: "Modeling Paragraph-Level Discourse Relations",
      abstract_preview: "We propose a paragraph-level Bi-LSTM CRF...",
      split: "test",
      question_count: 1,
      metadata: {},
    },
    {
      paper_id: "1909.00001",
      title: "Neural Dialogue State Tracking",
      abstract_preview: "We study hierarchical dialogue tracking...",
      split: "dev",
      question_count: 1,
      metadata: {},
    },
  ],
};

const mockPaperDetail: PaperDetailResponse = {
  paper_id: "1804.05918",
  title: "Modeling Paragraph-Level Discourse Relations",
  abstract: "Full scientific abstract text here.",
  split: "test",
  metadata: { total_sections: 1 },
  full_sections: [{ section_name: "Introduction", paragraphs: ["Discourse parsing is important."] }],
  question_count: 1,
  chunk_counts_by_strategy: { fixed: 20, section_aware: 24, semantic: 60 },
};

const mockQuestionsPaper1: PaperQuestionsResponse = {
  paper_id: "1804.05918",
  paper_title: "Modeling Paragraph-Level Discourse Relations",
  total_questions: 1,
  questions: [
    {
      question_id: "q_test_1",
      paper_id: "1804.05918",
      question_text: "What neural architecture is used?",
      question_type: "extractive",
      ground_truths: [{ answer_id: "a1", reference_answer: "Bi-LSTM CRF", answer_type: "extractive", is_answerable: true, gold_evidence_spans: [] }],
    },
  ],
};

const mockQuestionsPaper2: PaperQuestionsResponse = {
  paper_id: "1909.00001",
  paper_title: "Neural Dialogue State Tracking",
  total_questions: 1,
  questions: [
    {
      question_id: "q_test_2",
      paper_id: "1909.00001",
      question_text: "How is dialogue context encoded?",
      question_type: "abstractive",
      ground_truths: [{ answer_id: "a2", reference_answer: "Hierarchical RNN", answer_type: "abstractive", is_answerable: true, gold_evidence_spans: [] }],
    },
  ],
};

function installAllMocks() {
  vi.spyOn(apiClient, "getHealth").mockResolvedValue(mockHealth);
  vi.spyOn(apiClient, "getConfig").mockResolvedValue(mockConfig);
  vi.spyOn(apiClient, "getCorpusStats").mockResolvedValue(mockStats);
  vi.spyOn(apiClient, "getDashboard").mockResolvedValue(mockDashboard);
  vi.spyOn(apiClient, "getPapers").mockResolvedValue(mockPapers);
  vi.spyOn(apiClient, "getPaperDetail").mockResolvedValue(mockPaperDetail);
  vi.spyOn(apiClient, "getPaperQuestions").mockImplementation(async (pid: string) =>
    pid === "1909.00001" ? mockQuestionsPaper2 : mockQuestionsPaper1
  );
  vi.spyOn(apiClient, "getRetrievalBenchmarks").mockResolvedValue({
    frozen_step4_1_matrix: { total_benchmark_questions: 606, configurations: {} },
    supplementary_multichunk_diagnostic: null,
    ofat_corrected_retrieval: {},
  });
  vi.spyOn(apiClient, "getRetrievalComparisons").mockResolvedValue({
    cohort_summary: { full_corpus_questions: 606 },
    groups_comparison: mockDashboard.groups_comparison,
    full_606_tables_by_group: {},
    pilot_20_tables_by_group: {},
    dense_retrieval_bugfix_impact: mockDashboard.dense_retrieval_bugfix_impact,
  });
  vi.spyOn(apiClient, "getAnswerBenchmarks").mockResolvedValue({
    step4_2_answer_benchmark_matrix: {
      benchmarks: {
        human_inter_annotator_agreement: {
          overall: { mean_em: 0.2444, mean_f1: 0.4523, mean_precision: 0.44, mean_recall: 0.49 },
        },
      },
    },
    historical_progression: mockDashboard.historical_progression,
    ofat_answer_evaluation_by_config: [fixedCfg, baseCfg],
  });
  vi.spyOn(apiClient, "getExperiments").mockResolvedValue({
    total_experiments: 1,
    experiments: [
      {
        experiment_id: baseCfg.experiment_id,
        experiment_name: "Baseline",
        created_at: "2026-12-06T00:00:00Z",
        chunking_strategy: "section_aware",
        chunk_size: 512,
        chunk_overlap: 50,
        retrieval_method: "hybrid",
        embedding_model: "all-MiniLM-L6-v2",
        top_k: 5,
        generator_model: "gemini-3.5-flash-lite",
        status: "completed",
        notes: null,
        metrics_summary: null,
      },
    ],
  });
  vi.spyOn(apiClient, "getExperimentResults").mockResolvedValue({
    experiment_id: baseCfg.experiment_id,
    experiment_name: "Baseline",
    total: 1,
    page: 1,
    page_size: 10,
    total_pages: 1,
    items: [
      {
        result_id: "res_1",
        experiment_id: baseCfg.experiment_id,
        question_id: "q_test_1",
        paper_id: "1804.05918",
        question_text: "What neural architecture is used?",
        question_type: "extractive",
        retrieved_chunk_ids: ["1804.05918_section_0001"],
        recall_at_1: 1,
        recall_at_3: 1,
        recall_at_5: 1,
        recall_at_10: 1,
        reciprocal_rank: 1,
        generated_answer: "Bi-LSTM CRF",
        reference_answers: ["Bi-LSTM CRF"],
        exact_match: 1,
        token_f1: 1,
        faithfulness_score: 1,
        faithfulness_rationale: "Supported by passage.",
        execution_note: null,
      },
    ],
  });
  vi.spyOn(apiClient, "getSavedFaithfulness").mockResolvedValue({
    total_experiments_with_faithfulness: 1,
    experiments: [
      {
        experiment_id: baseCfg.experiment_id,
        sample_count: 5,
        valid_count: 5,
        judge_model: "gemini-3.5-flash-lite",
        token_usage: { total_tokens: 9995 },
        summary: {
          total_records: 5,
          valid_evaluated_count: 5,
          failed_count: 0,
          mean_faithfulness_score: 1,
          mean_relevance_score: 1,
          verdict_distribution: { FAITHFUL: 5, PARTIALLY_FAITHFUL: 0, UNFAITHFUL: 0 },
        },
        results: [
          {
            question_id: "q_test_1",
            paper_id: "1804.05918",
            chunk_ids: ["1804.05918_section_0001"],
            retrieval_config: {},
            faithfulness_verdict: "FAITHFUL",
            faithfulness_score: 1,
            relevance_score: 1,
            relevance_verdict: "RELEVANT",
            supported_claims: ["Uses Bi-LSTM CRF"],
            unsupported_claims: [],
            supporting_evidence_ids: ["1804.05918_section_0001"],
            brief_justification: "Directly supported.",
            judge_model: "gemini-3.5-flash-lite",
            judge_provider: "gemini",
            prompt_version: "1.0",
            evaluation_mode: "real",
            evaluation_status: "completed",
            execution_time_seconds: 1.1,
            is_valid: true,
          },
        ],
      },
    ],
  });
}

describe("ResearchQA Scholar Desk Integration Suite", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    installAllMocks();
  });

  it("navigates across all 7 simplified Scholar Desk pages cleanly", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText("175")).toBeInTheDocument());
    expect(screen.getByText("606")).toBeInTheDocument();
    expect(screen.getByText("18,028")).toBeInTheDocument();
    expect(screen.getByText("ResearchQA")).toBeInTheDocument();

    // Duplicate OFAT table and Human Validation nav link must not appear on Overview
    expect(screen.queryByText(/Controlled OFAT Experiment Matrix/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Human Validation/i })).not.toBeInTheDocument();

    const routes: Array<[string, string]> = [
      ["Ask Research AI", "1\\. Paper & Question Selection"],
      ["Corpus", "Modeling Paragraph-Level Discourse Relations"],
      ["Retrieval", "Interactive Evidence Retrieval"],
      ["Answers", "Individual Answer Comparisons"],
      [
        "Faithfulness",
        "Gemini was used for both generation and judging\\. Ratings are automated and not independently human-verified\\.",
      ],
      ["Experiments", "Side-by-Side Configuration Comparator"],
    ];

    for (const [navLabel, expectedText] of routes) {
      const links = screen.getAllByRole("link", { name: new RegExp(`^${navLabel}$`, "i") });
      fireEvent.click(links[0]);
      await waitFor(() => expect(screen.getByText(new RegExp(expectedText, "i"))).toBeInTheDocument());
    }
  });

  it("redirects legacy /human-validation to simplified Faithfulness page without large banners", async () => {
    render(
      <MemoryRouter initialEntries={["/human-validation"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() =>
      expect(
        screen.getByText(
          /Gemini was used for both generation and judging\. Ratings are automated and not independently human-verified\./i
        )
      ).toBeInTheDocument()
    );
    expect(screen.queryByText(/Self-Evaluation Bias/i)).not.toBeInTheDocument();
  });

  it("handles offline extractive QA submission and collapses telemetry/faithfulness", async () => {
    const ragSpy = vi.spyOn(apiClient, "askQuestion").mockResolvedValue({
      question_id: "q_test_1",
      is_benchmark_question: true,
      has_ground_truth: true,
      question_text: "What neural architecture is used?",
      paper_id: "1804.05918",
      paper_title: "Modeling Paragraph-Level Discourse Relations",
      chunking_strategy: "fixed",
      retrieval_method: "hybrid",
      embedding_model: "all-MiniLM-L6-v2",
      top_k: 5,
      max_context_tokens: 1800,
      generation_mode: "extractive_baseline",
      generator_model: "lexical_sentence_extractive_v1",
      generated_answer: "We propose a paragraph-level Bi-LSTM CRF [E1].",
      is_abstention: false,
      execution_status: "completed",
      evidence_citations: [{ evidence_id: "E1", chunk_id: "1804.05918_fixed_0001" }],
      invalid_citations_filtered: [],
      retrieved_chunks: [
        {
          chunk_id: "1804.05918_fixed_0001",
          evidence_id: "E1",
          paper_id: "1804.05918",
          rank: 1,
          score: 0.032,
          truncated: false,
          content: "Chunk content.",
        },
      ],
      context_token_count_estimate: 300,
      retrieval_latency_ms: 15,
      generation_latency_ms: 2,
      total_latency_ms: 17,
      token_usage: { total_tokens: 0 },
      faithfulness_evaluated: false,
    } as RAGQuestionResponse);

    const judgeSpy = vi.spyOn(apiClient, "evaluateFaithfulness");

    render(
      <MemoryRouter initialEntries={["/ask"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByLabelText("Scientific Question")).toBeInTheDocument());
    await waitFor(() =>
      expect((screen.getByLabelText("Selected Paper") as HTMLSelectElement).value).toBe("1804.05918")
    );
    fireEvent.change(screen.getByLabelText("Scientific Question"), {
      target: { value: "What neural architecture is used?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Run RAG Pipeline/i }));

    await waitFor(() =>
      expect(screen.getByText(/We propose a paragraph-level Bi-LSTM CRF/i)).toBeInTheDocument()
    );
    expect(screen.getByText(/Latency, Token Usage & Advanced Diagnostics/i)).toBeInTheDocument();
    expect(ragSpy).toHaveBeenCalledTimes(1);
    expect(judgeSpy).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Embedding"), {
      target: { value: "BAAI/bge-small-en-v1.5" },
    });
    expect(screen.getByText(/Unsupported combination:/i)).toBeInTheDocument();
  });

  it("renders error alert on backend failure and recovers on retry", async () => {
    const dashSpy = vi
      .spyOn(apiClient, "getDashboard")
      .mockRejectedValueOnce(new ApiError("Backend unreachable", { isNetworkError: true }))
      .mockResolvedValueOnce(mockDashboard);

    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByRole("alert")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));
    await waitFor(() => expect(screen.getByText("175")).toBeInTheDocument());
    expect(dashSpy).toHaveBeenCalledTimes(2);
  });

  it("restores benchmark question dropdown on Retrieval page, clears stale state on paper change, and avoids Gemini", async () => {
    const retSpy = vi.spyOn(apiClient, "retrieveOnly").mockResolvedValue({
      query: "What neural architecture is used?",
      paper_id: "1804.05918",
      chunking_strategy: "section_aware",
      retrieval_method: "hybrid",
      embedding_model: "all-MiniLM-L6-v2",
      top_k: 5,
      retrieval_latency_ms: 12.5,
      candidates_count: 1,
      candidates: [
        {
          chunk_id: "c_ret_1",
          paper_id: "1804.05918",
          section_title: "Method",
          rank: 1,
          score: 0.04,
          truncated: false,
          content: "Baseline text",
        },
      ],
    } as RetrieveEvidenceResponse);
    const askSpy = vi.spyOn(apiClient, "askQuestion");

    render(
      <MemoryRouter initialEntries={["/retrieval"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    // Wait for first paper's benchmark question to populate dropdown and query input
    await waitFor(() =>
      expect((screen.getByLabelText("Retrieval query") as HTMLInputElement).value).toBe(
        "What neural architecture is used?"
      )
    );

    fireEvent.click(screen.getByRole("button", { name: /Retrieve Evidence/i }));
    await waitFor(() => expect(screen.getByText(/c_ret_1/i)).toBeInTheDocument());
    expect(retSpy).toHaveBeenCalledTimes(1);
    expect(askSpy).not.toHaveBeenCalled();

    // Switching papers clears stale retrieval result and loads the second paper's question
    fireEvent.change(screen.getByLabelText("Paper"), {
      target: { value: "1909.00001" },
    });
    expect(screen.queryByText(/c_ret_1/i)).not.toBeInTheDocument();
    await waitFor(() =>
      expect((screen.getByLabelText("Retrieval query") as HTMLInputElement).value).toBe(
        "How is dialogue context encoded?"
      )
    );

    // Switching to Custom question clears input for custom entry
    fireEvent.change(screen.getByLabelText(/Benchmark Question/i), {
      target: { value: "__custom__" },
    });
    expect((screen.getByLabelText("Retrieval query") as HTMLInputElement).value).toBe("");
  });
});
