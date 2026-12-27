// Typed TypeScript interfaces matching the FastAPI backend (Step 6.1 OpenAPI schemas).

export interface EmbeddingModelReadiness {
  embedding_model: string;
  supported_chunking_strategies: string[];
  built_indices: Record<string, boolean>;
}

export interface HealthStatusResponse {
  status: "ok" | "degraded";
  environment: string;
  database_available: boolean;
  database_counts: {
    papers: number;
    questions: number;
    chunks: number;
    experiments: number;
  };
  embeddings_and_indices: EmbeddingModelReadiness[];
  generator_providers: {
    configured_provider: string;
    extractive_offline: { available: boolean };
    gemini: {
      available: boolean;
      default_model: string;
      min_interval_seconds: number;
    };
    groq: { available: boolean };
  };
  gemini_rate_limit_min_interval_seconds: number;
  bulk_experiments_auto_start: boolean;
}

export interface ConfigMetadataResponse {
  environment: string;
  supported_chunking_strategies: string[];
  supported_retrieval_methods: string[];
  supported_embedding_models: string[];
  embedding_chunking_matrix: Record<string, string[]>;
  supported_generation_modes: string[];
  default_embedding_model: string;
  default_generation_mode: string;
  default_gemini_model: string;
  gemini_configured: boolean;
  groq_configured: boolean;
  gemini_min_interval_seconds: number;
  default_top_k: number;
  max_top_k: number;
  default_max_context_tokens: number;
  bulk_experiments_auto_start: boolean;
}

export interface CorpusStatsResponse {
  total_papers: number;
  total_questions: number;
  total_ground_truths: number;
  total_chunks: number;
  chunks_by_strategy: Record<string, number>;
  questions_by_type: Record<string, number>;
  papers_by_split: Record<string, number>;
  total_experiments: number;
  completed_experiments: number;
}

export interface PaperSummary {
  paper_id: string;
  title: string;
  abstract_preview: string;
  split: string;
  question_count: number;
  metadata: Record<string, unknown>;
  created_at?: string | null;
}

export interface PaginatedPapersResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: PaperSummary[];
}

export interface PaperSection {
  section_name?: string;
  section_index?: number;
  paragraphs?: string[];
}

export interface PaperDetailResponse {
  paper_id: string;
  title: string;
  abstract: string;
  split: string;
  metadata: Record<string, unknown>;
  full_sections: PaperSection[];
  question_count: number;
  chunk_counts_by_strategy: Record<string, number>;
}

export interface GroundTruthItem {
  answer_id: string;
  reference_answer: string;
  answer_type: string;
  is_answerable: boolean;
  gold_evidence_spans: Array<Record<string, unknown>>;
}

export interface BenchmarkQuestionItem {
  question_id: string;
  paper_id: string;
  question_text: string;
  question_type: string;
  ground_truths: GroundTruthItem[];
}

export interface PaperQuestionsResponse {
  paper_id: string;
  paper_title: string;
  total_questions: number;
  questions: BenchmarkQuestionItem[];
}

export interface RetrievedEvidenceChunkItem {
  evidence_id?: string | null;
  chunk_id: string;
  paper_id: string;
  section_title?: string | null;
  rank: number;
  score: number;
  token_count_estimate?: number | null;
  truncated: boolean;
  content: string;
  is_gold_evidence?: boolean | null;
  match_type?: string | null;
}

export interface CitationItem {
  evidence_id: string;
  chunk_id: string;
}

export interface RetrieveEvidenceRequest {
  query: string;
  paper_id: string;
  chunking_strategy: string;
  retrieval_method: string;
  embedding_model: string;
  top_k: number;
  question_id?: string | null;
}

export interface RetrieveEvidenceResponse {
  query: string;
  paper_id: string;
  chunking_strategy: string;
  retrieval_method: string;
  embedding_model: string;
  top_k: number;
  retrieval_latency_ms: number;
  candidates_count: number;
  candidates: RetrievedEvidenceChunkItem[];
  retrieval_metrics?: Record<string, unknown> | null;
}

export interface RAGQuestionRequest {
  question_text: string;
  paper_id: string;
  question_id?: string | null;
  chunking_strategy: string;
  retrieval_method: string;
  embedding_model: string;
  top_k: number;
  max_context_tokens: number;
  generation_mode: "extractive" | "gemini";
  generator_model?: string | null;
  temperature: number;
}

export interface TokenUsage {
  prompt_tokens?: number;
  candidates_tokens?: number;
  total_tokens?: number;
}

export interface RAGQuestionResponse {
  question_id?: string | null;
  is_benchmark_question: boolean;
  has_ground_truth: boolean;
  question_text: string;
  paper_id: string;
  paper_title: string;
  chunking_strategy: string;
  retrieval_method: string;
  embedding_model: string;
  top_k: number;
  max_context_tokens: number;
  generation_mode: string;
  generator_model: string;
  generated_answer: string;
  is_abstention: boolean;
  execution_status: string;
  evidence_citations: CitationItem[];
  invalid_citations_filtered: string[];
  retrieved_chunks: RetrievedEvidenceChunkItem[];
  context_token_count_estimate: number;
  retrieval_latency_ms: number;
  generation_latency_ms: number;
  total_latency_ms: number;
  token_usage?: TokenUsage | null;
  retrieval_evaluation?: Record<string, unknown> | null;
  answer_evaluation?: {
    evaluated: boolean;
    exact_match?: number | null;
    f1?: number | null;
    precision?: number | null;
    recall?: number | null;
    primary_answer_type?: string | null;
    abstention_canonicalized?: boolean;
    evaluated_prediction?: string;
    num_annotators?: number;
  } | null;
  faithfulness_evaluated: boolean;
  note?: string | null;
}

export interface FaithfulnessEvalResult {
  question_id: string;
  paper_id?: string | null;
  chunk_ids: string[];
  retrieval_config: Record<string, unknown>;
  faithfulness_verdict: string;
  faithfulness_score: number;
  relevance_score: number;
  relevance_verdict: string;
  supported_claims: string[];
  unsupported_claims: string[];
  supporting_evidence_ids: string[];
  brief_justification: string;
  judge_model: string;
  judge_provider: string;
  prompt_version: string;
  evaluation_mode: string;
  evaluation_status: string;
  execution_time_seconds: number;
  token_usage?: TokenUsage | null;
  is_valid: boolean;
  error_message?: string | null;
}

export interface SavedFaithfulnessExperiment {
  experiment_id: string;
  controlled_config?: Record<string, unknown> | null;
  sample_count: number;
  valid_count: number;
  judge_model: string;
  token_usage?: TokenUsage & { api_calls_with_usage?: number };
  summary: {
    total_records: number;
    valid_evaluated_count: number;
    failed_count: number;
    mean_faithfulness_score: number;
    mean_relevance_score: number;
    verdict_distribution: Record<string, number>;
  };
  results: FaithfulnessEvalResult[];
}

export interface DashboardConfigRecord {
  config_id: string;
  experiment_id: string;
  experiment_groups: string[];
  is_baseline: boolean;
  chunking_strategy: string;
  retrieval_method: string;
  embedding_model: string;
  top_k: number;
  max_context_tokens: number;
  notes: string;
  status: string;
  execution_counts: {
    requested_questions: number;
    total_evaluated_questions: number;
    answered_completed_count: number;
    abstained_count: number;
    generation_failed_count: number;
    budget_stopped_count: number;
    abstention_detail?: {
      unanswerable_question_count: number;
      unanswerable_correctly_abstained: number;
      unanswerable_abstention_accuracy: number | null;
      answerable_question_count: number;
      false_abstention_on_answerable: number;
      false_abstention_rate_on_answerable: number | null;
    };
  };
  retrieval_full_606: {
    strategy_broad_evaluated: number;
    strategy_tier2_recall_at_k: number;
    strategy_tier2_hit_at_k: number;
    strategy_tier2_mrr: number;
    common_484_tier2_recall_at_k: number;
    common_484_tier2_hit_at_k: number;
    common_484_tier2_mrr: number;
  };
  retrieval_pilot_20: {
    strategy_broad_evaluated: number;
    strategy_tier2_recall_at_k: number;
    strategy_tier2_hit_at_k: number;
    strategy_tier2_mrr: number;
    common_14_tier2_recall_at_k: number;
    common_14_tier2_hit_at_k: number;
    common_14_tier2_mrr: number;
  };
  context_packing_pilot_20: {
    mean_packed_chunks: number;
    mean_context_tokens_estimate: number;
    questions_with_budget_truncation: number;
  };
  answer_evaluation: {
    mean_em: number;
    mean_f1: number;
    mean_precision: number;
    mean_recall: number;
    by_answer_type: Record<
      string,
      {
        question_count: number;
        percentage_of_total: number;
        mean_em: number;
        mean_f1: number;
        mean_precision: number;
        mean_recall: number;
      }
    >;
  };
  latency_ms: {
    mean_retrieval_ms: number;
    mean_generation_ms: number;
    mean_total_ms: number;
  };
  generation_token_usage: {
    api_calls_with_usage: number;
    total_prompt_tokens: number;
    total_candidates_tokens: number;
    total_tokens: number;
  };
  faithfulness_sample_5: {
    sample_count: number | null;
    valid_count: number | null;
    mean_faithfulness_score: number | null;
    mean_relevance_score: number | null;
    verdict_distribution: Record<string, number> | null;
    judge_total_tokens: number | null;
  };
}

export interface Step52DashboardResponse {
  schema_version: string;
  generated_at_utc: string;
  overview: {
    total_ofat_configurations: number;
    completed_configurations: number;
    generation_cohort_size: number;
    full_retrieval_corpus_size: number;
    common_single_chunk_broad_cohort_606: number;
    common_single_chunk_broad_cohort_20: number;
    supplementary_semantic_fragmented_cohort: number;
    generator_and_judge_model: string;
    cumulative_tokens: {
      generation_tokens: number;
      judge_tokens: number;
      combined_tokens: number;
    };
    bulk_experiments_auto_start: boolean;
  };
  configurations: DashboardConfigRecord[];
  groups_comparison: {
    group_A_chunking_strategy: DashboardConfigRecord[];
    group_B_retrieval_method: DashboardConfigRecord[];
    group_C_top_k: DashboardConfigRecord[];
    group_D_embedding_hybrid: DashboardConfigRecord[];
    group_D_embedding_dense_control: DashboardConfigRecord[];
  };
  cross_dimensional_relationships: {
    descriptive_note: string;
    pearson_r_pilot_common14_recall_vs_mean_f1: number | null;
    pearson_r_context_tokens_vs_mean_f1: number | null;
    pearson_r_prompt_tokens_vs_mean_f1: number | null;
    pearson_r_total_latency_ms_vs_mean_f1: number | null;
    per_config_tradeoff_matrix: Array<Record<string, unknown>>;
  };
  rankings: Record<
    string,
    Array<{
      rank: number;
      config_id: string;
      metric_value: number;
      mean_f1: number;
      mean_em: number;
      full606_common484_recall_at_k: number;
      mean_context_tokens_estimate: number;
      total_tokens: number;
    }>
  >;
  dense_retrieval_bugfix_impact: {
    available: boolean;
    root_cause_summary?: string;
    configs: Array<{
      config_id: string;
      retrieval_method: string;
      chunking_strategy: string;
      embedding_model: string;
      top_k: number;
      full_606_before: {
        tier2_recall_at_k: number;
        tier2_hit_at_k: number;
        tier2_mrr: number;
        mean_retrieval_latency_ms: number;
      };
      full_606_after: {
        tier2_recall_at_k: number;
        tier2_hit_at_k: number;
        tier2_mrr: number;
        mean_retrieval_latency_ms: number;
      };
      full_606_delta: {
        tier2_recall_at_k: number;
        tier2_hit_at_k: number;
        tier2_mrr: number;
      };
      pilot_20_before_hit_at_k: number | null;
      pilot_20_after_hit_at_k: number | null;
    }>;
  };
  historical_progression: Record<string, Record<string, unknown>>;
  hypothesis_verification: Array<{
    hypothesis: string;
    verdict: string;
    evidence: string;
  }>;
  human_validation: {
    status: string;
    blind_protocol: boolean;
    total_exported_samples: number;
    genuine_human_labels_submitted: number;
    agreement: Record<string, unknown> | null;
  };
  research_limitations: Array<{
    id: string;
    title: string;
    detail: string;
  }>;
}

export interface ExperimentListItem {
  experiment_id: string;
  experiment_name: string;
  created_at: string;
  chunking_strategy: string;
  chunk_size: number;
  chunk_overlap: number;
  retrieval_method: string;
  embedding_model: string | null;
  top_k: number;
  generator_model: string;
  status: string;
  notes: string | null;
  metrics_summary: Record<string, unknown> | null;
}

export interface ExperimentResultRow {
  result_id: string;
  experiment_id: string;
  question_id: string;
  paper_id: string | null;
  question_text: string | null;
  question_type: string | null;
  retrieved_chunk_ids: string[];
  recall_at_1: number;
  recall_at_3: number;
  recall_at_5: number;
  recall_at_10: number;
  reciprocal_rank: number;
  generated_answer: string | null;
  reference_answers: string[];
  exact_match: number;
  token_f1: number;
  faithfulness_score: number | null;
  faithfulness_rationale: string | null;
  execution_note: string | null;
}

export interface ExperimentResultsPageResponse {
  experiment_id: string;
  experiment_name: string;
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: ExperimentResultRow[];
}
