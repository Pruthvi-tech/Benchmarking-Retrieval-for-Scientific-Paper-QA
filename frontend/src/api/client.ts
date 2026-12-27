import type {
  ConfigMetadataResponse,
  CorpusStatsResponse,
  ExperimentListItem,
  ExperimentResultsPageResponse,
  FaithfulnessEvalResult,
  HealthStatusResponse,
  PaginatedPapersResponse,
  PaperDetailResponse,
  PaperQuestionsResponse,
  RAGQuestionRequest,
  RAGQuestionResponse,
  RetrieveEvidenceRequest,
  RetrieveEvidenceResponse,
  SavedFaithfulnessExperiment,
  Step52DashboardResponse,
} from "../types/api";

export const API_BASE_URL: string = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api/v1"
).replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  detail: string;
  isNetworkError: boolean;
  isAborted: boolean;

  constructor(
    message: string,
    opts: { status?: number; detail?: string; isNetworkError?: boolean; isAborted?: boolean } = {}
  ) {
    super(message);
    this.name = "ApiError";
    this.status = opts.status ?? 0;
    this.detail = opts.detail ?? message;
    this.isNetworkError = opts.isNetworkError ?? false;
    this.isAborted = opts.isAborted ?? false;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const url = `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
  const headers: Record<string, string> = {
    ...(init.body ? { "Content-Type": "application/json" } : {}),
    ...(init.headers as Record<string, string> | undefined),
  };

  let response: Response;
  try {
    response = await fetch(url, { ...init, headers });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError("Request was cancelled.", { isAborted: true });
    }
    throw new ApiError(
      "Unable to reach the FastAPI backend. Ensure Uvicorn is running at " + API_BASE_URL,
      { status: 0, isNetworkError: true }
    );
  }

  let payload: unknown = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
  } else {
    const txt = await response.text().catch(() => "");
    payload = txt ? { detail: txt } : null;
  }

  if (!response.ok) {
    const detail =
      (payload && typeof payload === "object" && "detail" in payload
        ? String((payload as { detail: unknown }).detail)
        : null) || `Request failed with status ${response.status}`;

    if (response.status === 429) {
      throw new ApiError(
        `Gemini API quota or rate limit reached (HTTP 429): ${detail}. You can switch to Offline Extractive mode or retry after 6.05s.`,
        { status: 429, detail }
      );
    }
    if (response.status === 400 || response.status === 422) {
      throw new ApiError(`Validation Error (${response.status}): ${detail}`, {
        status: response.status,
        detail,
      });
    }
    throw new ApiError(detail, { status: response.status, detail });
  }

  return payload as T;
}

export const apiClient = {
  getHealth(signal?: AbortSignal) {
    return request<HealthStatusResponse>("/health", { signal });
  },

  getConfig(signal?: AbortSignal) {
    return request<ConfigMetadataResponse>("/config", { signal });
  },

  getCorpusStats(signal?: AbortSignal) {
    return request<CorpusStatsResponse>("/corpus/stats", { signal });
  },

  getPapers(
    params: { page?: number; pageSize?: number; search?: string; split?: string },
    signal?: AbortSignal
  ) {
    const q = new URLSearchParams();
    q.set("page", String(params.page ?? 1));
    q.set("page_size", String(params.pageSize ?? 20));
    if (params.search && params.search.trim()) q.set("search", params.search.trim());
    if (params.split && params.split.trim()) q.set("split", params.split.trim());
    return request<PaginatedPapersResponse>(`/corpus/papers?${q.toString()}`, { signal });
  },

  getPaperDetail(paperId: string, signal?: AbortSignal) {
    return request<PaperDetailResponse>(`/corpus/papers/${encodeURIComponent(paperId)}`, {
      signal,
    });
  },

  getPaperQuestions(paperId: string, signal?: AbortSignal) {
    return request<PaperQuestionsResponse>(
      `/corpus/papers/${encodeURIComponent(paperId)}/questions`,
      { signal }
    );
  },

  askQuestion(body: RAGQuestionRequest, signal?: AbortSignal) {
    return request<RAGQuestionResponse>("/qa/ask", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    });
  },

  retrieveOnly(body: RetrieveEvidenceRequest, signal?: AbortSignal) {
    return request<RetrieveEvidenceResponse>("/retrieval/search", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    });
  },

  getRetrievalBenchmarks(signal?: AbortSignal) {
    return request<{
      frozen_step4_1_matrix: Record<string, unknown>;
      supplementary_multichunk_diagnostic: Record<string, unknown> | null;
      ofat_corrected_retrieval: Record<string, unknown>;
    }>("/retrieval/benchmarks", { signal });
  },

  getRetrievalComparisons(signal?: AbortSignal) {
    return request<{
      cohort_summary: Record<string, number>;
      groups_comparison: Step52DashboardResponse["groups_comparison"];
      full_606_tables_by_group: Record<string, Array<Record<string, unknown>>>;
      pilot_20_tables_by_group: Record<string, Array<Record<string, unknown>>>;
      dense_retrieval_bugfix_impact: Step52DashboardResponse["dense_retrieval_bugfix_impact"];
    }>("/retrieval/comparisons", { signal });
  },

  getAnswerBenchmarks(signal?: AbortSignal) {
    return request<{
      step4_2_answer_benchmark_matrix: Record<string, unknown>;
      historical_progression: Step52DashboardResponse["historical_progression"];
      ofat_answer_evaluation_by_config: Array<{
        config_id: string;
        experiment_id: string;
        chunking_strategy: string;
        retrieval_method: string;
        embedding_model: string;
        top_k: number;
        execution_counts: Record<string, unknown>;
        answer_evaluation: {
          mean_em: number;
          mean_f1: number;
          mean_precision: number;
          mean_recall: number;
          by_answer_type: Record<string, { question_count: number; mean_em: number; mean_f1: number }>;
        };
      }>;
    }>("/evaluation/answers/benchmarks", { signal });
  },

  scoreAnswer(
    body: {
      predicted_answer: string;
      question_id?: string | null;
      is_abstention?: boolean;
      custom_reference_answer?: string | null;
      custom_answer_type?: string;
    },
    signal?: AbortSignal
  ) {
    return request<{
      has_ground_truth: boolean;
      evaluation_source: "benchmark_ground_truth" | "custom_reference" | "no_ground_truth";
      exact_match: number | null;
      f1: number | null;
      precision: number | null;
      recall: number | null;
      primary_answer_type: string | null;
      best_reference_answer: string | null;
      message: string;
    }>("/evaluation/answers/score", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    });
  },

  getSavedFaithfulness(experimentId?: string, signal?: AbortSignal) {
    const q = experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}` : "";
    return request<{
      total_experiments_with_faithfulness: number;
      experiments: SavedFaithfulnessExperiment[];
    }>(`/faithfulness/saved${q}`, { signal });
  },

  evaluateFaithfulness(
    body: {
      question_id?: string;
      paper_id?: string | null;
      question_text: string;
      generated_answer: string;
      retrieved_passages: Array<{
        chunk_id: string;
        paper_id?: string | null;
        section_title?: string | null;
        content: string;
        rank?: number;
        score?: number;
      }>;
      retrieval_config?: Record<string, unknown>;
      judge_provider?: "gemini" | "mock";
    },
    signal?: AbortSignal
  ) {
    return request<FaithfulnessEvalResult>("/faithfulness/evaluate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    });
  },

  getExperiments(signal?: AbortSignal) {
    return request<{ total_experiments: number; experiments: ExperimentListItem[] }>(
      "/experiments",
      { signal }
    );
  },

  getExperimentResults(
    experimentId: string,
    params: { page?: number; pageSize?: number; questionType?: string } = {},
    signal?: AbortSignal
  ) {
    const q = new URLSearchParams();
    q.set("page", String(params.page ?? 1));
    q.set("page_size", String(params.pageSize ?? 20));
    if (params.questionType) q.set("question_type", params.questionType);
    return request<ExperimentResultsPageResponse>(
      `/experiments/${encodeURIComponent(experimentId)}/results?${q.toString()}`,
      { signal }
    );
  },

  getDashboard(signal?: AbortSignal) {
    return request<Step52DashboardResponse>("/experiments/analysis/dashboard", { signal });
  },
};
