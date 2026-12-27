"""Modular Pydantic v2 schemas for the Step 6.1 FastAPI REST API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ============================================================
# System & Health
# ============================================================

class EmbeddingModelReadiness(BaseModel):
    embedding_model: str
    supported_chunking_strategies: List[str]
    built_indices: Dict[str, bool]


class HealthStatusResponse(BaseModel):
    status: Literal["ok", "degraded"]
    environment: str
    database_available: bool
    database_counts: Dict[str, int]
    embeddings_and_indices: List[EmbeddingModelReadiness]
    generator_providers: Dict[str, Any]
    gemini_rate_limit_min_interval_seconds: float
    bulk_experiments_auto_start: bool = False


class ConfigMetadataResponse(BaseModel):
    environment: str
    supported_chunking_strategies: List[str]
    supported_retrieval_methods: List[str]
    supported_embedding_models: List[str]
    embedding_chunking_matrix: Dict[str, List[str]]
    supported_generation_modes: List[str]
    default_embedding_model: str
    default_generation_mode: str
    default_gemini_model: str
    gemini_configured: bool
    groq_configured: bool
    gemini_min_interval_seconds: float
    default_top_k: int = 5
    max_top_k: int = 20
    default_max_context_tokens: int = 1800
    bulk_experiments_auto_start: bool = False


# ============================================================
# Corpus Explorer
# ============================================================

class CorpusStatsResponse(BaseModel):
    total_papers: int
    total_questions: int
    total_ground_truths: int
    total_chunks: int
    chunks_by_strategy: Dict[str, int]
    questions_by_type: Dict[str, int]
    papers_by_split: Dict[str, int]
    total_experiments: int
    completed_experiments: int


class PaperSummary(BaseModel):
    paper_id: str
    title: str
    abstract_preview: str
    split: str
    question_count: int
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[datetime] = None


class PaginatedPapersResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: List[PaperSummary]


class PaperSection(BaseModel):
    section_name: Optional[str] = None
    title: Optional[str] = None
    paragraphs: List[str] = Field(default_factory=list)
    raw: Optional[Dict[str, Any]] = None


class PaperDetailResponse(BaseModel):
    paper_id: str
    title: str
    abstract: str
    split: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    full_sections: List[Dict[str, Any]] = Field(default_factory=list)
    question_count: int
    chunk_counts_by_strategy: Dict[str, int] = Field(default_factory=dict)


class GroundTruthItem(BaseModel):
    answer_id: str
    reference_answer: str
    answer_type: str
    is_answerable: bool
    gold_evidence_spans: List[Dict[str, Any]] = Field(default_factory=list)


class BenchmarkQuestionItem(BaseModel):
    question_id: str
    paper_id: str
    question_text: str
    question_type: str
    ground_truths: List[GroundTruthItem] = Field(default_factory=list)


class PaperQuestionsResponse(BaseModel):
    paper_id: str
    paper_title: str
    total_questions: int
    questions: List[BenchmarkQuestionItem]


# ============================================================
# Retrieval Analysis & Research Question Answering
# ============================================================

class RetrievedEvidenceChunkItem(BaseModel):
    evidence_id: Optional[str] = None
    chunk_id: str
    paper_id: str
    section_title: Optional[str] = None
    rank: int
    score: float
    token_count_estimate: Optional[int] = None
    truncated: bool = False
    content: str
    is_gold_evidence: Optional[bool] = None
    match_type: Optional[str] = None


class CitationItem(BaseModel):
    evidence_id: str
    chunk_id: str


class RetrieveEvidenceRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    paper_id: str = Field(..., min_length=1, max_length=64)
    chunking_strategy: str = Field(default="section_aware")
    retrieval_method: str = Field(default="hybrid")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    top_k: int = Field(default=5, ge=1, le=20)
    question_id: Optional[str] = Field(default=None, description="Optional benchmark question ID to annotate gold evidence matches after retrieval.")


class RetrieveEvidenceResponse(BaseModel):
    query: str
    paper_id: str
    chunking_strategy: str
    retrieval_method: str
    embedding_model: str
    top_k: int
    retrieval_latency_ms: float
    candidates_count: int
    candidates: List[RetrievedEvidenceChunkItem]
    retrieval_metrics: Optional[Dict[str, Any]] = None


class RAGQuestionRequest(BaseModel):
    question_text: str = Field(..., min_length=1, max_length=2000)
    paper_id: str = Field(..., min_length=1, max_length=64)
    question_id: Optional[str] = Field(default=None, description="Optional frozen QASPER benchmark question ID for post-generation ground-truth comparison.")
    chunking_strategy: str = Field(default="section_aware")
    retrieval_method: str = Field(default="hybrid")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    top_k: int = Field(default=5, ge=1, le=20)
    max_context_tokens: int = Field(default=1800, ge=200, le=4000)
    generation_mode: str = Field(default="extractive", description="'extractive' (offline heuristic) or 'gemini'")
    generator_model: Optional[str] = Field(default=None, description="Defaults to gemini-3.5-flash-lite for gemini or lexical_sentence_extractive_v1 for extractive.")
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class RAGQuestionResponse(BaseModel):
    question_id: Optional[str] = None
    is_benchmark_question: bool = False
    has_ground_truth: bool = False
    question_text: str
    paper_id: str
    paper_title: str
    chunking_strategy: str
    retrieval_method: str
    embedding_model: str
    top_k: int
    max_context_tokens: int
    generation_mode: str
    generator_model: str
    generated_answer: str
    is_abstention: bool
    execution_status: str
    evidence_citations: List[CitationItem] = Field(default_factory=list)
    invalid_citations_filtered: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedEvidenceChunkItem]
    context_token_count_estimate: int
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    token_usage: Optional[Dict[str, Any]] = None
    retrieval_evaluation: Optional[Dict[str, Any]] = None
    answer_evaluation: Optional[Dict[str, Any]] = None
    faithfulness_evaluated: bool = False
    note: Optional[str] = None


# ============================================================
# Answer & Faithfulness Evaluation
# ============================================================

class EvaluateAnswerRequest(BaseModel):
    predicted_answer: str = Field(..., min_length=0, max_length=4000)
    question_id: Optional[str] = Field(default=None, description="Frozen benchmark question_id with stored human reference answers.")
    is_abstention: bool = False
    custom_reference_answer: Optional[str] = Field(default=None, description="Optional ad-hoc reference for custom questions.")
    custom_answer_type: str = Field(default="extractive")


class EvaluateAnswerResponse(BaseModel):
    has_ground_truth: bool
    evaluation_source: Literal["benchmark_ground_truth", "custom_reference", "no_ground_truth"]
    question_id: Optional[str] = None
    evaluated_prediction: str
    abstention_canonicalized: bool = False
    exact_match: Optional[float] = None
    f1: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    primary_answer_type: Optional[str] = None
    reference_answers_count: int = 0
    best_reference_answer: Optional[str] = None
    message: str


class EvidencePassageInput(BaseModel):
    chunk_id: str
    paper_id: Optional[str] = None
    section_title: Optional[str] = None
    content: str
    rank: Optional[int] = None
    score: Optional[float] = None


class FaithfulnessEvaluateRequest(BaseModel):
    question_id: str = Field(default="custom_question")
    paper_id: Optional[str] = None
    question_text: str = Field(..., min_length=1, max_length=2000)
    generated_answer: str = Field(..., max_length=5000)
    retrieved_passages: List[EvidencePassageInput] = Field(..., min_length=1)
    retrieval_config: Dict[str, Any] = Field(default_factory=dict)
    judge_provider: str = Field(default="gemini", description="'gemini' or 'mock'")
    judge_model: Optional[str] = Field(default=None)


# ============================================================
# Human Validation
# ============================================================

class HumanAnnotationSubmissionRequest(BaseModel):
    human_faithfulness_verdict: str = Field(default="", description="'FAITHFUL', 'PARTIALLY_FAITHFUL', 'UNFAITHFUL', or '' to clear")
    human_relevance_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    human_notes: str = Field(default="", max_length=2000)
