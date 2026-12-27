"""Pydantic schemas for data validation and API serialization."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ============================================================
# Paper & Corpus Schemas
# ============================================================

class PaperBase(BaseModel):
    paper_id: str
    title: str
    abstract: str
    split: str = "test"


class PaperCreate(PaperBase):
    full_sections_json: str
    metadata_json: Optional[str] = None


class PaperResponse(PaperBase):
    created_at: Optional[datetime] = None
    question_count: Optional[int] = 0

    class Config:
        from_attributes = True


class PaperDetailResponse(PaperResponse):
    full_sections: List[Dict[str, Any]] = []
    metadata: Dict[str, Any] = {}


# ============================================================
# Question & Ground Truth Schemas
# ============================================================

class GroundTruthResponse(BaseModel):
    answer_id: str
    reference_answer: str
    answer_type: str = "extractive"
    gold_evidence_spans: List[Dict[str, Any]] = []
    is_answerable: bool = True

    class Config:
        from_attributes = True


class QuestionResponse(BaseModel):
    question_id: str
    paper_id: str
    question_text: str
    question_type: str
    ground_truths: List[GroundTruthResponse] = []

    class Config:
        from_attributes = True


# ============================================================
# Chunk & Retrieval Schemas
# ============================================================

class ChunkResponse(BaseModel):
    chunk_id: str
    paper_id: str
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    chunk_index: int
    section_title: Optional[str] = None
    content: str
    token_count: int
    is_gold_evidence: Optional[bool] = False

    class Config:
        from_attributes = True


class QueryRequest(BaseModel):
    query: str
    paper_id: Optional[str] = None
    retrieval_method: str = Field(default="hybrid", description="bm25 | dense | hybrid")
    chunking_strategy: str = Field(default="section_aware", description="fixed | semantic | section_aware")
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 5


class RetrievedChunk(BaseModel):
    chunk_id: str
    paper_id: str
    section_title: Optional[str]
    content: str
    score: float
    rank: int
    is_gold_evidence: bool = False


# ============================================================
# Experiment & Evaluation Schemas
# ============================================================

class ExperimentConfigCreate(BaseModel):
    experiment_name: str
    chunking_strategy: str = Field(default="section_aware", description="fixed | semantic | section_aware")
    chunk_size: int = 512
    chunk_overlap: int = 50
    retrieval_method: str = Field(default="hybrid", description="bm25 | dense | hybrid")
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 5
    generator_model: str = "mock"
    notes: Optional[str] = None


class ExperimentResultItem(BaseModel):
    result_id: str
    question_id: str
    question_text: str
    paper_id: str
    retrieved_chunk_ids: List[str]
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    reciprocal_rank: float
    generated_answer: Optional[str] = None
    reference_answer: Optional[str] = None
    exact_match: float
    token_f1: float
    faithfulness_score: float
    faithfulness_rationale: Optional[str] = None


class ExperimentResponse(BaseModel):
    experiment_id: str
    experiment_name: str
    created_at: datetime
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    retrieval_method: str
    embedding_model: Optional[str]
    top_k: int
    generator_model: str
    status: str
    metrics_summary: Optional[Dict[str, Any]] = None
    notes: Optional[str] = None

    class Config:
        from_attributes = True


# ============================================================
# Overview Dashboard Statistics Schema
# ============================================================

class OverviewStats(BaseModel):
    total_papers: int
    total_questions: int
    total_ground_truths: int
    total_experiments: int
    completed_experiments: int
    available_metrics: List[str]
    system_status: str
