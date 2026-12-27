"""Base contracts, output schemas, and citation validation for RAG answer generation."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pydantic import BaseModel, Field


class EvidenceContextItem(BaseModel):
    """Single passage included in the generator's formatted evidence context."""

    evidence_id: str  # Sequential label e.g. "E1", "E2"
    chunk_id: str
    paper_id: Optional[str] = None
    section_title: Optional[str] = None
    content: str
    rank: int
    retrieval_score: float = 0.0
    token_count_estimate: int = 0
    truncated: bool = False


class BuiltContext(BaseModel):
    """Result of assembling and bounding retrieved chunks into a generation prompt context."""

    items: List[EvidenceContextItem] = Field(default_factory=list)
    formatted_context: str = ""
    total_tokens_estimate: int = 0
    max_context_tokens: int = 1800
    dropped_duplicate_count: int = 0
    truncated_by_budget_count: int = 0
    is_empty: bool = True
    truncation_policy: str = "whole_passage_prefix_packing_with_rank1_truncation"

    def evidence_map(self) -> Dict[str, EvidenceContextItem]:
        """Maps evidence label ('E1') to its EvidenceContextItem."""
        return {item.evidence_id: item for item in self.items}

    def chunk_id_map(self) -> Dict[str, EvidenceContextItem]:
        """Maps chunk_id to its EvidenceContextItem."""
        return {item.chunk_id: item for item in self.items}


class GeneratorResult(BaseModel):
    """Normalized output returned by any answer generator (extractive or LLM)."""

    generated_answer: str = ""
    evidence_citations: List[Dict[str, str]] = Field(default_factory=list)  # [{"evidence_id": "E1", "chunk_id": "..."}]
    cited_chunk_ids: List[str] = Field(default_factory=list)
    invalid_citations_filtered: List[str] = Field(default_factory=list)
    is_abstention: bool = False

    generation_mode: str  # "extractive_baseline" | "llm_rag" | "mock"
    generator_model: str
    generator_provider: str
    prompt_version: Optional[str] = None
    generation_config: Dict[str, Any] = Field(default_factory=dict)

    generation_latency_seconds: float = 0.0
    token_usage: Optional[Dict[str, Any]] = None
    execution_status: str = "completed"  # "completed" | "abstained" | "empty_context" | "failed"
    error_message: Optional[str] = None


class RAGOutputRecord(BaseModel):
    """Complete end-to-end RAG output record linking retrieval, generation, and evaluation."""

    question_id: str
    question_text: str
    paper_id: str
    chunking_strategy: str
    retrieval_method: str
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int

    generation_mode: str
    generator_model: str
    generator_config: Dict[str, Any] = Field(default_factory=dict)

    generated_answer: str = ""
    is_abstention: bool = False
    retrieved_evidence_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_citations: List[Dict[str, str]] = Field(default_factory=list)
    invalid_citations_filtered: List[str] = Field(default_factory=list)
    context_text: str = ""
    context_token_count_estimate: int = 0

    retrieval_latency_seconds: float = 0.0
    generation_latency_seconds: float = 0.0
    total_latency_seconds: float = 0.0
    token_usage: Optional[Dict[str, Any]] = None

    execution_status: str = "completed"  # "completed" | "abstained" | "empty_retrieval" | "generation_failed"
    error_message: Optional[str] = None
    evaluation: Optional[Dict[str, Any]] = None


def validate_evidence_citations(
    raw_citations: Sequence[str],
    built_context: BuiltContext,
) -> Tuple[List[Dict[str, str]], List[str], List[str]]:
    """Validates raw citation references against supplied BuiltContext passages.

    Accepts formats such as "E1", "[E1]", "e1", or an exact supplied chunk_id.
    Returns:
        (valid_citation_dicts, valid_chunk_ids, invalid_citations_filtered)
    """
    by_eid = {k.upper(): v for k, v in built_context.evidence_map().items()}
    by_cid = built_context.chunk_id_map()

    valid_dicts: List[Dict[str, str]] = []
    valid_cids: List[str] = []
    invalid: List[str] = []
    seen_eids = set()

    for raw in raw_citations:
        token = str(raw).strip()
        if not token:
            continue
        cleaned = token.strip("[]() ").upper()

        item: Optional[EvidenceContextItem] = None
        if cleaned in by_eid:
            item = by_eid[cleaned]
        elif token in by_cid:
            item = by_cid[token]

        if item is not None:
            if item.evidence_id not in seen_eids:
                seen_eids.add(item.evidence_id)
                valid_dicts.append({"evidence_id": item.evidence_id, "chunk_id": item.chunk_id})
                valid_cids.append(item.chunk_id)
        else:
            invalid.append(token)

    return valid_dicts, valid_cids, invalid


class BaseAnswerGenerator(ABC):
    """Abstract interface for RAG answer generators."""

    @property
    @abstractmethod
    def mode_name(self) -> str:
        """e.g. 'extractive_baseline' or 'llm_rag'."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the generator model/heuristic."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the provider backend."""

    @abstractmethod
    def generate(self, question_text: str, built_context: BuiltContext) -> GeneratorResult:
        """Generates an answer grounded strictly in built_context."""
