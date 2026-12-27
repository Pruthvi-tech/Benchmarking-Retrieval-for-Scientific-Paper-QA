"""Base interfaces and candidate structures for information retrieval engines."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional


@dataclass
class RetrievalCandidate:
    """Represents a retrieved chunk with similarity score, rank, and gold-evidence flag."""

    chunk_id: str
    paper_id: str
    content: str
    section_title: Optional[str]
    score: float
    rank: int
    is_gold_evidence: bool = False
    match_type: str = "none"  # exact | high_overlap | partial_overlap | none
    metadata: Dict[str, Any] = field(default_factory=dict)


def tokenize_query(query: str) -> List[str]:
    """Tokenize a natural language query into lowercase scientific search tokens."""
    if not query:
        return []
    # Retain alphanumeric tokens and scientific terms
    return re.findall(r"\b\w+\b", query.lower())


class BaseRetriever(ABC):
    """Abstract base class for all retrieval engines."""

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Name of retrieval method: 'bm25', 'dense', or 'hybrid'."""
        pass

    @abstractmethod
    def index_chunks(self, chunks: List[Any]) -> None:
        """Build or load index for a collection of chunk records."""
        pass

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Retrieve top-K most relevant chunks for a question."""
        pass
