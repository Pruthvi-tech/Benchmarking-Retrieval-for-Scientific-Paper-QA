"""Base abstractions and utilities for chunking scientific research papers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional


@dataclass
class ChunkResult:
    """Represents a discrete text chunk generated from a research paper."""

    chunk_id: str
    paper_id: str
    chunking_strategy: str  # fixed | semantic | section_aware
    chunk_size: int
    chunk_overlap: int
    chunk_index: int
    section_title: Optional[str]
    content: str
    token_count: int
    source_paragraph_refs: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Fast, reliable token estimation for scientific text.

    Approximates BPE token count: average of word count * 1.33 and character count / 4.
    """
    if not text:
        return 0
    words = len(text.split())
    chars = len(text)
    # Scientific text with formulas/citations typically has ~1.3 tokens per whitespace word
    return max(1, int((words * 1.3 + chars / 4.0) / 2.0))


def split_into_sentences(text: str) -> List[str]:
    """Scientific text sentence tokenizer preserving citations, abbreviations, and math.

    Handles 'et al.', 'i.e.', 'e.g.', 'Fig.', 'Tab.', 'Section', citations (BIBREF/TABREF),
    and decimal numbers without erroneously splitting them.
    """
    if not text or not text.strip():
        return []

    # Protect common scientific abbreviations
    protected = text
    abbrevs = [
        (r"\bet al\.", "__ET_AL__"),
        (r"\bi\.e\.", "__IE__"),
        (r"\be\.g\.", "__EG__"),
        (r"\bFig\.", "__FIG__"),
        (r"\bTab\.", "__TAB__"),
        (r"\bEq\.", "__EQ__"),
        (r"\bSec\.", "__SEC__"),
        (r"\bvs\.", "__VS__"),
        (r"\bapprox\.", "__APPROX__"),
        (r"\bdept\.", "__DEPT__"),
        (r"\bvol\.", "__VOL__"),
        (r"\bno\.", "__NO__"),
        (r"\bpp\.", "__PP__"),
        (r"(\d+)\.(\d+)", r"\1__DECIMAL__\2"),  # numbers like 3.14
    ]

    for pattern, replacement in abbrevs:
        protected = re.sub(pattern, replacement, protected, flags=re.IGNORECASE)

    # Sentence boundary regex: punctuation followed by whitespace and uppercase letter or end of string
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])", protected)

    # Restore abbreviations and strip whitespace
    clean_sentences = []
    for s in raw_sentences:
        restored = s.replace("__ET_AL__", "et al.")
        restored = restored.replace("__IE__", "i.e.")
        restored = restored.replace("__EG__", "e.g.")
        restored = restored.replace("__FIG__", "Fig.")
        restored = restored.replace("__TAB__", "Tab.")
        restored = restored.replace("__EQ__", "Eq.")
        restored = restored.replace("__SEC__", "Sec.")
        restored = restored.replace("__VS__", "vs.")
        restored = restored.replace("__APPROX__", "approx.")
        restored = restored.replace("__DEPT__", "dept.")
        restored = restored.replace("__VOL__", "vol.")
        restored = restored.replace("__NO__", "no.")
        restored = restored.replace("__PP__", "pp.")
        restored = restored.replace("__DECIMAL__", ".")
        restored = restored.strip()
        if restored:
            clean_sentences.append(restored)

    return clean_sentences if clean_sentences else [text.strip()]


class BaseChunker(ABC):
    """Abstract base class for scientific document chunking strategies."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Name of the chunking strategy."""
        pass

    @abstractmethod
    def chunk_paper(
        self,
        paper_id: str,
        title: str,
        abstract: str,
        sections: List[Dict[str, Any]],
    ) -> List[ChunkResult]:
        """Partition paper content into discrete chunks."""
        pass
