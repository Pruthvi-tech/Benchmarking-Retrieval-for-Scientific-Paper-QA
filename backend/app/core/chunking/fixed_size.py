"""Fixed-size chunker with configurable token window and token overlap."""

from typing import Any, Dict, List
from app.core.chunking.base import BaseChunker, ChunkResult, estimate_tokens


class FixedSizeChunker(BaseChunker):
    """Partitions text into fixed-size token windows with configurable overlap."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than chunk_size ({self.chunk_size})"
            )

    @property
    def strategy_name(self) -> str:
        return "fixed"

    def chunk_paper(
        self,
        paper_id: str,
        title: str,
        abstract: str,
        sections: List[Dict[str, Any]],
    ) -> List[ChunkResult]:
        """Partition paper into sliding fixed-size token chunks."""
        # Assemble flattened word sequence with section and paragraph source tracking
        words_with_meta = []
        global_p_idx = 0

        # Title
        if title:
            for w in title.split():
                words_with_meta.append((w, "Title", global_p_idx))
            global_p_idx += 1

        # Abstract
        if abstract:
            for w in abstract.split():
                words_with_meta.append((w, "Abstract", global_p_idx))
            global_p_idx += 1

        # Sections
        for sec in sections:
            sec_name = sec.get("section_name") or "Section"
            for p in sec.get("paragraphs", []):
                p_text = p.strip() if isinstance(p, str) else ""
                if p_text:
                    for w in p_text.split():
                        words_with_meta.append((w, sec_name, global_p_idx))
                    global_p_idx += 1

        if not words_with_meta:
            return []

        # Convert token budget into approximate word budget (~0.75 words per token)
        # For 512 tokens -> ~385 words; overlap 50 tokens -> ~38 words
        target_words = max(20, int(self.chunk_size * 0.75))
        overlap_words = max(0, int(self.chunk_overlap * 0.75))
        step_words = max(1, target_words - overlap_words)

        chunks = []
        chunk_idx = 0
        total_words = len(words_with_meta)
        start_idx = 0

        while start_idx < total_words:
            end_idx = min(total_words, start_idx + target_words)
            window_slice = words_with_meta[start_idx:end_idx]

            chunk_text = " ".join(item[0] for item in window_slice)
            sections_in_chunk = list(dict.fromkeys(item[1] for item in window_slice))
            para_refs_in_chunk = list(dict.fromkeys(item[2] for item in window_slice))
            primary_sec = sections_in_chunk[0] if sections_in_chunk else "General"

            chunk_id = f"{paper_id}_fixed_{chunk_idx:04d}"
            tokens = estimate_tokens(chunk_text)

            chunks.append(
                ChunkResult(
                    chunk_id=chunk_id,
                    paper_id=paper_id,
                    chunking_strategy="fixed",
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    chunk_index=chunk_idx,
                    section_title=primary_sec,
                    content=chunk_text,
                    token_count=tokens,
                    source_paragraph_refs=para_refs_in_chunk,
                    metadata={
                        "word_start": start_idx,
                        "word_end": end_idx,
                        "sections_spanned": sections_in_chunk,
                        "primary_section": primary_sec,
                    },
                )
            )

            chunk_idx += 1
            if end_idx >= total_words:
                break
            start_idx += step_words

        return chunks
