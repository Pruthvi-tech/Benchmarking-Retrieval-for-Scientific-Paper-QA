"""Section-aware chunker preserving paper structure, headings, and paragraph boundaries."""

from typing import Any, Dict, List
from app.core.chunking.base import BaseChunker, ChunkResult, estimate_tokens


class SectionAwareChunker(BaseChunker):
    """Partitions scientific papers along section boundaries while maintaining paragraph integrity.

    Prepends explicit section and paper context headers to enhance retrieval grounding.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 0):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    @property
    def strategy_name(self) -> str:
        return "section_aware"

    def chunk_paper(
        self,
        paper_id: str,
        title: str,
        abstract: str,
        sections: List[Dict[str, Any]],
    ) -> List[ChunkResult]:
        """Generate section-aligned chunks preserving hierarchical headings."""
        chunks = []
        chunk_idx = 0
        global_p_idx = 0

        clean_title = (title or "").strip()

        # 1. Abstract as dedicated section chunk
        if abstract and abstract.strip():
            header = f"[Title: {clean_title}] [Section: Abstract]\n" if clean_title else "[Section: Abstract]\n"
            content = f"{header}{abstract.strip()}"
            tokens = estimate_tokens(content)

            chunks.append(
                ChunkResult(
                    chunk_id=f"{paper_id}_section_{chunk_idx:04d}",
                    paper_id=paper_id,
                    chunking_strategy="section_aware",
                    chunk_size=self.chunk_size,
                    chunk_overlap=0,
                    chunk_index=chunk_idx,
                    section_title="Abstract",
                    content=content,
                    token_count=tokens,
                    source_paragraph_refs=[global_p_idx],
                    metadata={
                        "section_name": "Abstract",
                        "paragraph_count": 1,
                        "is_abstract": True,
                    },
                )
            )
            chunk_idx += 1
            global_p_idx += 1

        # 2. Process each section independently
        for sec_idx, sec in enumerate(sections, start=1):
            sec_name = (sec.get("section_name") or f"Section {sec_idx}").strip()
            paras = sec.get("paragraphs", [])

            current_paras = []
            current_tokens = 0
            current_para_refs = []

            header = f"[Section: {sec_name}]\n"
            header_tokens = estimate_tokens(header)

            for p in paras:
                p_text = (p or "").strip() if isinstance(p, str) else ""
                if not p_text:
                    continue

                p_tokens = estimate_tokens(p_text)

                # Check if adding this paragraph exceeds chunk budget
                if current_paras and (current_tokens + p_tokens + header_tokens) > self.chunk_size:
                    # Flush accumulated paragraphs as a chunk
                    body = "\n\n".join(current_paras)
                    chunk_content = f"{header}{body}"
                    c_tokens = estimate_tokens(chunk_content)

                    chunks.append(
                        ChunkResult(
                            chunk_id=f"{paper_id}_section_{chunk_idx:04d}",
                            paper_id=paper_id,
                            chunking_strategy="section_aware",
                            chunk_size=self.chunk_size,
                            chunk_overlap=0,
                            chunk_index=chunk_idx,
                            section_title=sec_name,
                            content=chunk_content,
                            token_count=c_tokens,
                            source_paragraph_refs=current_para_refs,
                            metadata={
                                "section_name": sec_name,
                                "paragraph_count": len(current_paras),
                                "is_abstract": False,
                            },
                        )
                    )
                    chunk_idx += 1
                    current_paras = [p_text]
                    current_tokens = p_tokens
                    current_para_refs = [global_p_idx]
                else:
                    current_paras.append(p_text)
                    current_tokens += p_tokens
                    current_para_refs.append(global_p_idx)

                global_p_idx += 1

            # Flush remaining paragraphs in section
            if current_paras:
                body = "\n\n".join(current_paras)
                chunk_content = f"{header}{body}"
                c_tokens = estimate_tokens(chunk_content)

                chunks.append(
                    ChunkResult(
                        chunk_id=f"{paper_id}_section_{chunk_idx:04d}",
                        paper_id=paper_id,
                        chunking_strategy="section_aware",
                        chunk_size=self.chunk_size,
                        chunk_overlap=0,
                        chunk_index=chunk_idx,
                        section_title=sec_name,
                        content=chunk_content,
                        token_count=c_tokens,
                        source_paragraph_refs=current_para_refs,
                        metadata={
                            "section_name": sec_name,
                            "paragraph_count": len(current_paras),
                            "is_abstract": False,
                        },
                    )
                )
                chunk_idx += 1

        return chunks
