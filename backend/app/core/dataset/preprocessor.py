"""Document cleaner, parser, and section segmenter for scientific papers."""

import re
from typing import Any, Dict, List


def clean_text(text: str) -> str:
    """Normalize whitespace and strip spurious control characters while preserving math/code."""
    if not text:
        return ""
    # Normalize unicode whitespace
    text = re.sub(r"[\r\t\f\v]+", " ", text)
    # Collapse multiple spaces but preserve single newlines
    text = re.sub(r" [ ]+", " ", text)
    return text.strip()


def parse_paper_sections(paper_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract cleaned and structured section hierarchy from a QASPER paper record."""
    cleaned_sections = []

    # Include Abstract as section 0 if present
    abstract = clean_text(paper_dict.get("abstract", ""))
    if abstract:
        cleaned_sections.append({
            "section_name": "Abstract",
            "section_index": 0,
            "paragraphs": [abstract]
        })

    # Parse full_text sections
    raw_sections = paper_dict.get("full_text", [])
    for idx, sec in enumerate(raw_sections, start=1):
        sec_name = clean_text(sec.get("section_name", "")).strip()
        if not sec_name:
            sec_name = f"Section_{idx}"

        paragraphs = [clean_text(p) for p in sec.get("paragraphs", []) if clean_text(p)]
        cleaned_sections.append({
            "section_name": sec_name,
            "section_index": idx,
            "paragraphs": paragraphs
        })

    return cleaned_sections


def extract_paper_paragraphs(paper_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten abstract and sections into an ordered, indexed list of paragraphs with metadata."""
    flat_paragraphs = []
    global_idx = 0

    # Abstract
    abstract = clean_text(paper_dict.get("abstract", ""))
    if abstract:
        flat_paragraphs.append({
            "global_index": global_idx,
            "section_name": "Abstract",
            "section_index": 0,
            "paragraph_index": 0,
            "text": abstract,
            "char_length": len(abstract)
        })
        global_idx += 1

    # Full text sections
    for sec_idx, sec in enumerate(paper_dict.get("full_text", []), start=1):
        sec_name = clean_text(sec.get("section_name", "")).strip() or f"Section_{sec_idx}"
        for p_idx, para in enumerate(sec.get("paragraphs", [])):
            clean_p = clean_text(para)
            if not clean_p:
                continue
            flat_paragraphs.append({
                "global_index": global_idx,
                "section_name": sec_name,
                "section_index": sec_idx,
                "paragraph_index": p_idx,
                "text": clean_p,
                "char_length": len(clean_p)
            })
            global_idx += 1

    return flat_paragraphs
