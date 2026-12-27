"""Gold-evidence alignment engine linking human evidence spans to paper paragraphs."""

import re
from typing import Any, Dict, List, Optional
from app.core.dataset.preprocessor import clean_text


def tokenize_words(text: str) -> set:
    """Extract lowercase alphanumeric word tokens for Jaccard overlap computation."""
    return set(re.findall(r"\b\w+\b", text.lower()))


def compute_token_overlap(span_tokens: set, para_tokens: set) -> float:
    """Compute token Jaccard similarity between two token sets."""
    if not span_tokens or not para_tokens:
        return 0.0
    intersection = len(span_tokens & para_tokens)
    union = len(span_tokens | para_tokens)
    return intersection / union if union > 0 else 0.0


def align_gold_evidence_span(
    evidence_text: str,
    flat_paragraphs: List[Dict[str, Any]],
    figures_and_tables: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Align a raw gold evidence string against paper paragraphs and captions.

    Returns:
        Dict containing:
            - raw_evidence_text: str
            - alignment_status: 'exact' | 'substring' | 'float_caption' | 'partial_jaccard' | 'unmatched'
            - matched_section: Optional[str]
            - matched_paragraph_index: Optional[int]
            - matched_global_index: Optional[int]
            - match_score: float
            - notes: Optional[str]
    """
    clean_ev = clean_text(evidence_text)
    if not clean_ev:
        return {
            "raw_evidence_text": "",
            "alignment_status": "unmatched",
            "matched_section": None,
            "matched_paragraph_index": None,
            "matched_global_index": None,
            "match_score": 0.0,
            "notes": "Empty evidence span provided.",
        }

    # 1. Check for Exact Paragraph Match
    for p in flat_paragraphs:
        if clean_ev == p["text"]:
            return {
                "raw_evidence_text": clean_ev,
                "alignment_status": "exact",
                "matched_section": p["section_name"],
                "matched_paragraph_index": p["paragraph_index"],
                "matched_global_index": p["global_index"],
                "match_score": 1.0,
                "notes": "Exact 100% string match to paper paragraph.",
            }

    # 2. Check for Substring Match (evidence span is inside paragraph or vice versa)
    best_sub_match = None
    best_sub_score = 0.0

    for p in flat_paragraphs:
        p_text = p["text"]
        if clean_ev in p_text:
            score = round(len(clean_ev) / len(p_text), 4)
            if score > best_sub_score:
                best_sub_score = score
                best_sub_match = {
                    "raw_evidence_text": clean_ev,
                    "alignment_status": "substring",
                    "matched_section": p["section_name"],
                    "matched_paragraph_index": p["paragraph_index"],
                    "matched_global_index": p["global_index"],
                    "match_score": score,
                    "notes": "Evidence span is an exact substring within the paragraph.",
                }
        elif p_text in clean_ev:
            score = round(len(p_text) / len(clean_ev), 4)
            if score > best_sub_score:
                best_sub_score = score
                best_sub_match = {
                    "raw_evidence_text": clean_ev,
                    "alignment_status": "substring",
                    "matched_section": p["section_name"],
                    "matched_paragraph_index": p["paragraph_index"],
                    "matched_global_index": p["global_index"],
                    "match_score": score,
                    "notes": "Paragraph text is completely contained within multi-sentence evidence span.",
                }

    if best_sub_match is not None:
        return best_sub_match

    # 3. Check for FLOAT SELECTED (Figures / Tables captions)
    if "FLOAT SELECTED:" in clean_ev and figures_and_tables:
        float_caption_query = clean_ev.replace("FLOAT SELECTED:", "").strip()
        for idx, item in enumerate(figures_and_tables):
            caption = clean_text(item.get("caption", ""))
            if caption and (float_caption_query in caption or caption in float_caption_query):
                return {
                    "raw_evidence_text": clean_ev,
                    "alignment_status": "float_caption",
                    "matched_section": "Figures and Tables",
                    "matched_paragraph_index": idx,
                    "matched_global_index": None,
                    "match_score": 1.0,
                    "notes": f"Annotator selected float item: caption matches figures_and_tables entry {idx}.",
                }

    # 4. Check for High Token Jaccard Overlap (>= 0.50)
    ev_tokens = tokenize_words(clean_ev)
    best_jaccard_match = None
    best_jaccard_score = 0.0

    for p in flat_paragraphs:
        p_tokens = tokenize_words(p["text"])
        score = compute_token_overlap(ev_tokens, p_tokens)
        if score > best_jaccard_score:
            best_jaccard_score = score
            if score >= 0.50:
                best_jaccard_match = {
                    "raw_evidence_text": clean_ev,
                    "alignment_status": "partial_jaccard",
                    "matched_section": p["section_name"],
                    "matched_paragraph_index": p["paragraph_index"],
                    "matched_global_index": p["global_index"],
                    "match_score": round(score, 4),
                    "notes": f"High lexical overlap (Jaccard token similarity {score:.2f} >= 0.50).",
                }

    if best_jaccard_match is not None:
        return best_jaccard_match

    # 5. Record as Unmatched (Do not hallucinate or force incorrect matches)
    return {
        "raw_evidence_text": clean_ev,
        "alignment_status": "unmatched",
        "matched_section": None,
        "matched_paragraph_index": None,
        "matched_global_index": None,
        "match_score": round(best_jaccard_score, 4),
        "notes": f"Unmatched: span is likely a short tabular cell or float with no caption match (max Jaccard was {best_jaccard_score:.2f}).",
    }
