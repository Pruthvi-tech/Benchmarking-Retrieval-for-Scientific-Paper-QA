"""Standalone multi-chunk retrieval evaluation metrics.

This module provides metrics and accumulation logic for supplementary multi-chunk
evaluation, strictly isolated from the frozen Step 4.1 evaluation harness.

Metrics provided:
1. Alphanumeric lowercased tokenization.
2. Max-Over-Annotators cumulative token coverage (Cov_max@K).
3. Question-level evidence union cumulative token coverage (Cov_union@K).
4. Discrete multi-chunk hit rates (MultiHit@K for thresholds theta=0.50, 0.75).
5. Per-Annotator Greedy Maximum-Coverage Reference (Cov_greedy-max@K).
6. Relative Retrieval Efficiency to Greedy Oracle (RRE_max@K), with explicit zero-oracle exclusion.
7. Prefix Whole-Chunk Packing Policy with Mandatory Rank-1 Fallback for target token budgets.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple


def tokenize_alphanumeric(text: str) -> Set[str]:
    """Extracts a set of unique lowercased alphanumeric word tokens.
    
    Consistent with the project's evidence alignment and evaluation tokenization.
    """
    if not text:
        return set()
    return set(re.findall(r"\b\w+\b", str(text).lower()))


def compute_coverage_for_annotator(
    retrieved_chunk_contents: List[str],
    gold_tokens: Set[str],
) -> float:
    """Computes the cumulative token coverage of retrieved chunks against a single annotator.
    
    Coverage = |Union of retrieved tokens & gold_tokens| / |gold_tokens|.
    Duplicate tokens across chunks are deduplicated via set union.
    """
    if not gold_tokens:
        return 0.0

    retrieved_tokens: Set[str] = set()
    for content in retrieved_chunk_contents:
        retrieved_tokens |= tokenize_alphanumeric(content)

    return len(retrieved_tokens & gold_tokens) / len(gold_tokens)


def compute_max_annotator_coverage(
    retrieved_chunk_contents: List[str],
    annotator_gold_token_sets: List[Set[str]],
) -> Tuple[float, float]:
    """Computes evidence coverage across multiple annotators.
    
    Returns:
        (cov_max, cov_union):
        - cov_max: Maximum coverage across valid annotators (Primary metric,
                   adapting QASPER's independent annotator paradigm).
        - cov_union: Coverage against the union of all annotators' tokens (Secondary metric).
        
    If no valid annotator has non-empty evidence, returns (0.0, 0.0).
    """
    valid_annotator_sets = [s for s in annotator_gold_token_sets if len(s) > 0]
    if not valid_annotator_sets:
        return 0.0, 0.0

    retrieved_tokens: Set[str] = set()
    for content in retrieved_chunk_contents:
        retrieved_tokens |= tokenize_alphanumeric(content)

    # Primary: Max over individual annotators
    cov_per_annotator = [
        len(retrieved_tokens & g) / len(g) for g in valid_annotator_sets
    ]
    cov_max = max(cov_per_annotator) if cov_per_annotator else 0.0

    # Secondary: Union across annotators
    union_gold_tokens = set().union(*valid_annotator_sets)
    cov_union = (
        len(retrieved_tokens & union_gold_tokens) / len(union_gold_tokens)
        if union_gold_tokens
        else 0.0
    )

    return cov_max, cov_union


def compute_per_annotator_greedy_oracle(
    candidate_chunks: List[Dict[str, Any]],
    annotator_gold_token_sets: List[Set[str]],
    k: int,
) -> float:
    """Computes the Greedy Maximum-Coverage Approximation Reference (Cov_greedy-max@K).
    
    Algorithm:
    1. For each valid annotator independently, runs greedy maximum coverage to select
       at most K chunks that maximize incremental token gain against that annotator's gold tokens.
    2. Computes the resulting coverage for each annotator.
    3. Takes the maximum across all valid annotators:
       Cov_greedy-max@K(q) = max_a Cov_greedy@K(q, a)
       
    Theoretical Properties:
    - For each annotator, greedy selection achieves a (1 - 1/e) approx 63.2% approximation
      guarantee against the NP-hard optimal maximum coverage.
    - At K = 1, the greedy choice is mathematically identical to exhaustive search (exact).
    - Labeled strictly as a greedy approximation reference, never as an exact optimum.
    """
    valid_annotator_sets = [s for s in annotator_gold_token_sets if len(s) > 0]
    if not valid_annotator_sets or k <= 0 or not candidate_chunks:
        return 0.0

    # Pre-tokenize all candidate chunks once for efficiency
    chunk_tokens_cache = [
        tokenize_alphanumeric(ch.get("content", "")) for ch in candidate_chunks
    ]

    ann_greedy_covs = []
    for g in valid_annotator_sets:
        covered_tokens: Set[str] = set()
        remaining_indices = list(range(len(candidate_chunks)))
        select_k = min(k, len(candidate_chunks))

        for _ in range(select_k):
            best_idx = None
            best_gain = -1

            for idx in remaining_indices:
                cand_toks = chunk_tokens_cache[idx]
                gain = len((covered_tokens | cand_toks) & g) - len(covered_tokens)
                if gain > best_gain:
                    best_gain = gain
                    best_idx = idx

            if best_idx is not None and best_gain > 0:
                covered_tokens |= (chunk_tokens_cache[best_idx] & g)
                remaining_indices.remove(best_idx)
            else:
                # No remaining chunk adds new gold tokens
                break

        cov_a = len(covered_tokens) / len(g)
        ann_greedy_covs.append(cov_a)

    return max(ann_greedy_covs) if ann_greedy_covs else 0.0


def compute_relative_retrieval_efficiency(
    cov_actual: float,
    cov_oracle: float,
) -> Optional[float]:
    """Computes Relative Retrieval Efficiency to Greedy Oracle (RRE@K).
    
    RRE = cov_actual / cov_oracle.
    
    Zero-Oracle Handling:
    - If cov_oracle <= 0.0, the ratio is mathematically undefined (0/0).
      Returns None to signal explicit exclusion from cohort macro-averaging.
    - Not assumed to be strictly bounded by 1.0 because the denominator is a
      greedy approximation rather than an exact combinatorial maximum.
    """
    if cov_oracle <= 0.0:
        return None
    return cov_actual / cov_oracle


def accumulate_chunks_by_budget(
    retrieved_chunks: List[Dict[str, Any]],
    token_budget: int,
) -> Dict[str, Any]:
    """Packs retrieved chunks under a target token budget using Prefix Whole-Chunk Packing.
    
    Policy rules:
    1. Chunks are accumulated in strict retrieval rank order (rank 1, 2, 3, ...).
    2. A chunk is included if and only if accumulated_tokens + chunk.token_count <= token_budget.
    3. Mandatory Rank-1 Fallback: If rank 1 alone exceeds token_budget, it is included
       as a single fallback chunk to ensure non-empty evaluation context.
    4. Stopping condition: Accumulation halts at the first chunk that would breach the budget.
       Lower-ranked smaller chunks are NOT skipped-to, preserving retrieval rank authority.
    5. No mid-chunk truncation: Chunks remain whole to preserve chunker syntactic/semantic boundaries.
    
    Note: Database chunk token_count is an estimate based on subword estimation,
          not an exact LLM generator-tokenizer count.
          
    Returns:
        {
            "selected_chunks": list of selected chunk dicts,
            "accumulated_tokens": total tokens in selected chunks,
            "is_fallback_rank1": bool, whether rank 1 alone breached the budget,
            "is_over_budget": bool, whether accumulated_tokens > token_budget,
            "chunks_count": int, number of chunks selected
        }
    """
    selected: List[Dict[str, Any]] = []
    accumulated_tokens = 0
    is_fallback_rank1 = False
    is_over_budget = False

    for i, ch in enumerate(retrieved_chunks):
        t_count = ch.get("token_count", 0)

        if accumulated_tokens + t_count <= token_budget:
            selected.append(ch)
            accumulated_tokens += t_count
        else:
            # First chunk alone exceeds target budget
            if i == 0 and len(selected) == 0:
                selected.append(ch)
                accumulated_tokens += t_count
                is_fallback_rank1 = True
                is_over_budget = t_count > token_budget
            # Stop immediately on budget breach
            break

    return {
        "selected_chunks": selected,
        "accumulated_tokens": accumulated_tokens,
        "is_fallback_rank1": is_fallback_rank1,
        "is_over_budget": is_over_budget,
        "chunks_count": len(selected),
    }
