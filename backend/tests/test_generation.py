"""Unit tests for context builder, citation validation, offline extractive baseline, and LLM generator."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.evaluation.llm_judge import BaseLLMJudgeAdapter, JudgeConfig, JudgeProviderError, MockJudgeAdapter
from app.core.generation.base import EvidenceContextItem, validate_evidence_citations
from app.core.generation.context_builder import ContextBuilder
from app.core.generation.extractive import ExtractiveBaselineGenerator
from app.core.generation.llm_generator import LLMGenerationConfig, LLMGenerator, build_rag_user_prompt
from app.core.retrieval.base import RetrievalCandidate


def test_context_builder_dedup_labels_and_budget():
    """Verify rank preservation, E1/E2 labels, deduplication, and token budget truncation."""
    candidates = [
        RetrievalCandidate(
            chunk_id="c1", paper_id="p1", section_title="Intro",
            content="Transformers rely on self-attention mechanisms for sequence modeling.",
            score=4.2, rank=1, is_gold_evidence=True,  # Must NEVER leak into context!
        ),
        RetrievalCandidate(
            chunk_id="c1_dup_id", paper_id="p1", section_title="Intro",
            content="Transformers   rely on self-attention mechanisms for sequence modeling.",  # Normalized dup
            score=3.9, rank=2,
        ),
        RetrievalCandidate(
            chunk_id="c2", paper_id="p1", section_title="Results",
            content="On WMT14 En-De, our large transformer model achieved 28.4 BLEU.",
            score=3.5, rank=3,
        ),
        RetrievalCandidate(
            chunk_id="c3_huge", paper_id="p1", section_title="Appendix",
            content=" ".join(["hyperparameter"] * 600),
            score=1.1, rank=4,
        ),
    ]

    builder = ContextBuilder(max_context_tokens=150)
    built = builder.build(candidates)

    assert not built.is_empty
    assert built.dropped_duplicate_count == 1
    assert len(built.items) == 2
    assert [it.evidence_id for it in built.items] == ["E1", "E2"]
    assert [it.chunk_id for it in built.items] == ["c1", "c2"]
    assert built.truncated_by_budget_count == 1
    assert built.total_tokens_estimate <= 150
    assert "is_gold_evidence" not in built.formatted_context
    print("PASS: test_context_builder_dedup_labels_and_budget")


def test_context_builder_empty_and_rank1_oversized():
    """Verify empty retrieval handling and Rank-1 word-boundary truncation."""
    builder = ContextBuilder(max_context_tokens=40, truncate_rank1_if_needed=True)
    empty_built = builder.build([])
    assert empty_built.is_empty is True
    assert empty_built.formatted_context == ""
    assert empty_built.total_tokens_estimate == 0

    huge_c1 = [
        RetrievalCandidate(
            chunk_id="c_big", paper_id="p1", section_title="Methods",
            content=" ".join([f"word{i}" for i in range(120)]),
            score=5.0, rank=1,
        )
    ]
    trunc_built = builder.build(huge_c1)
    assert not trunc_built.is_empty
    assert len(trunc_built.items) == 1
    assert trunc_built.items[0].truncated is True
    assert trunc_built.total_tokens_estimate <= 40
    print("PASS: test_context_builder_empty_and_rank1_oversized")


def test_citation_validation_filters_hallucinations():
    """Verify citations accept E-labels and chunk_ids while filtering hallucinated IDs."""
    built = ContextBuilder().build([
        RetrievalCandidate(chunk_id="chunk_alpha", paper_id="p1", section_title="S1", content="Alpha evidence.", score=1.0, rank=1),
        RetrievalCandidate(chunk_id="chunk_beta", paper_id="p1", section_title="S2", content="Beta evidence.", score=0.9, rank=2),
    ])

    valid_dicts, valid_cids, invalid = validate_evidence_citations(
        ["[E1]", "chunk_beta", "E99", "fake_chunk_id"], built
    )
    assert valid_dicts == [
        {"evidence_id": "E1", "chunk_id": "chunk_alpha"},
        {"evidence_id": "E2", "chunk_id": "chunk_beta"},
    ]
    assert valid_cids == ["chunk_alpha", "chunk_beta"]
    assert invalid == ["E99", "fake_chunk_id"]
    print("PASS: test_citation_validation_filters_hallucinations")


def test_extractive_baseline_grounded_and_abstention():
    """Verify offline extractive baseline selects relevant sentence and abstains on mismatch."""
    gen = ExtractiveBaselineGenerator(max_sentences=2, min_score_threshold=0.15)
    builder = ContextBuilder()

    # 1. Grounded extraction
    ctx = builder.build([
        RetrievalCandidate(
            chunk_id="c1", paper_id="p1", section_title="Training",
            content="The dataset contains 10,000 abstracts. We trained the classifier with AdamW at learning rate 2e-5 for 5 epochs.",
            score=3.0, rank=1,
        )
    ])
    res = gen.generate("What optimizer and learning rate were used to train the classifier?", ctx)
    assert res.generation_mode == "extractive_baseline"
    assert res.is_abstention is False
    assert res.execution_status == "completed"
    assert "AdamW" in res.generated_answer
    assert res.cited_chunk_ids == ["c1"]

    # 2. Unanswerable / unrelated passages -> explicit abstention
    unrelated_ctx = builder.build([
        RetrievalCandidate(
            chunk_id="c2", paper_id="p1", section_title="Intro",
            content="Natural language inference evaluates entailment between premise and hypothesis.",
            score=0.5, rank=1,
        )
    ])
    res_abstain = gen.generate("How many GPUs were used during pretraining?", unrelated_ctx)
    assert res_abstain.is_abstention is True
    assert res_abstain.execution_status == "abstained"
    assert res_abstain.cited_chunk_ids == []

    # 3. Empty context -> empty_context status
    res_empty = gen.generate("Any question?", builder.build([]))
    assert res_empty.is_abstention is True
    assert res_empty.execution_status == "empty_context"
    print("PASS: test_extractive_baseline_grounded_and_abstention")


def test_llm_generator_validation_abstention_and_errors():
    """Verify LLMGenerator structured validation, abstention, citation checks, and API error handling."""
    ctx = ContextBuilder().build([
        RetrievalCandidate(
            chunk_id="c_real_1", paper_id="p1", section_title="Results",
            content="Our hybrid retriever reached 0.84 Recall@5 on the dev split.",
            score=2.5, rank=1,
        )
    ])
    prompt = build_rag_user_prompt("What Recall@5 did the hybrid retriever achieve?", ctx)
    assert "<UNTRUSTED_EVIDENCE_DATA>" in prompt
    assert "<UNTRUSTED_QUESTION>" in prompt

    # 1. Valid structured answer with 1 valid citation and 1 hallucinated citation
    mock_ok = MockJudgeAdapter(
        lambda _s, _u, _c: json.dumps({
            "answer": "The hybrid retriever achieved 0.84 Recall@5 on the dev split.",
            "evidence_ids": ["E1", "E9"],
            "is_unanswerable": False,
        })
    )
    gen_ok = LLMGenerator(
        config=LLMGenerationConfig(provider="mock", model="mock-gen", min_request_interval_seconds=0.0),
        adapter=mock_ok,
        sleep_fn=lambda _: None,
    )
    r_ok = gen_ok.generate("What Recall@5 did the hybrid retriever achieve?", ctx)
    assert r_ok.execution_status == "completed"
    assert r_ok.generation_mode == "mock"
    assert r_ok.cited_chunk_ids == ["c_real_1"]
    assert r_ok.invalid_citations_filtered == ["E9"]

    # 2. Explicit abstention from LLM
    mock_abstain = MockJudgeAdapter(
        lambda _s, _u, _c: json.dumps({
            "answer": "Cannot be answered from the provided evidence.",
            "evidence_ids": [],
            "is_unanswerable": True,
        })
    )
    gen_abs = LLMGenerator(
        config=LLMGenerationConfig(provider="mock", model="mock-gen", min_request_interval_seconds=0.0),
        adapter=mock_abstain,
        sleep_fn=lambda _: None,
    )
    r_abs = gen_abs.generate("What optimizer was used?", ctx)
    assert r_abs.is_abstention is True
    assert r_abs.execution_status == "abstained"

    # 3. Invalid JSON exhausts retries -> execution_status='failed' (distinct from abstention!)
    mock_bad = MockJudgeAdapter(lambda _s, _u, _c: "not json at all")
    gen_bad = LLMGenerator(
        config=LLMGenerationConfig(provider="mock", model="mock-gen", max_retries=1, backoff_base_seconds=0.0, min_request_interval_seconds=0.0),
        adapter=mock_bad,
        sleep_fn=lambda _: None,
    )
    r_bad = gen_bad.generate("Question?", ctx)
    assert r_bad.execution_status == "failed"
    assert r_bad.is_abstention is False
    assert r_bad.generated_answer == ""
    assert "Validation error" in (r_bad.error_message or "")

    # 4. Provider error (non-retryable) -> execution_status='failed'
    class BrokenAdapter(BaseLLMJudgeAdapter):
        @property
        def provider_name(self): return "broken"
        @property
        def evaluation_mode(self): return "real"
        def invoke_raw(self, s, u, c): raise JudgeProviderError("HTTP 401 unauthorized", retryable=False)

    gen_err = LLMGenerator(
        config=LLMGenerationConfig(provider="gemini", model="gemini-2.5-flash", min_request_interval_seconds=0.0),
        adapter=BrokenAdapter(),
        sleep_fn=lambda _: None,
    )
    r_err = gen_err.generate("Question?", ctx)
    assert r_err.execution_status == "failed"
    assert "401" in (r_err.error_message or "")
    print("PASS: test_llm_generator_validation_abstention_and_errors")


if __name__ == "__main__":
    print("=" * 70)
    print("Running RAG Context Builder & Generation Unit Tests")
    print("=" * 70)
    test_context_builder_dedup_labels_and_budget()
    test_context_builder_empty_and_rank1_oversized()
    test_citation_validation_filters_hallucinations()
    test_extractive_baseline_grounded_and_abstention()
    test_llm_generator_validation_abstention_and_errors()
    print("=" * 70)
    print("ALL 5 GENERATION TESTS PASSED!")
    print("=" * 70)
