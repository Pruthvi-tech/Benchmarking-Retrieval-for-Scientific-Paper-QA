"""SQLAlchemy Declarative ORM models for scientific-paper QA benchmarking."""

import datetime
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship
from app.db.database import Base


class Paper(Base):
    """Scientific paper record from QASPER corpus."""

    __tablename__ = "papers"

    paper_id = Column(String(64), primary_key=True, index=True)
    title = Column(String(512), nullable=False)
    abstract = Column(Text, nullable=False)
    full_sections_json = Column(Text, nullable=False)  # JSON-encoded sections list
    metadata_json = Column(Text, nullable=True)  # JSON-encoded metadata (authors, year)
    split = Column(String(16), default="test", index=True)  # train / dev / test
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    questions = relationship("Question", back_populates="paper", cascade="all, delete-orphan")
    chunks = relationship("Chunk", back_populates="paper", cascade="all, delete-orphan")


class Question(Base):
    """Human-authored scientific question associated with a paper."""

    __tablename__ = "questions"

    question_id = Column(String(64), primary_key=True, index=True)
    paper_id = Column(String(64), ForeignKey("papers.paper_id", ondelete="CASCADE"), nullable=False, index=True)
    question_text = Column(Text, nullable=False)
    question_type = Column(String(32), default="extractive", index=True)  # extractive, abstractive, yes_no, unanswerable

    paper = relationship("Paper", back_populates="questions")
    ground_truths = relationship("GroundTruth", back_populates="question", cascade="all, delete-orphan")
    experiment_results = relationship("ExperimentResult", back_populates="question", cascade="all, delete-orphan")


class GroundTruth(Base):
    """Reference answer and gold evidence spans."""

    __tablename__ = "ground_truths"

    answer_id = Column(String(64), primary_key=True, index=True)
    question_id = Column(String(64), ForeignKey("questions.question_id", ondelete="CASCADE"), nullable=False, index=True)
    reference_answer = Column(Text, nullable=False)
    answer_type = Column(String(32), default="extractive", index=True)  # extractive, abstractive, yes_no, unanswerable
    gold_evidence_spans_json = Column(Text, nullable=False)  # JSON list of {text, alignment_status, matched_section, ...}
    raw_annotation_json = Column(Text, nullable=True)  # Original QASPER answer dict
    is_answerable = Column(Boolean, default=True)

    question = relationship("Question", back_populates="ground_truths")
    chunk_mappings = relationship("ChunkEvidenceMapping", back_populates="ground_truth", cascade="all, delete-orphan")


class Chunk(Base):
    """Partitioned text chunk from a scientific paper under a specific strategy."""

    __tablename__ = "chunks"

    chunk_id = Column(String(64), primary_key=True, index=True)
    paper_id = Column(String(64), ForeignKey("papers.paper_id", ondelete="CASCADE"), nullable=False, index=True)
    chunking_strategy = Column(String(32), nullable=False, index=True)  # fixed, semantic, section_aware
    chunk_size = Column(Integer, default=512)
    chunk_overlap = Column(Integer, default=50)
    chunk_index = Column(Integer, nullable=False)
    section_title = Column(String(256), nullable=True)
    content = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=False)

    paper = relationship("Paper", back_populates="chunks")
    evidence_mappings = relationship("ChunkEvidenceMapping", back_populates="chunk", cascade="all, delete-orphan")


class ChunkEvidenceMapping(Base):
    """Explicit mapping linking a chunk to a gold evidence span."""

    __tablename__ = "chunk_evidence_mappings"

    mapping_id = Column(String(64), primary_key=True, index=True)
    chunk_id = Column(String(64), ForeignKey("chunks.chunk_id", ondelete="CASCADE"), nullable=False, index=True)
    answer_id = Column(String(64), ForeignKey("ground_truths.answer_id", ondelete="CASCADE"), nullable=False, index=True)
    overlap_ratio = Column(Float, default=0.0)
    is_gold_evidence = Column(Boolean, default=False, index=True)
    match_type = Column(String(32), default="none")  # exact | high_overlap | partial_overlap | none

    chunk = relationship("Chunk", back_populates="evidence_mappings")
    ground_truth = relationship("GroundTruth", back_populates="chunk_mappings")


class Experiment(Base):
    """Metadata and execution parameters for a controlled benchmarking run."""

    __tablename__ = "experiments"

    experiment_id = Column(String(64), primary_key=True, index=True)
    experiment_name = Column(String(128), nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    chunking_strategy = Column(String(32), nullable=False)
    chunk_size = Column(Integer, default=512)
    chunk_overlap = Column(Integer, default=50)
    retrieval_method = Column(String(32), nullable=False)  # bm25, dense, hybrid
    embedding_model = Column(String(64), nullable=True)
    top_k = Column(Integer, default=5)
    generator_model = Column(String(64), default="mock")
    metrics_summary_json = Column(Text, nullable=True)  # JSON summary: Recall@K, MRR, EM, F1, Faithfulness
    status = Column(String(32), default="pending", index=True)  # pending, running, completed, failed
    notes = Column(Text, nullable=True)

    results = relationship("ExperimentResult", back_populates="experiment", cascade="all, delete-orphan")


class ExperimentResult(Base):
    """Per-question evaluation result within an experiment run."""

    __tablename__ = "experiment_results"

    result_id = Column(String(64), primary_key=True, index=True)
    experiment_id = Column(String(64), ForeignKey("experiments.experiment_id", ondelete="CASCADE"), nullable=False, index=True)
    question_id = Column(String(64), ForeignKey("questions.question_id", ondelete="CASCADE"), nullable=False, index=True)
    retrieved_chunk_ids_json = Column(Text, nullable=False)  # JSON ranked list of chunk_ids
    recall_at_1 = Column(Float, default=0.0)
    recall_at_3 = Column(Float, default=0.0)
    recall_at_5 = Column(Float, default=0.0)
    recall_at_10 = Column(Float, default=0.0)
    reciprocal_rank = Column(Float, default=0.0)
    generated_answer = Column(Text, nullable=True)
    exact_match = Column(Float, default=0.0)
    token_f1 = Column(Float, default=0.0)
    faithfulness_score = Column(Float, default=0.0)
    faithfulness_rationale = Column(Text, nullable=True)

    experiment = relationship("Experiment", back_populates="results")
    question = relationship("Question", back_populates="experiment_results")
    human_validation = relationship("HumanValidationSample", back_populates="result", uselist=False, cascade="all, delete-orphan")


class HumanValidationSample(Base):
    """Validation sample for assessing agreement between human and LLM judge."""

    __tablename__ = "human_validation_samples"

    sample_id = Column(String(64), primary_key=True, index=True)
    result_id = Column(String(64), ForeignKey("experiment_results.result_id", ondelete="CASCADE"), nullable=False, index=True)
    human_faithfulness_score = Column(Float, nullable=False)  # 0.0 to 1.0
    llm_faithfulness_score = Column(Float, nullable=False)    # 0.0 to 1.0
    human_notes = Column(Text, nullable=True)

    result = relationship("ExperimentResult", back_populates="human_validation")
