"""Blind Human Validation & Human-vs-LLM Agreement endpoints reusing Step 5.2 annotation persistence."""
from __future__ import annotations

import datetime
from typing import Any, Dict
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.evaluation.human_annotation_server import (
    DEFAULT_ANNOTATIONS_CSV_PATH,
    DEFAULT_ANNOTATIONS_JSON_PATH,
    DEFAULT_LLM_RUNS_DIR,
    DEFAULT_TEMPLATE_PATH,
    _load_or_init_worksheet,
    _pair_submitted_human_with_llm,
    _persist_worksheet,
    _sanitize_sample_for_blind_view,
)
from app.core.evaluation.human_validation import (
    VALID_HUMAN_VERDICTS,
    compute_human_llm_agreement,
    normalize_human_verdict,
    save_human_validation_records_to_db,
)
from app.db.database import get_db
from app.schemas.api_schemas import HumanAnnotationSubmissionRequest

router = APIRouter(prefix="/human-validation", tags=["Human Validation"])

TEMPLATE_PATH = DEFAULT_TEMPLATE_PATH
ANNOTATIONS_JSON_PATH = DEFAULT_ANNOTATIONS_JSON_PATH
ANNOTATIONS_CSV_PATH = DEFAULT_ANNOTATIONS_CSV_PATH
LLM_RUNS_DIR = DEFAULT_LLM_RUNS_DIR


@router.get("/samples")
def get_blind_human_validation_samples() -> Dict[str, Any]:
    """Returns strictly blind annotation samples (all LLM judge fields stripped)."""
    worksheet = _load_or_init_worksheet(TEMPLATE_PATH, ANNOTATIONS_JSON_PATH)
    samples = [_sanitize_sample_for_blind_view(s) for s in worksheet["samples"]]
    annotated_count = sum(
        1 for s in samples if normalize_human_verdict(s.get("human_faithfulness_verdict")) is not None
    )
    return {
        "metadata": worksheet["metadata"],
        "total_samples": len(samples),
        "annotated_count": annotated_count,
        "samples": samples,
    }


@router.post("/samples/{sample_id}")
def submit_human_annotation(
    sample_id: str,
    body: HumanAnnotationSubmissionRequest,
) -> Dict[str, Any]:
    """Saves or updates a human annotation verdict and persists save/resume progress to JSON & CSV."""
    worksheet = _load_or_init_worksheet(TEMPLATE_PATH, ANNOTATIONS_JSON_PATH)
    samples = worksheet["samples"]
    target = next((s for s in samples if s.get("sample_id") == sample_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Sample ID not found: {sample_id}")

    raw_verdict = (body.human_faithfulness_verdict or "").strip()
    if raw_verdict == "":
        normalized_verdict = ""
        annotated_ts = ""
    else:
        try:
            normalized_verdict = normalize_human_verdict(raw_verdict)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if normalized_verdict is None:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid verdict '{raw_verdict}'. Allowed: {list(VALID_HUMAN_VERDICTS)}",
            )
        annotated_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

    rel_val: Any = ""
    if body.human_relevance_score is not None:
        rel_val = round(float(body.human_relevance_score), 4)

    target["human_faithfulness_verdict"] = normalized_verdict
    target["human_relevance_score"] = rel_val
    target["human_notes"] = (body.human_notes or "").strip()
    target["annotated_at_utc"] = annotated_ts

    worksheet["metadata"]["last_updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    _persist_worksheet(worksheet, ANNOTATIONS_JSON_PATH, ANNOTATIONS_CSV_PATH)

    annotated_count = sum(
        1 for s in samples if normalize_human_verdict(s.get("human_faithfulness_verdict")) is not None
    )
    return {
        "status": "saved",
        "annotated_count": annotated_count,
        "total_samples": len(samples),
        "sample": _sanitize_sample_for_blind_view(target),
    }


@router.get("/agreement")
def get_human_llm_agreement() -> Dict[str, Any]:
    """Computes agreement ONLY over samples that already have genuine submitted human labels."""
    worksheet = _load_or_init_worksheet(TEMPLATE_PATH, ANNOTATIONS_JSON_PATH)
    samples = worksheet["samples"]
    submitted, paired_llm, comparison_rows = _pair_submitted_human_with_llm(
        samples, LLM_RUNS_DIR
    )
    if not submitted:
        return {
            "status": "pending_human_labels",
            "annotated_count": 0,
            "total_samples": len(samples),
            "agreement": None,
            "submitted_comparisons": [],
        }

    agreement = compute_human_llm_agreement(
        human_annotations=submitted,
        llm_results=paired_llm,
        require_real_llm=True,
    )
    return {
        "status": "computed" if agreement.get("evaluated_samples", 0) > 0 else "pending_llm_pairs",
        "annotated_count": len(submitted),
        "total_samples": len(samples),
        "agreement": agreement,
        "submitted_comparisons": comparison_rows,
    }


@router.post("/sync-db")
def sync_human_annotations_to_db(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Syncs genuine submitted human-vs-LLM pairs into SQLite HumanValidationSample table."""
    worksheet = _load_or_init_worksheet(TEMPLATE_PATH, ANNOTATIONS_JSON_PATH)
    submitted, paired_llm, _ = _pair_submitted_human_with_llm(
        worksheet["samples"], LLM_RUNS_DIR
    )
    if not submitted:
        return {"status": "pending_human_labels", "synced_rows": 0}

    llm_by_qid = {res.question_id: res for res in paired_llm}
    synced = save_human_validation_records_to_db(db, submitted, llm_by_qid)
    return {"status": "synced", "synced_rows": synced}
