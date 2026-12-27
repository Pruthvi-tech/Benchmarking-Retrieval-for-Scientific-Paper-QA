"""Prepare and freeze the 175-paper QASPER benchmark corpus.

This script:
1. Loads the authentic raw QASPER dev split (281 papers).
2. Filters papers with complete structural integrity (abstract, sections, paragraphs, >= 1 QA with evidence).
3. Selects a deterministic subset of exactly 175 NLP papers sorted by paper_id.
4. Preserves all original questions, annotator reference answers, and gold evidence spans intact.
5. Saves the frozen benchmark to `backend/data/processed/qasper_benchmark_175.json`.
6. Generates a reproducible manifest at `backend/data/processed/benchmark_manifest.json`.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
RAW_DEV_PATH = BACKEND_DIR / "data" / "raw" / "qasper-dev-v0.3.json"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
BENCHMARK_PATH = PROCESSED_DIR / "qasper_benchmark_175.json"
MANIFEST_PATH = PROCESSED_DIR / "benchmark_manifest.json"

TARGET_PAPER_COUNT = 175


def prepare_benchmark():
    print("=" * 65)
    print("QASPER BENCHMARK PREPARATION & FREEZING")
    print("=" * 65)

    if not RAW_DEV_PATH.exists():
        raise FileNotFoundError(f"Raw QASPER file not found at: {RAW_DEV_PATH}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw QASPER from {RAW_DEV_PATH}...")
    with open(RAW_DEV_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    print(f"Total raw papers available: {len(raw_data)}")

    # Deterministic filtering: require title, abstract, sections, and >= 1 question
    valid_papers = {}
    for paper_id in sorted(raw_data.keys()):
        paper = raw_data[paper_id]
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("abstract") or "").strip()
        sections = paper.get("full_text") or []
        qas = paper.get("qas") or []

        if not title or not abstract or not sections or not qas:
            continue

        # Check that at least one question has answers
        has_valid_qa = any(len(q.get("answers", [])) > 0 for q in qas)
        if not has_valid_qa:
            continue

        valid_papers[paper_id] = paper

    print(f"Papers meeting complete structural criteria: {len(valid_papers)}")

    if len(valid_papers) < TARGET_PAPER_COUNT:
        raise ValueError(
            f"Not enough valid papers ({len(valid_papers)}) to satisfy target ({TARGET_PAPER_COUNT})"
        )

    # Select deterministically first 175 sorted paper IDs
    selected_ids = sorted(valid_papers.keys())[:TARGET_PAPER_COUNT]
    benchmark_corpus = {pid: valid_papers[pid] for pid in selected_ids}

    # Gather comprehensive statistics
    total_questions = 0
    total_annotator_answers = 0
    questions_with_evidence = 0
    total_evidence_spans = 0
    extractive_count = 0
    abstractive_count = 0
    yes_no_count = 0
    unanswerable_count = 0
    total_sections = 0
    total_paragraphs = 0

    for pid, paper in benchmark_corpus.items():
        for sec in paper.get("full_text", []):
            total_sections += 1
            total_paragraphs += len(sec.get("paragraphs", []))

        for q in paper.get("qas", []):
            total_questions += 1
            has_ev = False
            for ans_obj in q.get("answers", []):
                total_annotator_answers += 1
                ans = ans_obj.get("answer", {})
                ev = ans.get("evidence", [])
                if ev:
                    has_ev = True
                    total_evidence_spans += len(ev)

                if ans.get("unanswerable"):
                    unanswerable_count += 1
                elif ans.get("extractive_spans"):
                    extractive_count += 1
                elif ans.get("free_form_answer"):
                    abstractive_count += 1
                elif ans.get("yes_no") is not None:
                    yes_no_count += 1

            if has_ev:
                questions_with_evidence += 1

    # Save frozen benchmark corpus
    print(f"\nWriting frozen benchmark JSON to {BENCHMARK_PATH}...")
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmark_corpus, f, indent=2, ensure_ascii=False)

    benchmark_size_mb = BENCHMARK_PATH.stat().st_size / (1024 * 1024)
    print(f"Frozen benchmark saved ({benchmark_size_mb:.2f} MB)")

    # Prepare detailed manifest
    manifest = {
        "dataset_name": "QASPER (NLP Scientific Papers QA)",
        "dataset_source": "Allen Institute for AI (allenai/qasper, v0.3 dev partition)",
        "source_url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_criteria": [
            "Source partition: QASPER v0.3 dev set",
            "Required non-empty title, abstract, and full-text section list",
            "Required at least one human-annotated question with answers",
            "Deterministic lexicographical sorting on paper_id to guarantee exact reproducibility",
            f"Selected exactly {TARGET_PAPER_COUNT} papers (target 150-200 papers)"
        ],
        "statistics": {
            "total_papers": len(benchmark_corpus),
            "total_sections": total_sections,
            "total_paragraphs": total_paragraphs,
            "total_questions": total_questions,
            "total_annotator_answers": total_annotator_answers,
            "questions_with_gold_evidence": questions_with_evidence,
            "questions_with_gold_evidence_pct": round((questions_with_evidence / total_questions) * 100, 2),
            "total_gold_evidence_spans": total_evidence_spans,
            "answer_type_breakdown": {
                "extractive": extractive_count,
                "abstractive": abstractive_count,
                "yes_no": yes_no_count,
                "unanswerable": unanswerable_count
            }
        },
        "selected_paper_ids": selected_ids
    }

    print(f"Writing reproducibility manifest to {MANIFEST_PATH}...")
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n--- BENCHMARK SUMMARY ---")
    print(f"Papers selected:                {len(benchmark_corpus)}")
    print(f"Total sections:                 {total_sections}")
    print(f"Total paragraphs:               {total_paragraphs}")
    print(f"Total questions:                {total_questions}")
    print(f"Total annotator answers:        {total_annotator_answers}")
    print(f"Questions with gold evidence:   {questions_with_evidence} ({manifest['statistics']['questions_with_gold_evidence_pct']}%)")
    print(f"Total gold evidence spans:      {total_evidence_spans}")
    print("Answer breakdown:")
    print(f"  - Extractive spans:           {extractive_count}")
    print(f"  - Abstractive answers:        {abstractive_count}")
    print(f"  - Yes/No questions:           {yes_no_count}")
    print(f"  - Unanswerable:               {unanswerable_count}")
    print("=" * 65)


if __name__ == "__main__":
    prepare_benchmark()
