"""Unit tests to verify QASPER benchmark integrity and evidence preservation."""

import json
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

BENCHMARK_PATH = backend_dir / "data" / "processed" / "qasper_benchmark_175.json"
MANIFEST_PATH = backend_dir / "data" / "processed" / "benchmark_manifest.json"


def test_benchmark_file_exists():
    assert BENCHMARK_PATH.exists(), f"Benchmark file does not exist: {BENCHMARK_PATH}"
    assert MANIFEST_PATH.exists(), f"Manifest file does not exist: {MANIFEST_PATH}"


def test_paper_count_and_structure():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 175, f"Expected 175 papers, found {len(data)}"

    for pid, paper in data.items():
        assert isinstance(pid, str) and len(pid) > 0, f"Invalid paper_id: {pid}"
        assert "title" in paper and len(paper["title"].strip()) > 0, f"Missing title in {pid}"
        assert "abstract" in paper and len(paper["abstract"].strip()) > 0, f"Missing abstract in {pid}"
        assert "full_text" in paper and len(paper["full_text"]) > 0, f"Missing full_text in {pid}"
        assert "qas" in paper and len(paper["qas"]) > 0, f"Missing qas in {pid}"


def test_questions_and_gold_evidence_preserved():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_questions = 0
    total_evidence_spans = 0
    question_ids = set()

    for pid, paper in data.items():
        for qa in paper["qas"]:
            total_questions += 1
            qid = qa["question_id"]
            assert qid not in question_ids, f"Duplicate question_id: {qid}"
            question_ids.add(qid)
            assert len(qa["question"].strip()) > 0, f"Empty question text in {qid}"

            for ans_obj in qa.get("answers", []):
                ans = ans_obj.get("answer", {})
                evidence = ans.get("evidence", [])
                for ev in evidence:
                    assert isinstance(ev, str) and len(ev.strip()) > 0, f"Empty evidence span in {qid}"
                    total_evidence_spans += 1

    assert total_questions == 606, f"Expected 606 questions, found {total_questions}"
    assert total_evidence_spans == 1560, f"Expected 1560 evidence spans, found {total_evidence_spans}"


def test_manifest_consistency():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["statistics"]["total_papers"] == 175
    assert manifest["statistics"]["total_questions"] == 606
    assert manifest["statistics"]["total_gold_evidence_spans"] == 1560
    assert len(manifest["selected_paper_ids"]) == 175


if __name__ == "__main__":
    test_benchmark_file_exists()
    test_paper_count_and_structure()
    test_questions_and_gold_evidence_preserved()
    test_manifest_consistency()
    print("All QASPER benchmark integrity tests passed successfully! [OK]")
