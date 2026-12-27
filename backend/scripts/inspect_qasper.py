"""Inspect the structure and schema of the raw QASPER dataset."""

import json
from pathlib import Path

raw_dev = Path("E:/Major project/backend/data/raw/qasper-dev-v0.3.json")
with open(raw_dev, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total papers in qasper-dev: {len(data)}")

paper_ids = list(data.keys())
sample_id = paper_ids[0]
sample = data[sample_id]

print("\n--- SAMPLE PAPER METADATA ---")
print(f"Paper ID: {sample_id}")
print(f"Title: {sample.get('title')}")
print(f"Abstract: {sample.get('abstract', '')[:160]}...")
print(f"Keys in paper object: {list(sample.keys())}")

print("\n--- FULL TEXT STRUCTURE ---")
full_text = sample.get("full_text", [])
print(f"Total sections: {len(full_text)}")
for i, section in enumerate(full_text[:3]):
    sec_name = section.get("section_name")
    paras = section.get("paragraphs", [])
    print(f"  Section {i}: '{sec_name}' ({len(paras)} paragraphs)")
    if paras:
        print(f"    Para 0 preview: {paras[0][:100]}...")

print("\n--- QUESTIONS & ANSWERS (QAS) ---")
qas = sample.get("qas", [])
print(f"Total questions for this paper: {len(qas)}")
for i, qa in enumerate(qas[:3]):
    print(f"\nQuestion {i + 1}:")
    print(f"  Question ID: {qa.get('question_id')}")
    print(f"  Question: {qa.get('question')}")
    answers = qa.get("answers", [])
    print(f"  Number of annotator answers: {len(answers)}")
    for j, ans_wrapper in enumerate(answers):
        ans = ans_wrapper.get("answer", {})
        print(f"    Annotator {j + 1}:")
        print(f"      unanswerable: {ans.get('unanswerable')}")
        print(f"      extractive_spans: {ans.get('extractive_spans')}")
        print(f"      free_form_answer: {ans.get('free_form_answer')}")
        print(f"      yes_no: {ans.get('yes_no')}")
        evidence = ans.get("evidence", [])
        print(f"      gold evidence spans count: {len(evidence)}")
        if evidence:
            print(f"      gold evidence preview: {evidence[:2]}")

# Collect corpus-wide statistics across all papers in dev set
total_questions = sum(len(p.get("qas", [])) for p in data.values())
questions_with_evidence = 0
total_evidence_spans = 0

for p in data.values():
    for q in p.get("qas", []):
        has_ev = False
        for a in q.get("answers", []):
            ev_list = a.get("answer", {}).get("evidence", [])
            if ev_list:
                has_ev = True
                total_evidence_spans += len(ev_list)
        if has_ev:
            questions_with_evidence += 1

print("\n--- CORPUS-WIDE STATISTICS (qasper-dev) ---")
print(f"Total papers: {len(data)}")
print(f"Total questions: {total_questions}")
print(f"Questions with gold evidence: {questions_with_evidence} ({(questions_with_evidence/total_questions)*100:.1f}%)")
print(f"Total gold evidence spans: {total_evidence_spans}")
