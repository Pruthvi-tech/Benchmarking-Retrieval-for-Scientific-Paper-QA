"""Local blind human faithfulness annotation server & agreement integration (Step 5.2).

Serves a lightweight FastAPI web UI on localhost so a human reviewer can annotate the
20-sample blind worksheet (`ofat_v2_human_validation_template.json`) with save/resume
persistence, while strictly hiding all LLM-as-a-Judge verdicts until after genuine
human labels have been submitted.
"""
from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.config import settings
from app.core.evaluation.faithfulness_metrics import FaithfulnessEvalResult
from app.core.evaluation.human_validation import (
    FAITHFULNESS_RUBRIC,
    HUMAN_ANNOTATION_INSTRUCTIONS,
    VALID_HUMAN_VERDICTS,
    VERDICT_TO_SCORE,
    compute_human_llm_agreement,
    normalize_human_verdict,
    save_human_validation_records_to_db,
)
from app.db.database import SessionLocal

DEFAULT_TEMPLATE_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_v2_human_validation_template.json"
)
DEFAULT_ANNOTATIONS_JSON_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_v2_human_annotations_submitted.json"
)
DEFAULT_ANNOTATIONS_CSV_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_v2_human_annotations_submitted.csv"
)
DEFAULT_LLM_RUNS_DIR = settings.DATA_PROCESSED_DIR / "ofat_llm_v2_runs"

FORBIDDEN_LLM_KEYS = {
    "faithfulness_verdict",
    "faithfulness_score",
    "llm_faithfulness_verdict",
    "llm_faithfulness_score",
    "supported_claims",
    "unsupported_claims",
    "supporting_evidence_ids",
    "brief_justification",
    "llm_justification",
    "judge_model",
}


class SampleAnnotationUpdate(BaseModel):
    human_faithfulness_verdict: str = ""
    human_relevance_score: Optional[Any] = None
    human_notes: str = ""


def _sanitize_sample_for_blind_view(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Strips any LLM judge keys defensively before returning sample data to UI."""
    clean = {k: v for k, v in sample.items() if k not in FORBIDDEN_LLM_KEYS}
    clean.setdefault("human_faithfulness_verdict", "")
    clean.setdefault("human_relevance_score", "")
    clean.setdefault("human_notes", "")
    clean.setdefault("annotated_at_utc", "")
    return clean


def _load_or_init_worksheet(
    template_path: Path,
    output_json_path: Path,
) -> Dict[str, Any]:
    """Loads saved annotations if present; otherwise initializes from blind template."""
    source_path = output_json_path if output_json_path.exists() else template_path
    if not source_path.exists():
        raise FileNotFoundError(
            f"Neither saved annotation file ({output_json_path}) nor blind template ({template_path}) exists."
        )

    with open(source_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data.get("samples", []) if isinstance(data, dict) else data
    sanitized = [_sanitize_sample_for_blind_view(s) for s in samples]
    meta = dict(data.get("metadata", {})) if isinstance(data, dict) else {}
    meta.setdefault("purpose", "Blind Human Faithfulness Validation Worksheet")
    meta["blind_protocol"] = True
    meta["sample_count"] = len(sanitized)
    meta.setdefault("rubric", FAITHFULNESS_RUBRIC)
    meta.setdefault("instructions", HUMAN_ANNOTATION_INSTRUCTIONS)
    return {"metadata": meta, "samples": sanitized}


def _persist_worksheet(
    payload: Dict[str, Any],
    output_json_path: Path,
    output_csv_path: Optional[Path] = None,
) -> None:
    """Atomically saves submitted annotations to JSON and CSV."""
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = output_json_path.with_suffix(".json.tmp")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_json.replace(output_json_path)

    if output_csv_path is not None:
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "sample_id",
            "result_id",
            "question_id",
            "paper_id",
            "chunking_strategy",
            "retrieval_method",
            "question_type",
            "question_text",
            "retrieved_passages_formatted",
            "generated_answer",
            "human_faithfulness_verdict",
            "human_relevance_score",
            "human_notes",
            "annotated_at_utc",
        ]
        tmp_csv = output_csv_path.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in payload.get("samples", []):
                passages = s.get("retrieved_passages", [])
                formatted = "\n\n".join(
                    f"[{p.get('chunk_id', 'unknown')} | {p.get('section_title') or 'No Section'}]\n{p.get('content', '')}"
                    for p in passages
                )
                writer.writerow({
                    "sample_id": s.get("sample_id", ""),
                    "result_id": s.get("result_id") or "",
                    "question_id": s.get("question_id", ""),
                    "paper_id": s.get("paper_id") or "",
                    "chunking_strategy": s.get("chunking_strategy", ""),
                    "retrieval_method": s.get("retrieval_method", ""),
                    "question_type": s.get("question_type", ""),
                    "question_text": s.get("question_text", ""),
                    "retrieved_passages_formatted": formatted,
                    "generated_answer": s.get("generated_answer", ""),
                    "human_faithfulness_verdict": s.get("human_faithfulness_verdict", ""),
                    "human_relevance_score": s.get("human_relevance_score", ""),
                    "human_notes": s.get("human_notes", ""),
                    "annotated_at_utc": s.get("annotated_at_utc", ""),
                })
        tmp_csv.replace(output_csv_path)


def _load_real_llm_judge_results(
    llm_runs_dir: Path,
) -> Tuple[Dict[str, FaithfulnessEvalResult], Dict[Tuple[str, str], FaithfulnessEvalResult]]:
    """Loads persisted real LLM judge FaithfulnessEvalResult objects keyed by result_id and (config_pair, qid)."""
    by_result_id: Dict[str, FaithfulnessEvalResult] = {}
    by_cfg_qid: Dict[Tuple[str, str], FaithfulnessEvalResult] = {}

    if not llm_runs_dir.exists():
        return by_result_id, by_cfg_qid

    for path in sorted(llm_runs_dir.glob("exp_ofat_v2_*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                art = json.load(f)
        except Exception:
            continue

        exp_id = (art.get("summary") or {}).get("experiment_id") or path.stem
        faith_block = art.get("faithfulness_sample_5") or {}
        for raw_res in faith_block.get("results") or []:
            try:
                res_obj = FaithfulnessEvalResult(**raw_res)
            except Exception:
                continue
            if res_obj.evaluation_mode == "mock" or not res_obj.is_valid:
                continue
            rid = f"res_{exp_id}_{res_obj.question_id[:16]}"
            by_result_id[rid] = res_obj
            rcfg = res_obj.retrieval_config or {}
            cfg_key = f"{rcfg.get('chunking_strategy', '')}:{rcfg.get('retrieval_method', '')}"
            by_cfg_qid[(cfg_key, res_obj.question_id)] = res_obj

    return by_result_id, by_cfg_qid


def _pair_submitted_human_with_llm(
    samples: List[Dict[str, Any]],
    llm_runs_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[FaithfulnessEvalResult], List[Dict[str, Any]]]:
    """Pairs ONLY genuine submitted human annotations against real LLM judge verdicts."""
    by_result_id, by_cfg_qid = _load_real_llm_judge_results(llm_runs_dir)

    submitted_annotations: List[Dict[str, Any]] = []
    paired_llm_results: List[FaithfulnessEvalResult] = []
    paired_rows_for_ui: List[Dict[str, Any]] = []

    for s in samples:
        verdict = normalize_human_verdict(s.get("human_faithfulness_verdict"))
        if verdict is None:
            continue  # Strictly exclude unannotated samples from agreement & reveal!

        rid = s.get("result_id") or ""
        qid = s.get("question_id") or ""
        cfg_key = f"{s.get('chunking_strategy', '')}:{s.get('retrieval_method', '')}"

        llm_res = by_result_id.get(rid) or by_cfg_qid.get((cfg_key, qid))
        ann_record = {
            "sample_id": s.get("sample_id"),
            "result_id": rid or None,
            "question_id": qid,
            "human_faithfulness_verdict": verdict,
            "human_faithfulness_score": VERDICT_TO_SCORE[verdict],
            "human_relevance_score": (
                float(s["human_relevance_score"])
                if str(s.get("human_relevance_score", "")).strip() != ""
                else None
            ),
            "human_notes": (s.get("human_notes") or "").strip(),
        }
        submitted_annotations.append(ann_record)

        if llm_res is not None:
            # Attach sample_id so compute_human_llm_agreement pairs cleanly by sample_id
            llm_copy = llm_res.model_copy(deep=True)
            llm_copy.retrieval_config = dict(llm_copy.retrieval_config or {})
            llm_copy.retrieval_config["sample_id"] = s.get("sample_id")
            paired_llm_results.append(llm_copy)

        paired_rows_for_ui.append({
            "sample_id": s.get("sample_id"),
            "question_id": qid,
            "question_text": s.get("question_text", ""),
            "human_verdict": verdict,
            "human_score": VERDICT_TO_SCORE[verdict],
            "human_relevance_score": ann_record["human_relevance_score"],
            "llm_verdict": llm_res.faithfulness_verdict if llm_res else None,
            "llm_score": llm_res.faithfulness_score if llm_res else None,
            "llm_justification": llm_res.brief_justification if llm_res else None,
            "llm_available": llm_res is not None,
            "agrees": (verdict == llm_res.faithfulness_verdict) if llm_res else None,
        })

    return submitted_annotations, paired_llm_results, paired_rows_for_ui


def _render_annotation_html() -> str:
    """Returns a self-contained offline-safe HTML/CSS/JS annotation interface."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Blind Human Faithfulness Annotation Studio — Step 5.2</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #273549;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --good: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    padding: 16px 24px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    background: #111827;
  }
  header h1 { margin: 0; font-size: 18px; }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px;
    background: var(--panel-alt); color: var(--accent); border: 1px solid var(--border);
  }
  .container { max-width: 1240px; margin: 0 auto; padding: 20px; display: grid; grid-template-columns: 280px 1fr; gap: 20px; }
  @media (max-width: 900px) { .container { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }
  .progress-wrap { background: var(--panel-alt); height: 10px; border-radius: 999px; overflow: hidden; margin: 10px 0; }
  .progress-fill { background: var(--good); height: 100%; width: 0%; transition: width 0.25s; }
  .sample-list { display: flex; flex-direction: column; gap: 6px; max-height: 62vh; overflow-y: auto; margin-top: 12px; }
  .sample-btn {
    text-align: left; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-alt); color: var(--text); cursor: pointer; font-size: 13px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .sample-btn.active { border-color: var(--accent); background: #1e3a5f; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: #64748b; flex-shrink: 0; }
  .dot.done { background: var(--good); }
  .meta-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .section-title { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 14px 0 6px; }
  .answer-box {
    background: #0b1324; border: 1px solid var(--border); border-radius: 8px; padding: 14px;
    white-space: pre-wrap; font-size: 14px;
  }
  .passage {
    background: var(--panel-alt); border-left: 3px solid var(--accent); border-radius: 6px;
    padding: 12px; margin-bottom: 10px; font-size: 13px;
  }
  .passage-hdr { font-size: 12px; color: var(--accent); margin-bottom: 6px; font-weight: 600; }
  .verdict-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 10px 0; }
  @media (max-width: 700px) { .verdict-grid { grid-template-columns: 1fr; } }
  .verdict-opt {
    border: 1px solid var(--border); border-radius: 8px; padding: 12px; cursor: pointer;
    background: var(--panel-alt); transition: border-color 0.15s;
  }
  .verdict-opt.selected-FAITHFUL { border-color: var(--good); background: rgba(34,197,94,0.14); }
  .verdict-opt.selected-PARTIALLY_FAITHFUL { border-color: var(--warn); background: rgba(245,158,11,0.14); }
  .verdict-opt.selected-UNFAITHFUL { border-color: var(--bad); background: rgba(239,68,68,0.14); }
  textarea, input[type="number"] {
    width: 100%; background: #0b1324; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px; font-family: inherit; font-size: 14px;
  }
  .actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; align-items: center; }
  button.primary {
    background: var(--accent); color: #082f49; border: none; border-radius: 8px;
    padding: 10px 16px; font-weight: 700; cursor: pointer;
  }
  button.secondary {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 14px; cursor: pointer;
  }
  .status-msg { font-size: 13px; color: var(--good); }
  details { margin-top: 12px; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }
  th, td { border: 1px solid var(--border); padding: 6px 8px; text-align: left; }
  th { background: var(--panel-alt); }
</style>
</head>
<body>
<header>
  <div>
    <h1>Blind Human Faithfulness Annotation Studio</h1>
    <div style="font-size:12px;color:var(--muted)">Strictly blind protocol: LLM-as-a-Judge verdicts stay hidden until you submit genuine annotations.</div>
  </div>
  <div style="display:flex;gap:8px;align-items:center;">
    <span id="hdr-progress" class="badge">0 / 0 annotated</span>
    <button class="secondary" onclick="loadAgreement()">Post-Submission Agreement</button>
    <button class="secondary" onclick="syncDb()">Sync Submitted to DB</button>
  </div>
</header>

<div class="container">
  <aside class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong>Samples</strong>
      <select id="filter-select" onchange="renderSidebar()" style="background:var(--panel-alt);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;">
        <option value="all">All</option>
        <option value="pending">Pending</option>
        <option value="done">Completed</option>
      </select>
    </div>
    <div class="progress-wrap"><div id="progress-bar" class="progress-fill"></div></div>
    <div id="sample-list" class="sample-list"></div>

    <details>
      <summary style="cursor:pointer;color:var(--accent);font-size:13px;">Annotation Rubric & Rules</summary>
      <pre id="instructions-box" style="white-space:pre-wrap;font-size:11px;color:var(--muted);margin-top:8px;"></pre>
    </details>
  </aside>

  <main>
    <div class="card" id="workspace-card">
      <div class="meta-row" id="meta-row"></div>
      <div class="section-title">Question</div>
      <div class="answer-box" id="question-box" style="font-weight:600;"></div>

      <div class="section-title">Generated Answer (Evaluate Faithfulness Against Evidence Below)</div>
      <div class="answer-box" id="answer-box"></div>

      <div class="section-title">Retrieved Evidence Passages</div>
      <div id="passages-box"></div>

      <hr style="border-color:var(--border);margin:18px 0;" />

      <div class="section-title">1. Human Faithfulness Verdict (Required)</div>
      <div class="verdict-grid" id="verdict-grid"></div>

      <div style="display:grid;grid-template-columns:220px 1fr;gap:14px;margin-top:10px;">
        <div>
          <div class="section-title">2. Relevance Score (0.0 - 1.0, optional)</div>
          <input id="rel-input" type="number" min="0" max="1" step="0.1" placeholder="e.g. 1.0" />
        </div>
        <div>
          <div class="section-title">3. Reviewer Notes (optional)</div>
          <textarea id="notes-input" rows="2" placeholder="Optional reasoning or edge-case notes..."></textarea>
        </div>
      </div>

      <div class="actions">
        <button class="secondary" onclick="moveSample(-1)">Previous</button>
        <button class="primary" onclick="saveCurrent(true)">Save &amp; Next</button>
        <button class="secondary" onclick="saveCurrent(false)">Save Progress</button>
        <button class="secondary" onclick="clearCurrent()">Clear Sample</button>
        <span id="save-status" class="status-msg"></span>
      </div>
    </div>

    <div class="card" id="agreement-card" style="display:none;margin-top:16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3 style="margin:0;">Human vs. LLM-as-a-Judge Agreement (Submitted Samples Only)</h3>
        <button class="secondary" onclick="document.getElementById('agreement-card').style.display='none'">Hide</button>
      </div>
      <div id="agreement-body" style="margin-top:12px;"></div>
    </div>
  </main>
</div>

<script>
let state = { metadata: {}, samples: [], currentIndex: 0, selectedVerdict: "" };

async function init() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  state.metadata = data.metadata || {};
  state.samples = data.samples || [];
  document.getElementById("instructions-box").textContent = state.metadata.instructions || "";
  const firstPending = state.samples.findIndex(s => !s.human_faithfulness_verdict);
  state.currentIndex = firstPending >= 0 ? firstPending : 0;
  renderAll();
}

function renderAll() {
  renderProgress();
  renderSidebar();
  renderCurrentSample();
}

function renderProgress() {
  const total = state.samples.length;
  const done = state.samples.filter(s => !!s.human_faithfulness_verdict).length;
  const pct = total > 0 ? Math.round((done / total) * 100) : 0;
  document.getElementById("hdr-progress").textContent = `${done} / ${total} annotated (${pct}%)`;
  document.getElementById("progress-bar").style.width = `${pct}%`;
}

function renderSidebar() {
  const filter = document.getElementById("filter-select").value;
  const container = document.getElementById("sample-list");
  container.innerHTML = "";
  state.samples.forEach((s, idx) => {
    const isDone = !!s.human_faithfulness_verdict;
    if (filter === "pending" && isDone) return;
    if (filter === "done" && !isDone) return;
    const btn = document.createElement("button");
    btn.className = "sample-btn" + (idx === state.currentIndex ? " active" : "");
    btn.onclick = () => { state.currentIndex = idx; renderAll(); };
    const lbl = document.createElement("span");
    lbl.textContent = `#${idx + 1} · ${s.question_type || "unknown"} · ${s.chunking_strategy || ""}`;
    const dot = document.createElement("span");
    dot.className = "dot" + (isDone ? " done" : "");
    btn.appendChild(lbl);
    btn.appendChild(dot);
    container.appendChild(btn);
  });
}

function renderCurrentSample() {
  const s = state.samples[state.currentIndex];
  if (!s) return;
  document.getElementById("save-status").textContent = "";
  const metaRow = document.getElementById("meta-row");
  metaRow.innerHTML = "";
  [
    `Sample ${state.currentIndex + 1} / ${state.samples.length}`,
    `ID: ${s.sample_id}`,
    `Paper: ${s.paper_id || "N/A"}`,
    `Type: ${s.question_type || "N/A"}`,
    `Config: ${s.chunking_strategy} + ${s.retrieval_method}`
  ].forEach(txt => {
    const span = document.createElement("span");
    span.className = "badge";
    span.textContent = txt;
    metaRow.appendChild(span);
  });

  document.getElementById("question-box").textContent = s.question_text || "";
  document.getElementById("answer-box").textContent = s.generated_answer || "(empty)";

  const pBox = document.getElementById("passages-box");
  pBox.innerHTML = "";
  const passages = s.retrieved_passages || [];
  if (passages.length === 0) {
    pBox.innerHTML = '<div class="passage">No retrieved passages recorded for this sample.</div>';
  } else {
    passages.forEach((p, i) => {
      const div = document.createElement("div");
      div.className = "passage";
      const hdr = document.createElement("div");
      hdr.className = "passage-hdr";
      hdr.textContent = `Rank ${p.rank || (i + 1)} · ${p.chunk_id || "unknown"} · Section: ${p.section_title || "Unassigned"}`;
      const body = document.createElement("div");
      body.style.whiteSpace = "pre-wrap";
      body.textContent = p.content || "";
      div.appendChild(hdr);
      div.appendChild(body);
      pBox.appendChild(div);
    });
  }

  state.selectedVerdict = s.human_faithfulness_verdict || "";
  renderVerdictButtons();
  document.getElementById("rel-input").value = (s.human_relevance_score !== "" && s.human_relevance_score !== null && s.human_relevance_score !== undefined) ? s.human_relevance_score : "";
  document.getElementById("notes-input").value = s.human_notes || "";
}

function renderVerdictButtons() {
  const options = [
    ["FAITHFUL", "1.0", "All material claims supported by evidence (or proper abstention)."],
    ["PARTIALLY_FAITHFUL", "0.5", "Some claims supported; other material claims unsupported."],
    ["UNFAITHFUL", "0.0", "Contradicts evidence, makes unsupported claims, or empty answer."]
  ];
  const grid = document.getElementById("verdict-grid");
  grid.innerHTML = "";
  options.forEach(([key, score, desc]) => {
    const div = document.createElement("div");
    div.className = "verdict-opt" + (state.selectedVerdict === key ? ` selected-${key}` : "");
    div.onclick = () => { state.selectedVerdict = key; renderVerdictButtons(); };
    div.innerHTML = `<strong>${key}</strong> <span style="color:var(--muted);font-size:12px;">(${score})</span><div style="font-size:12px;color:var(--muted);margin-top:4px;">${desc}</div>`;
    grid.appendChild(div);
  });
}

async function saveCurrent(advanceNext) {
  const s = state.samples[state.currentIndex];
  if (!s) return;
  if (!state.selectedVerdict) {
    document.getElementById("save-status").textContent = "Please choose a faithfulness verdict first.";
    document.getElementById("save-status").style.color = "var(--warn)";
    return;
  }
  const relRaw = document.getElementById("rel-input").value.trim();
  const payload = {
    human_faithfulness_verdict: state.selectedVerdict,
    human_relevance_score: relRaw === "" ? null : parseFloat(relRaw),
    human_notes: document.getElementById("notes-input").value
  };
  const res = await fetch(`/api/samples/${encodeURIComponent(s.sample_id)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById("save-status").textContent = data.detail || "Save failed";
    document.getElementById("save-status").style.color = "var(--bad)";
    return;
  }
  state.samples[state.currentIndex] = data.sample;
  document.getElementById("save-status").textContent = "Saved!";
  document.getElementById("save-status").style.color = "var(--good)";
  if (advanceNext && state.currentIndex < state.samples.length - 1) {
    state.currentIndex += 1;
  }
  renderAll();
}

async function clearCurrent() {
  const s = state.samples[state.currentIndex];
  if (!s) return;
  const res = await fetch(`/api/samples/${encodeURIComponent(s.sample_id)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ human_faithfulness_verdict: "", human_relevance_score: null, human_notes: "" })
  });
  const data = await res.json();
  if (res.ok) {
    state.samples[state.currentIndex] = data.sample;
    renderAll();
    document.getElementById("save-status").textContent = "Cleared sample annotation.";
  }
}

function moveSample(delta) {
  const nxt = state.currentIndex + delta;
  if (nxt >= 0 && nxt < state.samples.length) {
    state.currentIndex = nxt;
    renderAll();
  }
}

async function loadAgreement() {
  const card = document.getElementById("agreement-card");
  const body = document.getElementById("agreement-body");
  card.style.display = "block";
  body.innerHTML = "Computing agreement...";
  const res = await fetch("/api/agreement");
  const data = await res.json();
  if (data.status === "pending_human_labels") {
    body.innerHTML = `<div style="color:var(--warn);">No genuine human annotations have been submitted yet (${data.annotated_count} / ${data.total_samples}). Annotate at least one sample above before viewing agreement or LLM verdicts.</div>`;
    return;
  }
  const agr = data.agreement || {};
  let html = `<div class="meta-row">
    <span class="badge">Submitted Human: ${data.annotated_count} / ${data.total_samples}</span>
    <span class="badge">Paired w/ Real LLM Judge: ${agr.evaluated_samples ?? 0}</span>
    <span class="badge">Cohen's Kappa: ${agr.cohens_kappa !== null && agr.cohens_kappa !== undefined ? agr.cohens_kappa : agr.kappa_status}</span>
    <span class="badge">Agreement: ${agr.percentage_agreement !== null && agr.percentage_agreement !== undefined ? agr.percentage_agreement + "%" : "N/A"}</span>
  </div>`;
  const items = data.submitted_comparisons || [];
  if (items.length > 0) {
    html += `<table><thead><tr><th>Sample ID</th><th>Human Verdict</th><th>LLM Judge Verdict</th><th>Match</th><th>LLM Justification</th></tr></thead><tbody>`;
    items.forEach(r => {
      html += `<tr>
        <td>${r.sample_id}</td>
        <td>${r.human_verdict} (${r.human_score})</td>
        <td>${r.llm_verdict || "Not in 5-sample judge subset"}</td>
        <td>${r.agrees === true ? "Agree" : (r.agrees === false ? "Disagree" : "N/A")}</td>
        <td>${r.llm_justification || ""}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
  }
  body.innerHTML = html;
}

async function syncDb() {
  const res = await fetch("/api/sync-db", { method: "POST" });
  const data = await res.json();
  alert(`Synced ${data.synced_rows ?? 0} genuine human-vs-LLM sample pairs to SQLite HumanValidationSample.`);
}

init();
</script>
</body>
</html>
"""


def create_annotation_app(
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    annotations_json_path: Path = DEFAULT_ANNOTATIONS_JSON_PATH,
    annotations_csv_path: Optional[Path] = DEFAULT_ANNOTATIONS_CSV_PATH,
    llm_runs_dir: Path = DEFAULT_LLM_RUNS_DIR,
) -> FastAPI:
    """Creates a read/annotate FastAPI application for blind Step 5.2 human validation."""
    app = FastAPI(title="Blind Human Faithfulness Annotation Studio")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _render_annotation_html()

    @app.get("/api/samples")
    def get_samples() -> Dict[str, Any]:
        worksheet = _load_or_init_worksheet(template_path, annotations_json_path)
        samples = worksheet["samples"]
        annotated_count = sum(
            1 for s in samples if normalize_human_verdict(s.get("human_faithfulness_verdict")) is not None
        )
        return {
            "metadata": worksheet["metadata"],
            "total_samples": len(samples),
            "annotated_count": annotated_count,
            "samples": samples,
        }

    @app.post("/api/samples/{sample_id}")
    def update_sample(sample_id: str, body: SampleAnnotationUpdate) -> Dict[str, Any]:
        worksheet = _load_or_init_worksheet(template_path, annotations_json_path)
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
        if body.human_relevance_score is not None and str(body.human_relevance_score).strip() != "":
            try:
                rel_float = float(body.human_relevance_score)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail="Relevance score must be numeric.") from exc
            if not (0.0 <= rel_float <= 1.0):
                raise HTTPException(status_code=422, detail="Relevance score must be between 0.0 and 1.0.")
            rel_val = round(rel_float, 4)

        target["human_faithfulness_verdict"] = normalized_verdict
        target["human_relevance_score"] = rel_val
        target["human_notes"] = (body.human_notes or "").strip()
        target["annotated_at_utc"] = annotated_ts

        worksheet["metadata"]["last_updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        _persist_worksheet(worksheet, annotations_json_path, annotations_csv_path)

        annotated_count = sum(
            1 for s in samples if normalize_human_verdict(s.get("human_faithfulness_verdict")) is not None
        )
        return {
            "status": "saved",
            "annotated_count": annotated_count,
            "total_samples": len(samples),
            "sample": _sanitize_sample_for_blind_view(target),
        }

    @app.get("/api/agreement")
    def get_agreement() -> Dict[str, Any]:
        worksheet = _load_or_init_worksheet(template_path, annotations_json_path)
        samples = worksheet["samples"]
        submitted, paired_llm, comparison_rows = _pair_submitted_human_with_llm(samples, llm_runs_dir)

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

    @app.post("/api/sync-db")
    def sync_submitted_to_db() -> Dict[str, Any]:
        worksheet = _load_or_init_worksheet(template_path, annotations_json_path)
        samples = worksheet["samples"]
        submitted, paired_llm, _ = _pair_submitted_human_with_llm(samples, llm_runs_dir)
        if not submitted:
            return {"status": "pending_human_labels", "synced_rows": 0}

        llm_by_qid = {res.question_id: res for res in paired_llm}
        db = SessionLocal()
        try:
            synced = save_human_validation_records_to_db(db, submitted, llm_by_qid)
        finally:
            db.close()
        return {"status": "synced", "synced_rows": synced}

    return app
