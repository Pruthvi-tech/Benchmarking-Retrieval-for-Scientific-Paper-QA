"""Read-only loader and query service for saved benchmark artifacts and Step 5.2 analysis."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import HTTPException

from app.config import settings


class ArtifactRepository:
    """Thread-safe read-only JSON cache for completed benchmark & Step 5.2 artifacts."""

    def __init__(self, processed_dir: Optional[Path] = None):
        self.processed_dir = processed_dir or settings.DATA_PROCESSED_DIR
        self._lock = threading.Lock()
        self._cache: Dict[str, tuple[float, Dict[str, Any]]] = {}

    def load_json(self, filename: str, required: bool = True) -> Optional[Dict[str, Any]]:
        path = self.processed_dir / filename
        if not path.exists():
            if required:
                raise HTTPException(
                    status_code=404,
                    detail=f"Required research artifact '{filename}' not found on disk.",
                )
            return None

        mtime = path.stat().st_mtime
        with self._lock:
            cached = self._cache.get(filename)
            if cached is not None and cached[0] == mtime:
                return cached[1]

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        with self._lock:
            self._cache[filename] = (mtime, data)
        return data

    def get_dashboard(self) -> Dict[str, Any]:
        return self.load_json("step5_2_research_analysis_dashboard.json", required=True)

    def get_ofat_comparison_report(self) -> Dict[str, Any]:
        return self.load_json("ofat_final_comparison_report.json", required=True)

    def get_retrieval_matrix(self) -> Dict[str, Any]:
        return self.load_json("retrieval_benchmark_matrix.json", required=True)

    def get_ofat_retrieval_corrected(self) -> Dict[str, Any]:
        return self.load_json("ofat_retrieval_only_corrected.json", required=True)

    def get_ofat_retrieval_pre_fix(self) -> Optional[Dict[str, Any]]:
        return self.load_json("ofat_retrieval_only_results.json", required=False)

    def get_multichunk_matrix(self) -> Optional[Dict[str, Any]]:
        return self.load_json("supplementary_multichunk_matrix.json", required=False)

    def get_answer_benchmark_matrix(self) -> Dict[str, Any]:
        return self.load_json("answer_benchmark_matrix.json", required=True)

    def get_saved_faithfulness_summaries(self) -> List[Dict[str, Any]]:
        """Collects saved per-experiment faithfulness sample summaries & individual verdicts."""
        runs_dir = self.processed_dir / "ofat_llm_v2_runs"
        items: List[Dict[str, Any]] = []
        if not runs_dir.exists():
            return items

        for path in sorted(runs_dir.glob("exp_ofat_v2_*.json")):
            with open(path, "r", encoding="utf-8") as f:
                art = json.load(f)
            summary = art.get("summary") or {}
            faith = art.get("faithfulness_sample_5")
            if not faith:
                continue
            items.append({
                "experiment_id": summary.get("experiment_id") or path.stem,
                "controlled_config": summary.get("controlled_config"),
                "sample_count": faith.get("sample_count"),
                "valid_count": faith.get("valid_count"),
                "judge_model": faith.get("judge_model"),
                "token_usage": faith.get("token_usage"),
                "summary": faith.get("summary"),
                "results": faith.get("results", []),
            })
        return items


artifact_repository = ArtifactRepository()
