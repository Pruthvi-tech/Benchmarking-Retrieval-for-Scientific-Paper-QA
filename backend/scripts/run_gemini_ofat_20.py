"""Step 5.1 Controlled Gemini OFAT Experiment Runner (N=20, seed=42).

Executes the 10 unique OFAT configurations across Groups A, B, C, D (plus D-dense-control)
using the fixed dense retrieval engine (`faiss.IDSelectorArray`) and fresh experiment IDs
so historical Step 4.4/4.5 records remain 100% preserved.

Strict Free-Tier Safety Controls:
- Global minimum 6.05-second interval shared across ALL generation and judge API calls (incl. retries).
- Hard maximum cap of 200 new generation API calls (including retries) and 50 judge calls (including retries).
- Incremental SQLite commits after every question and incremental JSON export after every configuration.
- Graceful stop preserving completed results if free quota is exhausted (HTTP 429 / RESOURCE_EXHAUSTED).
"""

import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings
from app.core.evaluation.faithfulness_metrics import (
    EvidencePassage,
    FaithfulnessEvalRequest,
    aggregate_faithfulness_results,
)
from app.core.evaluation.llm_judge import (
    BaseLLMJudgeAdapter,
    FileJudgeCache,
    GeminiJudgeAdapter,
    JudgeConfig,
    JudgeProviderError,
    LLMJudgeEvaluator,
)
from app.core.experiments.ofat_runner import (
    DEFAULT_ALT_EMBEDDING_MODEL,
    OFATMatrixEntry,
    build_ofat_experiment_matrix,
    select_ofat_questions,
)
from app.core.generation.context_builder import ContextBuilder
from app.core.generation.llm_generator import LLMGenerationConfig, LLMGenerator
from app.core.generation.rag_pipeline import RAGExperimentConfig, RAGPipeline
from app.db.database import SessionLocal
from app.db.models import ExperimentResult
from scripts.run_gemini_pilot import select_reproducible_judge_subset

OFAT_LLM_RUNS_DIR = settings.DATA_PROCESSED_DIR / "ofat_llm_v2_runs"
FINAL_COMPARISON_PATH = settings.DATA_PROCESSED_DIR / "ofat_final_comparison_report.json"


class BudgetOrQuotaStop(RuntimeError):
    """Raised when hard API call budget or free-tier quota is reached."""


class GlobalGeminiCoordinator:
    """Enforces global request spacing (>=6.0s) and strict call budgets across gen & judge."""

    def __init__(
        self,
        min_interval_seconds: float = 6.05,
        max_gen_calls: int = 200,
        max_judge_calls: int = 50,
        time_fn=time.monotonic,
        sleep_fn=time.sleep,
    ):
        self.min_interval_seconds = min_interval_seconds
        self.max_gen_calls = max_gen_calls
        self.max_judge_calls = max_judge_calls
        self._time = time_fn
        self._sleep = sleep_fn
        self._last_request_ts: Optional[float] = None
        self.gen_calls_made: int = 0
        self.judge_calls_made: int = 0
        self.quota_exhausted: bool = False
        self.stop_reason: Optional[str] = None

    def acquire_slot(self, call_kind: str) -> None:
        if self.quota_exhausted:
            raise BudgetOrQuotaStop(self.stop_reason or "Quota previously exhausted.")

        if call_kind == "generation":
            if self.gen_calls_made >= self.max_gen_calls:
                self.stop_reason = f"Reached hard generation call budget ({self.max_gen_calls})."
                raise BudgetOrQuotaStop(self.stop_reason)
        elif call_kind == "judge":
            if self.judge_calls_made >= self.max_judge_calls:
                self.stop_reason = f"Reached hard judge call budget ({self.max_judge_calls})."
                raise BudgetOrQuotaStop(self.stop_reason)
        else:
            raise ValueError(f"Unknown call_kind: {call_kind}")

        # Enforce strict global minimum interval between ANY two Gemini requests
        if self._last_request_ts is not None:
            elapsed = self._time() - self._last_request_ts
            wait_sec = self.min_interval_seconds - elapsed
            if wait_sec > 0:
                self._sleep(wait_sec)

        self._last_request_ts = self._time()
        if call_kind == "generation":
            self.gen_calls_made += 1
        else:
            self.judge_calls_made += 1


class CoordinatedGeminiAdapter(BaseLLMJudgeAdapter):
    """Wraps GeminiJudgeAdapter with GlobalGeminiCoordinator pacing & budget enforcement."""

    def __init__(self, inner: GeminiJudgeAdapter, coordinator: GlobalGeminiCoordinator, call_kind: str):
        self._inner = inner
        self._coordinator = coordinator
        self._call_kind = call_kind

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def evaluation_mode(self) -> str:
        return self._inner.evaluation_mode

    def invoke_raw(self, system_prompt: str, user_prompt: str, config: JudgeConfig) -> str:
        try:
            self._coordinator.acquire_slot(self._call_kind)
        except BudgetOrQuotaStop as exc:
            # Non-retryable so LLMGenerator/LLMJudgeEvaluator exits cleanly without retrying
            raise JudgeProviderError(str(exc), retryable=False) from exc

        try:
            res = self._inner.invoke_raw(system_prompt, user_prompt, config)
            self.last_usage_metadata = self._inner.last_usage_metadata
            return res
        except JudgeProviderError as exc:
            msg = str(exc)
            if "402" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                self._coordinator.quota_exhausted = True
                self._coordinator.stop_reason = msg
            raise


def build_v2_ofat_matrix(model_name: str = "gemini-3.5-flash-lite") -> Dict[str, Any]:
    """Builds the 10-config OFAT matrix with fresh `_v2` experiment IDs preserving Step 4.5 pilot."""
    matrix = build_ofat_experiment_matrix(
        alt_embedding_model=DEFAULT_ALT_EMBEDDING_MODEL,
        generator_mode="llm_rag",
        generator_model=model_name,
        temperature=0.0,
        max_context_tokens=1800,
        question_count=20,
        include_dense_for_exp_d=True,
    )
    for entry in matrix["unique_configs"]:
        # Assign fresh v2 IDs so historical exp_pilot_gemini_20_v1 is NEVER modified
        entry.experiment_id = f"exp_ofat_v2_{entry.config_id}_n20"
    return matrix


def write_incremental_report(
    db,
    matrix: Dict[str, Any],
    question_ids: List[str],
    results_by_config: Dict[str, Any],
    coordinator: GlobalGeminiCoordinator,
    retrieval_corrected_path: Path,
) -> Dict[str, Any]:
    """Writes incremental comparison tables across all OFAT groups."""
    with open(retrieval_corrected_path, "r", encoding="utf-8") as f:
        ret_data = json.load(f)

    pilot_ret_by_cfg = ret_data["pilot_20_cohort"]["results_by_config_id"]
    full_ret_by_cfg = ret_data["full_corpus_606"]["results_by_config_id"]

    comparison_rows: Dict[str, Any] = {}
    total_gen_tokens = 0
    total_judge_tokens = 0

    for entry in matrix["unique_configs"]:
        cid = entry.config_id
        cfg_res = results_by_config.get(cid, {})
        summary = cfg_res.get("summary")
        records = cfg_res.get("records") or []
        judge_info = cfg_res.get("faithfulness_sample_5")

        if summary:
            tu = summary.get("token_usage", {})
            total_gen_tokens += int(tu.get("total_tokens", 0))
        if judge_info and judge_info.get("token_usage"):
            total_judge_tokens += int(judge_info["token_usage"].get("total_tokens", 0))

        # Compute explicit unambiguous execution counts directly from records so answered vs abstained
        # vs budget_stopped vs generation_failed are always consistent across fresh & resumed runs.
        exec_counts = None
        if summary:
            raw_ec = dict(summary.get("execution_counts") or {})
            if records:
                sb: Dict[str, int] = {}
                for rec in records:
                    st = rec.get("execution_status") or "unknown"
                    sb[st] = sb.get(st, 0) + 1
                answered_cnt = sb.get("completed", 0)
                abstained_cnt = sb.get("abstained", 0)
                failed_cnt = sb.get("generation_failed", 0)
                stopped_cnt = sb.get("budget_stopped", 0)
                exec_counts = {
                    "requested_questions": len(question_ids),
                    "total_evaluated_questions": answered_cnt + abstained_cnt,
                    "answered_completed_count": answered_cnt,
                    "abstained_count": abstained_cnt,
                    "generation_failed_count": failed_cnt,
                    "budget_stopped_count": stopped_cnt,
                    "newly_executed": raw_ec.get("newly_executed", 0),
                    "resumed_skipped": raw_ec.get("resumed_skipped", 0),
                    "status_breakdown": sb,
                }
            else:
                sb = raw_ec.get("status_breakdown") or {}
                answered_cnt = sb.get("completed", 0)
                abstained_cnt = sb.get("abstained", 0)
                exec_counts = {
                    "requested_questions": raw_ec.get("requested_questions", len(question_ids)),
                    "total_evaluated_questions": raw_ec.get("total_evaluated_questions", answered_cnt + abstained_cnt),
                    "answered_completed_count": raw_ec.get("answered_completed_count", answered_cnt),
                    "abstained_count": raw_ec.get("abstained_count", abstained_cnt),
                    "generation_failed_count": raw_ec.get("generation_failed_count", sb.get("generation_failed", 0)),
                    "budget_stopped_count": raw_ec.get("budget_stopped_count", sb.get("budget_stopped", 0)),
                    "newly_executed": raw_ec.get("newly_executed", 0),
                    "resumed_skipped": raw_ec.get("resumed_skipped", 0),
                    "status_breakdown": sb,
                }

        # Common cohort broad count (N=14) vs strategy-specific (N=17/14)
        p_ret = pilot_ret_by_cfg.get(cid, {})
        f_ret = full_ret_by_cfg.get(cid, {})

        is_complete = bool(
            summary
            and exec_counts
            and exec_counts.get("generation_failed_count", 0) == 0
            and exec_counts.get("budget_stopped_count", 0) == 0
            and exec_counts.get("total_evaluated_questions", 0) == len(question_ids)
        )

        comparison_rows[cid] = {
            "config": entry.model_dump(),
            "status": "completed" if is_complete else ("partial" if summary else "pending"),
            "retrieval_pilot_20": p_ret.get("strategy_specific_retrieval", {}),
            "retrieval_pilot_20_common_broad_14": p_ret.get("common_broad_cohort_retrieval", {}),
            "context_packing_pilot_20": p_ret.get("context_packing_stats", {}),
            "retrieval_full_606": f_ret.get("strategy_specific_retrieval", {}),
            "retrieval_full_606_common_broad_484": f_ret.get("common_broad_cohort_retrieval", {}),
            "execution_counts": exec_counts,
            "answer_evaluation": summary.get("answer_evaluation") if summary else None,
            "latency_ms": summary.get("latency_ms") if summary else None,
            "generation_token_usage": summary.get("token_usage") if summary else None,
            "faithfulness_sample_5": {
                k: v for k, v in (judge_info or {}).items() if k != "results"
            } if judge_info else None,
        }

    tables_by_group = {
        grp: [comparison_rows[cid] for cid in cids if cid in comparison_rows]
        for grp, cids in matrix["groups"].items()
    }

    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cohort_size": len(question_ids),
        "seed": 42,
        "question_ids": question_ids,
        "api_budget_usage": {
            "min_interval_seconds": coordinator.min_interval_seconds,
            "max_gen_calls": coordinator.max_gen_calls,
            "gen_calls_made_including_retries": coordinator.gen_calls_made,
            "max_judge_calls": coordinator.max_judge_calls,
            "judge_calls_made_including_retries": coordinator.judge_calls_made,
            "total_generation_tokens": total_gen_tokens,
            "total_judge_tokens": total_judge_tokens,
            "total_tokens": total_gen_tokens + total_judge_tokens,
            "quota_exhausted": coordinator.quota_exhausted,
            "stop_reason": coordinator.stop_reason,
        },
        "groups_comparison_tables": tables_by_group,
        "results_by_config_id": comparison_rows,
        "disclosures": [
            "Self-evaluation bias: gemini-3.5-flash-lite was used for both RAG generation and Step 4.3 faithfulness judging.",
            "Historical pre-fix artifacts (exp_pilot_gemini_20_v1, retrieval_benchmark_matrix.json, ofat_retrieval_only_results.json) remain untouched.",
            "Cross-chunking Group A reports both strategy-specific eligible counts (N=17/17/14 on 20q; 554/553/484 on 606q) and common-broad cohorts (N=14 on 20q; N=484 on 606q).",
        ],
    }

    FINAL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FINAL_COMPARISON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Step 5.1 Controlled Gemini OFAT Sweep (N=20)")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--interval", type=float, default=6.05)
    parser.add_argument("--max-gen-calls", type=int, default=200)
    parser.add_argument("--max-judge-calls", type=int, default=50)
    parser.add_argument("--judge-per-config", type=int, default=5)
    parser.add_argument("--only-config", default=None, help="Optional single config_id to execute/resume while keeping full comparison report")
    args = parser.parse_args()

    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY must be set in backend/.env")

    OFAT_LLM_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ret_corrected_path = settings.DATA_PROCESSED_DIR / "ofat_retrieval_only_corrected.json"
    if not ret_corrected_path.exists():
        raise FileNotFoundError(f"Run retrieval-only sweep first: {ret_corrected_path}")

    coordinator = GlobalGeminiCoordinator(
        min_interval_seconds=args.interval,
        max_gen_calls=args.max_gen_calls,
        max_judge_calls=args.max_judge_calls,
    )
    inner_gemini = GeminiJudgeAdapter()
    gen_adapter = CoordinatedGeminiAdapter(inner_gemini, coordinator, call_kind="generation")
    judge_adapter = CoordinatedGeminiAdapter(inner_gemini, coordinator, call_kind="judge")
    judge_cache = FileJudgeCache()

    db = SessionLocal()
    try:
        qids_20 = select_ofat_questions(db, question_count=20, seed=42)
        matrix = build_v2_ofat_matrix(model_name=args.model)
        results_by_config: Dict[str, Any] = {}

        # Load any previously saved partial/completed per-config artifacts for clean resumability
        for entry in matrix["unique_configs"]:
            art_path = OFAT_LLM_RUNS_DIR / f"{entry.experiment_id}.json"
            if art_path.exists():
                try:
                    with open(art_path, "r", encoding="utf-8") as f:
                        existing_art = json.load(f)
                    if existing_art.get("summary"):
                        results_by_config[entry.config_id] = existing_art
                except Exception:
                    pass

        for idx, entry in enumerate(matrix["unique_configs"], start=1):
            if args.only_config and entry.config_id != args.only_config:
                continue
            print(f"\n[{idx}/{len(matrix['unique_configs'])}] Config: {entry.config_id} (Groups: {entry.experiment_groups})", flush=True)
            art_path = OFAT_LLM_RUNS_DIR / f"{entry.experiment_id}.json"

            # 1. Run Generation (resumable via DB ExperimentResult!)
            gen_cfg = LLMGenerationConfig(
                provider="gemini",
                model=entry.generator_model,
                temperature=0.0,
                max_output_tokens=1024,
                timeout_seconds=30.0,
                max_retries=2,
                backoff_base_seconds=6.0,
                min_request_interval_seconds=0.0,  # Global pacing handled by GlobalGeminiCoordinator
            )
            generator = LLMGenerator(config=gen_cfg, adapter=gen_adapter)
            pipeline = RAGPipeline(
                generator=generator,
                context_builder=ContextBuilder(max_context_tokens=entry.max_context_tokens),
            )
            exp_cfg = RAGExperimentConfig(
                experiment_name=f"OFAT v2 [{','.join(entry.experiment_groups)}] {entry.config_id}",
                experiment_id=entry.experiment_id,
                chunking_strategy=entry.chunking_strategy,
                retrieval_method=entry.retrieval_method,
                embedding_model=entry.embedding_model,
                top_k=entry.top_k,
                max_context_tokens=entry.max_context_tokens,
                notes=entry.notes,
            )

            # Check if DB already has all 20 valid non-failed rows AND art_path has all 20 records
            db_rows = db.query(ExperimentResult).filter_by(experiment_id=entry.experiment_id).all()
            valid_db_cnt = sum(
                1 for r in db_rows
                if r.generated_answer is not None
                and not (r.faithfulness_rationale or "").startswith("GENERATION_FAILED:")
                and not (r.faithfulness_rationale or "").startswith("BUDGET_STOPPED:")
            )
            if valid_db_cnt == len(qids_20) and art_path.exists():
                with open(art_path, "r", encoding="utf-8") as f:
                    artifact = json.load(f)
                print(f"  -> Reused completed DB & artifact records (20/20).", flush=True)
            else:
                artifact = pipeline.run_and_persist_experiment(
                    db=db,
                    config=exp_cfg,
                    question_ids=qids_20,
                    retry_failed=True,
                    run_real_judge=False,
                    output_artifact_path=art_path,
                )
                print(
                    f"  -> Generation finished: newly_executed={artifact['summary']['execution_counts']['newly_executed']}, "
                    f"resumed={artifact['summary']['execution_counts']['resumed_skipped']}, "
                    f"failed={artifact['summary']['execution_counts']['generation_failed_count']}, "
                    f"EM={artifact['summary']['answer_evaluation']['overall']['mean_em']:.4f}, "
                    f"F1={artifact['summary']['answer_evaluation']['overall']['mean_f1']:.4f}",
                    flush=True,
                )

            # Preserve existing faithfulness block if already evaluated in artifact
            existing_faith = results_by_config.get(entry.config_id, {}).get("faithfulness_sample_5")
            if existing_faith and existing_faith.get("sample_count", 0) >= args.judge_per_config:
                artifact["faithfulness_sample_5"] = existing_faith
                with open(art_path, "w", encoding="utf-8") as f:
                    json.dump(artifact, f, indent=2, ensure_ascii=False)
            else:
                # 2. Run 5-sample Step 4.3 Faithfulness Judge on completed records
                records_list = artifact.get("records", [])
                judge_subset = select_reproducible_judge_subset(records_list, count=args.judge_per_config, seed=42)
                if judge_subset and not coordinator.quota_exhausted and coordinator.judge_calls_made < coordinator.max_judge_calls:
                    judge_cfg = JudgeConfig(
                        provider="gemini",
                        model=args.model,
                        temperature=0.0,
                        max_output_tokens=1024,
                        timeout_seconds=30.0,
                        max_retries=2,
                        backoff_base_seconds=6.0,
                        min_request_interval_seconds=0.0,
                        use_cache=True,
                    )
                    judge_eval = LLMJudgeEvaluator(adapter=judge_adapter, config=judge_cfg, cache=judge_cache)
                    judge_results = []
                    for rec in judge_subset:
                        if coordinator.quota_exhausted or coordinator.judge_calls_made >= coordinator.max_judge_calls:
                            break
                        passages = [
                            EvidencePassage(
                                chunk_id=ch["chunk_id"],
                                paper_id=ch.get("paper_id"),
                                section_title=ch.get("section_title"),
                                content=ch["content"],
                                rank=ch.get("rank"),
                                score=ch.get("score"),
                            )
                            for ch in rec.get("retrieved_evidence_chunks", [])
                        ]
                        req = FaithfulnessEvalRequest(
                            question_id=rec["question_id"],
                            paper_id=rec.get("paper_id"),
                            question_text=rec["question_text"],
                            generated_answer=rec["generated_answer"],
                            retrieved_passages=passages,
                            chunk_ids=[ch["chunk_id"] for ch in rec.get("retrieved_evidence_chunks", [])],
                            retrieval_config={
                                "chunking_strategy": rec["chunking_strategy"],
                                "retrieval_method": rec["retrieval_method"],
                                "top_k": rec["top_k"],
                                "generation_mode": rec["generation_mode"],
                                "generator_model": rec["generator_model"],
                            },
                        )
                        j_res = judge_eval.evaluate(req)
                        judge_results.append(j_res)
                        if j_res.is_valid:
                            db_row = (
                                db.query(ExperimentResult)
                                .filter_by(experiment_id=entry.experiment_id, question_id=rec["question_id"])
                                .first()
                            )
                            if db_row is not None:
                                db_row.faithfulness_score = j_res.faithfulness_score
                                db_row.faithfulness_rationale = j_res.brief_justification
                    db.commit()

                    if judge_results:
                        valid_judge_objs = [j for j in judge_results if j.is_valid]
                        j_summary = aggregate_faithfulness_results(judge_results, allow_mixed_modes=True)
                        j_tokens = [j.token_usage for j in judge_results if j.token_usage]
                        artifact["faithfulness_sample_5"] = {
                            "sample_count": len(judge_results),
                            "valid_count": len(valid_judge_objs),
                            "generator_model": args.model,
                            "judge_model": args.model,
                            "token_usage": {
                                "api_calls_with_usage": len(j_tokens),
                                "total_prompt_tokens": sum(int(t.get("prompt_tokens", 0)) for t in j_tokens),
                                "total_candidates_tokens": sum(int(t.get("candidates_tokens", 0)) for t in j_tokens),
                                "total_tokens": sum(int(t.get("total_tokens", 0)) for t in j_tokens),
                            },
                            "summary": j_summary,
                            "results": [j.model_dump() for j in judge_results],
                        }
                        with open(art_path, "w", encoding="utf-8") as f:
                            json.dump(artifact, f, indent=2, ensure_ascii=False)
                        print(
                            f"  -> Faithfulness Judge (N={len(judge_results)}): "
                            f"mean_faith={j_summary.get('mean_faithfulness_score')}, "
                            f"mean_rel={j_summary.get('mean_relevance_score')}",
                            flush=True,
                        )

            results_by_config[entry.config_id] = artifact
            # Write incremental comparison report after every config!
            write_incremental_report(
                db=db,
                matrix=matrix,
                question_ids=qids_20,
                results_by_config=results_by_config,
                coordinator=coordinator,
                retrieval_corrected_path=ret_corrected_path,
            )
            print(
                f"  -> Cumulative API calls used: gen={coordinator.gen_calls_made}/{coordinator.max_gen_calls}, "
                f"judge={coordinator.judge_calls_made}/{coordinator.max_judge_calls}",
                flush=True,
            )

            if (
                coordinator.quota_exhausted
                or (coordinator.gen_calls_made >= coordinator.max_gen_calls and idx < len(matrix["unique_configs"]))
            ):
                print(f"\n[STOPPED EARLY] {coordinator.stop_reason}", flush=True)
                break

        print(f"\nFinal OFAT comparison saved to: {FINAL_COMPARISON_PATH}", flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    main()
