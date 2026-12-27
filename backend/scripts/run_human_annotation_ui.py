"""CLI launcher for the Step 5.2 Blind Human Faithfulness Annotation Studio.

Usage:
  Launch local annotation UI (read/annotate only; never runs bulk experiments):
    .venv\\Scripts\\python.exe backend\\scripts\\run_human_annotation_ui.py --port 8501

  Inspect human-vs-LLM agreement or sync submitted genuine human labels to SQLite:
    .venv\\Scripts\\python.exe backend\\scripts\\run_human_annotation_ui.py --sync-db
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.evaluation.human_annotation_server import (  # noqa: E402
    DEFAULT_ANNOTATIONS_CSV_PATH,
    DEFAULT_ANNOTATIONS_JSON_PATH,
    DEFAULT_LLM_RUNS_DIR,
    DEFAULT_TEMPLATE_PATH,
    _load_or_init_worksheet,
    _pair_submitted_human_with_llm,
    create_annotation_app,
)
from app.core.evaluation.human_validation import (  # noqa: E402
    compute_human_llm_agreement,
    save_human_validation_records_to_db,
)
from app.db.database import SessionLocal  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind Human Faithfulness Annotation Studio (Step 5.2)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--template-path", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_ANNOTATIONS_JSON_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_ANNOTATIONS_CSV_PATH)
    parser.add_argument("--llm-runs-dir", type=Path, default=DEFAULT_LLM_RUNS_DIR)
    parser.add_argument("--agreement-only", action="store_true", help="Compute agreement summary on submitted labels and exit")
    parser.add_argument("--sync-db", action="store_true", help="Sync genuine submitted labels to SQLite and exit")
    args = parser.parse_args()

    if args.agreement_only or args.sync_db:
        ws = _load_or_init_worksheet(args.template_path, args.output_json)
        submitted, paired_llm, _ = _pair_submitted_human_with_llm(ws["samples"], args.llm_runs_dir)
        if not submitted:
            print(json.dumps({
                "status": "pending_human_labels",
                "annotated_count": 0,
                "total_samples": len(ws["samples"]),
            }, indent=2))
            return

        agr = compute_human_llm_agreement(submitted, paired_llm, require_real_llm=True)
        out = {
            "status": "computed" if agr.get("evaluated_samples", 0) > 0 else "pending_llm_pairs",
            "annotated_count": len(submitted),
            "total_samples": len(ws["samples"]),
            "agreement": agr,
        }
        if args.sync_db:
            db = SessionLocal()
            try:
                llm_by_qid = {r.question_id: r for r in paired_llm}
                out["synced_db_rows"] = save_human_validation_records_to_db(db, submitted, llm_by_qid)
            finally:
                db.close()
        print(json.dumps(out, indent=2))
        return

    import uvicorn

    app = create_annotation_app(
        template_path=args.template_path,
        annotations_json_path=args.output_json,
        annotations_csv_path=args.output_csv,
        llm_runs_dir=args.llm_runs_dir,
    )
    print(f"Starting Blind Human Annotation Studio at http://{args.host}:{args.port}")
    print(f"Blind template : {args.template_path}")
    print(f"Saved progress : {args.output_json}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
