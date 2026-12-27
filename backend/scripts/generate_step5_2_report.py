"""CLI generator for the Step 5.2 dashboard-ready research analysis JSON."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.experiments.research_analysis import (  # noqa: E402
    DEFAULT_DASHBOARD_OUTPUT_PATH,
    generate_step5_2_research_analysis,
)


def main() -> None:
    payload = generate_step5_2_research_analysis(output_path=DEFAULT_DASHBOARD_OUTPUT_PATH)
    ov = payload["overview"]
    hv = payload["human_validation"]
    print(f"Generated: {DEFAULT_DASHBOARD_OUTPUT_PATH}")
    print(f"Completed configs: {ov['completed_configurations']} / {ov['total_ofat_configurations']}")
    print(f"Combined tokens  : {ov['cumulative_tokens']}")
    print(f"Human validation : {hv['status']} ({hv['genuine_human_labels_submitted']}/{hv['total_exported_samples']})")


if __name__ == "__main__":
    main()
