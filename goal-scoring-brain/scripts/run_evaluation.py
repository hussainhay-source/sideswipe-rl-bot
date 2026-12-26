"""Run the full 100+ match evaluation suite without starting any learning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.suite import run_suite, write_results  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches-per-combo", type=int, default=25)
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--max-goals", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evaluation_artifacts" / "evaluation_results.json",
    )
    args = parser.parse_args()
    results = run_suite(
        matches_per_combo=args.matches_per_combo,
        episode_seconds=args.seconds,
        max_goals=args.max_goals,
    )
    write_results(results, args.output)
    print(
        json.dumps(
            {
                "parameters": results["parameters"],
                "totals": results["totals"],
                "per_combo": results["per_combo"],
                "timing": results["timing"],
                "protocol_passed": {
                    "own_goals": results["protocol_checks"]["own_goal_checks_passed"],
                    "reset": results["protocol_checks"]["reset_check"]["passed"],
                    "actions": results["protocol_checks"]["action_checks_passed"],
                    "anti_farm": results["protocol_checks"]["anti_farm_passed"],
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"RESULTS={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
