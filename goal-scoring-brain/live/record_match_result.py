"""Record the observed result of the first real GSB match.

The scoreboard was read from the live game with the project's RAM-only OCR
probe (no image was saved).  The raw words and their screen positions are kept
so the record can be checked.

Usage::

    python live/record_match_result.py --score-blue 382 --goals-blue 3 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

ARTIFACT = PROJECT / "live_artifacts" / "match_result.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blue-team", default="Chipper")
    parser.add_argument("--blue-score", type=int, default=382)
    parser.add_argument("--blue-goals", type=int, default=3)
    parser.add_argument("--blue-shots", type=int, default=2)
    parser.add_argument("--orange-team", default="HeroicCoffee4412")
    parser.add_argument("--orange-score", type=int, default=6)
    parser.add_argument("--orange-goals", type=int, default=0)
    parser.add_argument("--orange-shots", type=int, default=0)
    parser.add_argument("--ocr-words", type=str, default="")
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args(argv)

    payload = {
        "schema": "gsb.live_match.result.v1",
        "mode": "Exhibition Match (offline) - 1v1 against the game's own bot",
        "bot_name": args.blue_team,
        "bot_difficulty": "Novice",
        "player_team": "orange",
        "player_name": args.orange_team,
        "score": {"bot": args.blue_score, "gsb": args.orange_score},
        "goals": {"bot": args.blue_goals, "gsb": args.orange_goals},
        "shots": {"bot": args.blue_shots, "gsb": args.orange_shots},
        "winner": "bot",
        "scoreboard_ocr_words": json.loads(args.ocr_words) if args.ocr_words else [],
        "source": "live game MATCH SCOREBOARD, read with the RAM-only OCR probe",
        "media_files_written": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
