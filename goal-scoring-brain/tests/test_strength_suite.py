"""evaluation/strength_suite.py rating math."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.strength_suite import bradley_terry  # noqa: E402


def test_bradley_terry_recovers_elo_gaps():
    ps = {("A", "B"): (30, 40), ("B", "A"): (10, 40), ("B", "C"): (30, 40), ("C", "B"): (10, 40),
          ("A", "C"): (36, 40), ("C", "A"): (4, 40)}
    r = bradley_terry(["A", "B", "C"], ps, "A")
    assert r["A"] == 1000.0
    assert 150 < r["A"] - r["B"] < 230 and 150 < r["B"] - r["C"] < 230


def test_bradley_terry_equal_players_stay_equal_and_unbeaten_is_finite():
    r = bradley_terry(["A", "B"], {("A", "B"): (20, 40), ("B", "A"): (20, 40)}, "A")
    assert abs(r["B"] - 1000.0) < 1e-6
    r = bradley_terry(["A", "B"], {("A", "B"): (40, 40), ("B", "A"): (0, 40)}, "A")
    assert 0 < r["B"] < 1000
