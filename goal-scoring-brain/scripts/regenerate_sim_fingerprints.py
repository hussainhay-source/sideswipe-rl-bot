"""Regenerate the simulator fingerprint baselines after a DELIBERATE simulator change.

    python scripts/regenerate_sim_fingerprints.py --note "what changed and why (doc reference)"

Rewrites tests/baselines/sim_observation_fingerprint.json,
field_regression_fingerprint_pre_scfield.json and
field_regression_fingerprint_shot_proxy_legacy.json (the legacy ScreenEnv
cases are recomputed with shot_proxy_legacy_units=True), records the note,
and updates the pinned hash in tests/test_runner_lifecycle.py.  Copies the old
baselines to live_artifacts/baseline_backups/<stamp>/ first.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
BASE = ROOT / "tests" / "baselines"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", required=True)
    args = ap.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = ROOT / "live_artifacts" / "baseline_backups" / stamp
    backup.mkdir(parents=True, exist_ok=True)
    for f in BASE.glob("*.json"):
        shutil.copy2(f, backup / f.name)
    note = f"{time.strftime('%Y-%m-%d')} {args.note} (previous baselines: {backup.relative_to(ROOT)})"

    import test_sim_observation_fingerprint as t1
    p = BASE / "sim_observation_fingerprint.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["fingerprints"] = t1.compute_fingerprints()
    d.setdefault("regeneration_log", []).append(note)
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("_ff", ROOT / "tests" / "_field_fingerprint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = BASE / "field_regression_fingerprint_pre_scfield.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["cases"] = mod.all_fingerprints()
    d.setdefault("regeneration_log", []).append(note)
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")

    from rewards.v3 import RewardV3
    p = BASE / "field_regression_fingerprint_shot_proxy_legacy.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    init = RewardV3.__init__

    def legacy_init(self, *a, **k):
        k.setdefault("shot_proxy_legacy_units", True)
        init(self, *a, **k)

    RewardV3.__init__ = legacy_init
    try:
        for case in list(d["cases"]):
            if case.startswith("ScreenEnv"):
                d["cases"][case] = mod.fingerprint(*case.split("|"))
    finally:
        RewardV3.__init__ = init
    d.setdefault("regeneration_log", []).append(note)
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")

    h = hashlib.sha256((BASE / "sim_observation_fingerprint.json").read_bytes()).hexdigest()
    lp = ROOT / "tests" / "test_runner_lifecycle.py"
    t = lp.read_text(encoding="utf-8")
    t = re.sub(r'("tests/baselines/sim_observation_fingerprint\.json": ")[0-9a-f]{64}(")', r"\g<1>" + h + r"\g<2>", t)
    lp.write_text(t, encoding="utf-8")
    print("regenerated; backup", backup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
