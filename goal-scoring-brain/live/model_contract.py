"""GSB S6 - the model input contract and the time-feature horizon.

Audit issues
------------
* I-21: the launcher passed ``duration_s=0``, so ``max_steps`` became 1 and the
  policy saw ``elapsed_frac`` = 1 and ``remaining_frac`` = 0 on every frame
  ("the match is ending").  Both fields are among the 52 inputs.
* I-22: velocities used processing time instead of the frame's capture time.
* I-25 (part): the metrics did not record which model ran (``checkpoint`` was
  read from a metadata key that does not exist; ``obs_dim`` was logged as the
  73-value bridge width instead of the policy's 52).

The contract (checked at the start of every run, before anything opens)
------------------------------------------------------------------------
* the checkpoint's SHA-256 is recorded, and compared when an expected value
  is configured (the launcher passes ``EXPECTED_SHA256``);
* the policy's ``obs_dim`` / ``action_dims`` must match the
  ``training_config.json`` stored next to the checkpoint's run, when present;
* a 52-input policy must see exactly the kept-field layout it was trained
  with: ``V3_KEPT_FIELDS_SHA256`` pins ``observations.v3.KEEP_FIELDS``;
* a run that can send real input must use the Training V2 contract:
  ``obs_dim`` = 52, actions [3, 2, 2, 5].

The time-feature policy (interim, I-21)
---------------------------------------
The horizon of ``elapsed_frac`` / ``remaining_frac`` is the episode length
the policy was trained with (``args.episode_seconds`` in the checkpoint's
``training_config.json``; Cycle 4: 30 s), never the run duration and never
1 step.  Elapsed time counts from the start of the control loop and
saturates at the horizon, as in a training episode.  This is the audit's
"interim minimum fix"; the *final* option (time since a detected kickoff,
a constant mid value, or the match clock) needs the approved offline
sensitivity evaluation and is not chosen here.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

from observations.v3 import KEEP_FIELDS

#: the Training V2 / Cycle 4 contract (training_config.json: obs_dim 52,
#: action_nvec [3, 2, 2, 5])
LIVE_OBS_DIM = 52
LIVE_ACTION_DIMS = (3, 2, 2, 5)
#: sha256("\n".join(observations.v3.KEEP_FIELDS)) - the 52-field layout the
#: V2 checkpoints were trained with (observations/v3.py predates Cycle 4)
V3_KEPT_FIELDS_SHA256 = "f24477cb0587febf0ecb8d068bb43e9ad0c142b793457ac34d1c7c4488d9cde0"
#: the bridge's fixed frame rate for step counts (bridge.py: ``step = elapsed * 30``)
BRIDGE_STEPS_PER_SECOND = 30.0

TIME_FEATURE_POLICY = (
    "wrapped (2026-12-08, GSB-HEADING-ESTIMATE.md part 3): elapsed time since the control "
    "loop started, modulo the training episode horizon, so the time features stay in "
    "the range the policy was trained on (saturated time: sim touches 44.7 -> 32.5, "
    "goals 10 -> 1)"
)


def kept_fields_fingerprint(fields: tuple[str, ...] = KEEP_FIELDS) -> str:
    return hashlib.sha256("\n".join(fields).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_config_for(checkpoint: Path) -> tuple[Optional[dict[str, Any]], Optional[Path]]:
    """``<run>/checkpoints/<file>.npz`` -> ``<run>/training_config.json``."""
    path = Path(checkpoint).resolve().parent.parent / "training_config.json"
    if not path.is_file():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), path
    except (OSError, ValueError):
        return None, path


#: the arena pool of scripts/run_training_v2.py before the --arenas option existed
LEGACY_TRAINING_ARENAS = ("basic", "longfield")


def checkpoint_training_arenas(checkpoint: Path) -> tuple[Optional[list[str]], str]:
    """The arenas the checkpoint was trained on, from its training_config.json.

    A config written before ``--arenas`` existed has no "arenas" entry: that
    script always trained on Basic + LongField (the ground-level goal).
    Returns ``(arenas or None, source)``."""
    config, path = training_config_for(checkpoint)
    if config is None:
        return None, "no training_config.json next to the checkpoint"
    arenas = config.get("arenas")
    if isinstance(arenas, list) and arenas:
        return [str(a) for a in arenas], f"{path.name}: arenas"
    return list(LEGACY_TRAINING_ARENAS), f"{path.name}: no 'arenas' entry (trained before S.C. Field existed)"


def _positive(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def resolve_observation_horizon(checkpoint: Path, override: Any = None) -> tuple[Optional[float], str, list[str]]:
    """The time-feature horizon in seconds: the configured override, else the
    checkpoint's training episode length.  ``None`` when neither exists."""
    if override is not None:
        v = _positive(override)
        if v is None:
            return None, "config", [f"observation_horizon_s:must_be_positive:{override!r}"]
        return v, "config", []
    config, path = training_config_for(checkpoint)
    if config is not None:
        v = _positive((config.get("args") or {}).get("episode_seconds"))
        if v is not None:
            return v, f"training_config:{path}", []
        return None, f"training_config:{path}", ["training_config:episode_seconds_missing_or_invalid"]
    return None, "unknown", []


def resolve_heading_mode(checkpoint: Path) -> tuple[str, str]:
    """The heading estimate the checkpoint was trained with: training_config
    ``args.heading_mode`` (or top-level ``heading_mode``); absent = velocity."""
    config, path = training_config_for(checkpoint)
    if config is None:
        return "velocity", "default"
    mode = (config.get("args") or {}).get("heading_mode") or config.get("heading_mode") or "velocity"
    return str(mode), f"training_config:{path}"


def resolve_velocity_mode(checkpoint: Path) -> tuple[str, str]:
    """The velocity estimate the checkpoint was trained with (absent = frame)."""
    config, path = training_config_for(checkpoint)
    if config is None:
        return "frame", "default"
    mode = (config.get("args") or {}).get("velocity_mode") or config.get("velocity_mode") or "frame"
    return str(mode), f"training_config:{path}"


def check_model_contract(policy: Any, checkpoint: Path, *, expected_sha256: Optional[str] = None,
                         require_live_contract: bool = False) -> tuple[dict[str, Any], list[str]]:
    """Record what will run and every contract violation (reads files only)."""
    checkpoint = Path(checkpoint)
    obs_dim = int(policy.obs_dim)
    action_dims = tuple(int(d) for d in policy.action_dims)
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint.is_file() else None,
        "expected_sha256": expected_sha256,
        "obs_dim": obs_dim,
        "action_dims": list(action_dims),
        "hidden_sizes": [int(h) for h in getattr(policy, "hidden_sizes", ())],
        "live_contract_required": bool(require_live_contract),
    }
    problems: list[str] = []
    if report["checkpoint_sha256"] is None:
        problems.append("checkpoint:missing")
    if expected_sha256 is not None and report["checkpoint_sha256"] != expected_sha256:
        problems.append("checkpoint_sha256:mismatch")
    from observations.memory import MEMORY_DIM

    if obs_dim in (LIVE_OBS_DIM, MEMORY_DIM):   # the memory input starts with the same 52 fields
        fingerprint = kept_fields_fingerprint()
        report["kept_fields"] = len(KEEP_FIELDS)
        report["kept_fields_sha256"] = fingerprint
        if fingerprint != V3_KEPT_FIELDS_SHA256 or len(KEEP_FIELDS) != LIVE_OBS_DIM:
            problems.append("kept_fields:layout_differs_from_training")
    config, path = training_config_for(checkpoint)
    report["training_config"] = None if path is None else str(path)
    if config is not None:
        t_obs, t_act = config.get("obs_dim"), config.get("action_nvec")
        report["training_obs_dim"], report["training_action_nvec"] = t_obs, t_act
        if t_obs is not None and int(t_obs) != obs_dim:
            problems.append(f"obs_dim:{obs_dim}_differs_from_training:{t_obs}")
        if t_act is not None and tuple(int(a) for a in t_act) != action_dims:
            problems.append(f"action_dims:{list(action_dims)}_differ_from_training:{list(t_act)}")
    if require_live_contract:
        if obs_dim not in (LIVE_OBS_DIM, MEMORY_DIM):
            problems.append(f"obs_dim:{obs_dim}_is_not_the_live_contract_{LIVE_OBS_DIM}")
        if action_dims != LIVE_ACTION_DIMS:
            problems.append(f"action_dims:{list(action_dims)}_are_not_the_live_contract_{list(LIVE_ACTION_DIMS)}")
    report["problems"] = list(problems)
    return report, problems
