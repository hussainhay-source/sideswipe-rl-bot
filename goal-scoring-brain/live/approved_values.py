"""GSB - the operator-approved runtime values (S2 / S4 / S5).

Live control needs three approved sets of values:

* S2 ``RuntimeLimits`` (15 required, ``setup_stage_limit_s`` optional);
* S4 ``OrientationEvidenceLimits`` (``kickoff_frames``, ``kickoff_window_s``);
* S5 ``CalibrationLimits`` (``min_genuine_samples`` K, ``sample_window_s`` T,
  ``max_scale_spread_frac`` spread; ``ref_timeout_s`` optional - the runner
  then uses ``LiveMatchConfig.calibration_ref_timeout_s``).

They live in ONE file, ``live/approved_runtime_values.json``, which this
project never creates or fills in by itself: it is written only after the
operator approved values measured in observe-only sessions.  This module only
READS and VALIDATES it.

Rules (fail closed):
* No file -> nothing is approved (the launcher explains what to do).
* The file must say ``"approved_by_operator": true``, carry an
  ``approved_at`` text and name at least one evidence file that exists.
* Every value must pass its own ``problems()`` check; unknown keys are
  refused (a typo must never silently drop a limit).
* Any problem anywhere -> NOTHING is used (no partial activation).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from live.calibration_state import CalibrationLimits
from live.orientation import OrientationEvidenceLimits
from live.runtime_guard import RuntimeLimits

PROJECT = Path(__file__).resolve().parents[1]
APPROVED_VALUES_PATH = PROJECT / "live" / "approved_runtime_values.json"
SCHEMA = "gsb.approved_runtime_values.v1"
_TOP_KEYS = {"schema", "approved_by_operator", "approved_at", "evidence", "notes",
             "runtime_limits", "orientation_evidence", "calibration_limits"}
#: v2 (S.C. Field): the field is named, and its calibration is the dolly model
#: (live/scfield_calibration.py) instead of the ref1->ref2 span limits.
SCHEMA_V2 = "gsb.approved_runtime_values.v2"
_TOP_KEYS_V2 = {"schema", "approved_by_operator", "approved_at", "evidence", "notes", "field",
                "runtime_limits", "orientation_evidence", "scfield_calibration", "proposal_sources"}
FIELDS_V2 = ("scfield",)


@dataclass
class ApprovedValues:
    """The result of reading the file.  ``ok`` only when all three sets are
    present and valid; otherwise every set is ``None``."""

    path: str
    exists: bool = False
    runtime_limits: Optional[RuntimeLimits] = None
    orientation_evidence: Optional[OrientationEvidenceLimits] = None
    calibration_limits: Optional[CalibrationLimits] = None
    #: v2 only: the field these values were approved for, and its calibration
    approved_field: Optional[str] = None
    scfield_calibration: Any = None
    problems: list[str] = field(default_factory=list)
    approved_at: Optional[str] = None
    evidence: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems and self.runtime_limits is not None

    def explain(self) -> str:
        """Plain-language status for the launcher / CLI."""
        if self.ok:
            return f"approved values loaded ({Path(self.path).name}, approved {self.approved_at})"
        if not self.exists:
            return ("no approved values yet: live/approved_runtime_values.json does not exist. "
                    "Do one TEST RUN (NO KEYS) on S.C. Field, then approve the proposed and measured "
                    "values in the launcher (CALIBRATION & APPROVALS); the observe-only sessions remain "
                    "an alternative. The file is written only after your approval")
        return "approved values file refused: " + "; ".join(self.problems)


def _build(cls: type, data: Any, label: str, problems: list[str], *, ignore: tuple[str, ...] = ()) -> Any:
    if not isinstance(data, dict):
        problems.append(f"{label}:missing_or_not_an_object")
        return None
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        problems.append(f"{label}:unknown_keys:{','.join(unknown)}")
        return None
    obj = cls(**data)
    for p in obj.problems():
        if not any(p.startswith(i + ":") for i in ignore):
            problems.append(f"{label}.{p}")
    return obj


def load_approved_values(path: Path | str | None = None) -> ApprovedValues:
    path = Path(path) if path is not None else APPROVED_VALUES_PATH
    result = ApprovedValues(path=str(path))
    if not path.is_file():
        result.problems.append("approved_values_file_missing")
        return result
    result.exists = True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - reported, nothing used
        result.problems.append(f"unreadable:{type(exc).__name__}")
        return result
    if not isinstance(data, dict):
        result.problems.append("not_a_json_object")
        return result
    problems: list[str] = []
    if data.get("schema") == SCHEMA_V2:
        return _load_v2(data, result)
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        problems.append(f"unknown_keys:{','.join(unknown)}")
    if data.get("schema") != SCHEMA:
        problems.append(f"schema_must_be:{SCHEMA}")
    if data.get("approved_by_operator") is not True:
        problems.append("approved_by_operator_must_be_true")
    approved_at = data.get("approved_at")
    if not isinstance(approved_at, str) or not approved_at.strip():
        problems.append("approved_at_missing")
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or not evidence or not all(isinstance(e, str) and e for e in evidence):
        problems.append("evidence_must_list_the_measurement_files")
        evidence = []
    else:
        for e in evidence:
            p = Path(e)
            if not (p if p.is_absolute() else PROJECT / p).is_file():
                problems.append(f"evidence_file_not_found:{e}")
    limits = _build(RuntimeLimits, data.get("runtime_limits"), "runtime_limits", problems)
    evidence_limits = _build(OrientationEvidenceLimits, data.get("orientation_evidence"),
                             "orientation_evidence", problems)
    # ref_timeout_s may be omitted: the runner fills it from the existing
    # LiveMatchConfig.calibration_ref_timeout_s setting
    cal_data = data.get("calibration_limits")
    cal = _build(CalibrationLimits, cal_data, "calibration_limits", problems,
                 ignore=("ref_timeout_s",) if isinstance(cal_data, dict) and "ref_timeout_s" not in cal_data else ())
    result.approved_at = approved_at if isinstance(approved_at, str) else None
    result.evidence = list(evidence)
    if problems:
        result.problems = problems
        return result  # nothing is used
    result.runtime_limits, result.orientation_evidence, result.calibration_limits = limits, evidence_limits, cal
    return result


def _common_checks(data: dict, problems: list[str]) -> tuple[Any, list[str]]:
    if data.get("approved_by_operator") is not True:
        problems.append("approved_by_operator_must_be_true")
    approved_at = data.get("approved_at")
    if not isinstance(approved_at, str) or not approved_at.strip():
        problems.append("approved_at_missing")
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or not evidence or not all(isinstance(e, str) and e for e in evidence):
        problems.append("evidence_must_list_the_measurement_files")
        evidence = []
    else:
        for e in evidence:
            p = Path(e)
            if not (p if p.is_absolute() else PROJECT / p).is_file():
                problems.append(f"evidence_file_not_found:{e}")
    return approved_at, list(evidence)


def _load_v2(data: dict, result: ApprovedValues) -> ApprovedValues:
    """Schema v2 (S.C. Field).  Same fail-closed rules as v1."""
    from live.scfield_calibration import ScFieldCalibrationParams

    problems: list[str] = []
    unknown = sorted(set(data) - _TOP_KEYS_V2)
    if unknown:
        problems.append(f"unknown_keys:{','.join(unknown)}")
    if data.get("field") not in FIELDS_V2:
        problems.append(f"field_must_be_one_of:{','.join(FIELDS_V2)}")
    approved_at, evidence = _common_checks(data, problems)
    limits = _build(RuntimeLimits, data.get("runtime_limits"), "runtime_limits", problems)
    evidence_limits = _build(OrientationEvidenceLimits, data.get("orientation_evidence"),
                             "orientation_evidence", problems)
    params, p_problems = ScFieldCalibrationParams.from_dict(data.get("scfield_calibration"))
    problems += [f"scfield_calibration.{p}" for p in p_problems]
    result.approved_at = approved_at if isinstance(approved_at, str) else None
    result.evidence = evidence
    if problems:
        result.problems = problems
        return result  # nothing is used
    result.approved_field = data["field"]
    result.runtime_limits, result.orientation_evidence = limits, evidence_limits
    result.scfield_calibration = params
    return result


def build_v2_record(*, runtime_limits: RuntimeLimits, orientation_evidence: OrientationEvidenceLimits,
                    scfield_calibration: Any, evidence: list[str], approved_at: str,
                    notes: str = "", proposal_sources: Any = None) -> dict:
    """The JSON object the launcher writes after the operator's explicit approval."""
    return {
        "schema": SCHEMA_V2,
        "approved_by_operator": True,
        "approved_at": approved_at,
        "field": "scfield",
        "evidence": list(evidence),
        "notes": notes,
        "proposal_sources": proposal_sources,
        "runtime_limits": runtime_limits.to_dict(),
        "orientation_evidence": {"kickoff_frames": orientation_evidence.kickoff_frames,
                                 "kickoff_window_s": orientation_evidence.kickoff_window_s},
        "scfield_calibration": scfield_calibration.to_dict(),
    }


def write_operator_approval(record: dict, path: Path | str | None = None) -> tuple[bool, list[str], Optional[str]]:
    """Write an operator approval.  ONLY the launcher's approval dialog calls
    this, after the operator confirmed every value.  The record is validated by
    loading it from a temporary file first; nothing is written if it would be
    refused.  An existing approvals file is kept as a timestamped copy.
    Returns ``(ok, problems, backup_path)``."""
    import os
    import time as _time

    path = Path(path) if path is not None else APPROVED_VALUES_PATH
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    check = load_approved_values(tmp)
    if not check.ok:
        tmp.unlink(missing_ok=True)
        return False, check.problems, None
    backup = None
    if path.exists():
        backup = str(path.with_name(f"{path.stem}.replaced_{_time.strftime('%Y%m%d-%H%M%S')}{path.suffix}"))
        os.replace(path, backup)
    os.replace(tmp, path)
    return True, [], backup


def apply_to(config: Any, approved: ApprovedValues) -> Any:
    """Copy the approved sets into a ``LiveMatchConfig`` (only when ``ok``)."""
    if approved.ok:
        config.runtime_limits = approved.runtime_limits
        config.orientation_evidence = approved.orientation_evidence
        config.calibration_limits = approved.calibration_limits
        if approved.approved_field is not None:
            config.field = approved.approved_field
            config.scfield_calibration = approved.scfield_calibration
        config.values_approved = True
    return config
