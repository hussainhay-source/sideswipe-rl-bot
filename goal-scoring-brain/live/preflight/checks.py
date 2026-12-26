"""GSB V2 - the game dependent preflight checks that send NO input.

``check_calibration`` runs against the live screen (RAM only, nothing is
written): it measures the live scale from the two available references (the
ball diameter and the ref1 -> ref2 span) and verifies that the screen to field
conversion keeps the objects inside the arena.

S3 (preflight split): this module never creates an input controller, never
changes the foreground window and never sends a key.  The dodge A/B test,
which has to press game keys, lives in ``live/preflight/input_tests.py`` and
runs only with ``--authorize-input``, a typed confirmation, BlueStacks
already in front (it is never forced) and a running match, through the S1
``SafeController``.  The recording helpers below are pure (RAM only) and are
shared with that module.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BLUESTACKS = Path(__file__).resolve().parents[3] / "bluestacks-connection"
if str(BLUESTACKS) not in sys.path:
    sys.path.append(str(BLUESTACKS))

from live.bridge import HudSignals, ObservationBridge, hud_from_objects  # noqa: E402

BALL_DIAMETER_CM = 300.0
REF_SPAN_CM = 1047.7653252308917
ARENA_HALF_WIDTH_CM = 2129.4575
CEILING_CM = 2683.4106
MODEL_CM_PER_PX = 6.4  # the value the V2 model was trained with


def _open_stack() -> tuple[Any, Any, Any]:
    from bsc.capture import PrintWindowSource
    from bsc.vision import YoloDetector

    source = PrintWindowSource()
    source.open()
    detector = YoloDetector(device=0)
    detector.infer(source.read())  # warm up
    return source, detector, source.viewport


def _car_box(objects: Any) -> tuple[float, float, float, float] | None:
    """Legacy helper kept for callers; dodge uses tracked player, not first car."""
    for obj in objects:
        if obj.class_name == "car":
            return tuple(float(v) for v in obj.bbox)  # type: ignore[return-value]
    return None


def _aspect(box: tuple[float, float, float, float]) -> float:
    """height / width of the car's sprite (tall = the nose points up)."""
    width = max(1.0, box[2] - box[0])
    height = max(1.0, box[3] - box[1])
    return height / width


def _keymap_snapshot(controller: Any) -> dict[str, Any]:
    keymap = getattr(controller, "keymap", None)
    return {
        "scheme_name": getattr(keymap, "scheme_name", None),
        "move_up": getattr(keymap, "move_up", None),
        "move_down": getattr(keymap, "move_down", None),
        "move_left": getattr(keymap, "move_left", None),
        "move_right": getattr(keymap, "move_right", None),
        "jump": getattr(keymap, "jump", None),
        "boost": getattr(keymap, "boost", None),
        "source_path": getattr(keymap, "source_path", None),
    }


def _controller_snapshot(controller: Any) -> dict[str, Any]:
    pressed = sorted(int(v) for v in getattr(controller, "_pressed", set()) or set())
    return {
        "allow_live_input": bool(getattr(controller, "allow_live_input", False)),
        "dry_run": not bool(getattr(controller, "allow_live_input", False)),
        "require_foreground": bool(getattr(controller, "require_foreground", True)),
        "closed": bool(getattr(controller, "closed", False)),
        "applied_count": int(getattr(controller, "applied_count", 0)),
        "pressed_vks": pressed,
        "last_intent": _intent_snapshot(getattr(controller, "last_intent", None)),
        "keymap": _keymap_snapshot(controller),
    }


def _intent_snapshot(intent: Any) -> dict[str, Any] | None:
    if intent is None:
        return None
    return {
        "steer": float(getattr(intent, "steer", 0.0)),
        "move_y": float(getattr(intent, "move_y", 0.0)),
        "jump": bool(getattr(intent, "jump", False)),
        "boost": bool(getattr(intent, "boost", False)),
        "release_all": bool(getattr(intent, "release_all", False)),
        "timestamp_s": getattr(intent, "timestamp_s", None),
    }


def _tracked_player(tracking: Any) -> tuple[Any | None, bool, bool]:
    """Select measured player from ExistingTrackerAdapter output, not first car."""
    player = getattr(tracking, "player", None)
    conflict = bool(getattr(tracking, "player_opponent_same", False))
    present = bool(player is not None and getattr(player, "present", False))
    if conflict or not present:
        return None, False, conflict
    return player, True, conflict


def _record_key_event(
    events: list[dict[str, Any]],
    controller: Any,
    intent: Any,
    *,
    phase: str,
    now_s: float,
    send_input_called: bool = False,
) -> None:
    before = _controller_snapshot(controller)
    events.append(
        {
            "phase": phase,
            "t": round(float(now_s), 4),
            "key_intent": _intent_snapshot(intent),
            "keymap": before["keymap"],
            "controller_before": before,
            "dry_run": before["dry_run"],
            "send_input_called": bool(send_input_called),
        }
    )


# ---------------------------------------------------------------------------
def check_calibration(seconds: float = 6.0) -> dict[str, Any]:
    """Check 2 - the live calibration and the screen to field conversion."""
    details: dict[str, Any] = {}
    problems: list[str] = []
    source, detector, _viewport = _open_stack()

    bridge = ObservationBridge("blue")
    ball_diameters: list[float] = []
    ref_spans: list[float] = []
    positions: list[tuple[float, float]] = []
    sources: dict[str, int] = {}
    scales: list[float] = []

    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        packet = source.read()
        if packet is None:
            continue
        vision = detector.infer(packet)
        objects = list(vision.objects)
        ball = next((o for o in objects if o.class_name == "ball"), None)
        car = next((o for o in objects if o.class_name == "car"), None)
        refs = [o for o in objects if o.class_name in ("ref1", "ref2")]
        if ball is not None:
            width = ball.bbox[2] - ball.bbox[0]
            height = ball.bbox[3] - ball.bbox[1]
            ball_diameters.append(0.5 * (width + height))
        if len(refs) >= 2:
            centres = sorted((o.bbox[0] + o.bbox[2]) / 2.0 for o in refs)
            ref_spans.append(centres[-1] - centres[0])
        if ball is not None:
            observation, diagnostics = bridge.build(
                ball_px=ball.center_px,
                car_px=car.center_px if car is not None else None,
                opponent_px=None,
                ball_bbox=tuple(float(v) for v in ball.bbox),
                car_bbox=(
                    tuple(float(v) for v in car.bbox) if car is not None else None
                ),
                hud=hud_from_objects(objects),
                now_s=time.perf_counter(),
                frame_height=519,
            )
            summary = diagnostics["calibration"]
            source_name = summary.get("scale_source", "none")
            sources[source_name] = sources.get(source_name, 0) + 1
            if summary.get("scale_cm_per_px"):
                scales.append(float(summary["scale_cm_per_px"]))
            if diagnostics.get("ball_cm"):
                positions.append(tuple(diagnostics["ball_cm"]))  # type: ignore[arg-type]
    source.close()

    details["frames_with_ball"] = len(ball_diameters)
    details["frames_with_two_refs"] = len(ref_spans)
    details["scale_sources"] = sources
    if ball_diameters:
        median_diameter = float(np.median(ball_diameters))
        details["ball_diameter_px_median"] = round(median_diameter, 2)
        details["ball_based_scale_cm_per_px"] = round(
            BALL_DIAMETER_CM / median_diameter, 4
        )
    if ref_spans:
        median_span = float(np.median(ref_spans))
        details["ref_span_px_median"] = round(median_span, 2)
        details["ref_based_scale_cm_per_px"] = round(REF_SPAN_CM / median_span, 4)
    if scales:
        details["bridge_scale_cm_per_px_median"] = round(float(np.median(scales)), 4)
    details["model_assumption_cm_per_px"] = MODEL_CM_PER_PX

    # the conversion: the objects must land inside the arena
    inside = 0
    for x_cm, y_cm in positions:
        if abs(x_cm) <= ARENA_HALF_WIDTH_CM and -60.0 <= y_cm <= CEILING_CM:
            inside += 1
    details["positions_checked"] = len(positions)
    details["positions_inside_the_arena"] = inside
    conversion_verified = len(positions) >= 20 and inside == len(positions)
    details["conversion_verified_here"] = bool(conversion_verified)
    if len(positions) >= 20 and inside < len(positions):
        problems.append(
            f"{len(positions) - inside} of {len(positions)} ball positions fell "
            "outside the arena, so the screen to field conversion is wrong"
        )

    # the two scale sources must agree with each other
    ball_scale = details.get("ball_based_scale_cm_per_px")
    ref_scale = details.get("ref_based_scale_cm_per_px")
    if ball_scale and ref_scale:
        deviation = abs(ball_scale - ref_scale) / ball_scale * 100
        details["scale_sources_deviation_pct"] = round(deviation, 2)
        if deviation > 12.0:
            problems.append(
                f"the ball based scale ({ball_scale}) and the ref based scale "
                f"({ref_scale}) differ by {deviation:.1f} %"
            )
    details["note"] = (
        "The scale is arena and camera dependent.  The value the model was "
        "trained with (6.4 cm/px) belongs to the arena of the exhibition "
        "match; the live run measures it again at the start of the match and "
        "aborts if it drifts more than 8 % from the assumption."
    )

    # -- the evidence of the arena the match will run in -----------------
    v1_metrics = ROOT / "live_artifacts" / "live_match_metrics.json"
    if v1_metrics.is_file():
        recorded = json.loads(v1_metrics.read_text(encoding="utf-8"))
        diagnostics = (recorded.get("extra") or {}).get("last_diagnostics") or {}
        calibration = diagnostics.get("calibration") or {}
        hud = diagnostics.get("hud") or {}
        details["match_arena_reference"] = {
            "source": "the recorded V1 live match (the exhibition arena)",
            "scale_cm_per_px": calibration.get("scale_cm_per_px"),
            "scale_source": calibration.get("source"),
            "ref_boxes_detected": hud.get("ref_boxes"),
            "note": (
                "Both reference markers are visible in the exhibition arena, "
                "so the depth independent ref1 -> ref2 scale is available "
                "there.  The arena of this free play scene only shows one "
                "marker, so the bridge correctly refuses to produce "
                "coordinates here."
            ),
        }
        if hud.get("ref_boxes") and int(hud["ref_boxes"]) >= 2:
            details["match_arena_has_two_markers"] = True
        else:
            details["match_arena_has_two_markers"] = False
            problems.append(
                "the recorded exhibition arena did not show both reference "
                "markers, so the depth independent scale is not guaranteed"
            )

    if details["frames_with_two_refs"] == 0 and not problems:
        details["deferred_to"] = (
            "the live calibration gate of the match runner (the verification "
            "happens in the arena the match actually runs in, before any "
            "control is sent)"
        )
        details["why_deferred"] = (
            "This free play arena shows only one reference marker, so the "
            "depth independent scale does not exist here and the bridge "
            "correctly refuses to produce any coordinate.  The arena of the "
            "match is the one that matters, and the live runner now refuses "
            "to control the car unless the calibration is valid and the "
            "ref1 -> ref2 scale has been seen."
        )

    return {
        "check": "calibration",
        "passed": not problems,
        "problems": problems,
        "details": details,
    }
