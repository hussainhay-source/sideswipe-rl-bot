"""GSB preflight - the tests that SEND REAL GAME INPUT (S3 preflight split).

    python live/preflight/input_tests.py --test dodge --authorize-input

Nothing here runs as part of ``run_preflight.py``: ``--check all`` sends no
input.  A test in this module refuses to start unless all of the following
hold, checked in this order.  Nothing is opened before the first two pass.

1. ``--authorize-input`` was given on the command line;
2. the operator typed the confirmation phrase exactly;
3. BlueStacks is already the foreground window (Policy B: it is never forced);
4. a match is running: every sampled frame shows the tracked player, the ball
   and both *identified* calibration markers (one ref1, one ref2);
5. the S1 ``SafeController`` accepts the keymap and no mapped key is down.

Every key goes through the S1 ``SafeController``: keys are sent or released
only while BlueStacks is in front, and focus loss locks the session out.  At
the end the S1 key safety runs; if keys are still owned, the CLI waits for
BlueStacks the way ``run_live_match.py`` does, never forcing the focus.  F10
stops the test.

The dodge A/B test (moved here unchanged in substance from ``checks.py``):

* trial A (control): a jump with no direction held - the car keeps its
  orientation, so its sprite stays wide (w > h);
* trial B (test): the same jump, then the Jump button is pressed again while
  the stick points **up**, which must flip the car so that its nose points
  up - the sprite becomes tall (h > w).
"""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BLUESTACKS = Path(__file__).resolve().parents[3] / "bluestacks-connection"
if str(BLUESTACKS) not in sys.path:
    sys.path.append(str(BLUESTACKS))

from live.bridge import _control_intent_class, hud_from_objects  # noqa: E402
from live.preflight.checks import (  # noqa: E402
    _controller_snapshot,
    _keymap_snapshot,
    _record_key_event,
    _tracked_player,
)
from live.safe_control import (  # noqa: E402
    EXIT_ABANDONED,
    EXIT_ORPHANED,
    ApplyResult,
    ControlSession,
    KeyAlreadyDownError,
    SafeController,
    UnsafeKeymapError,
    Win32InputBackend,
    is_safe_result,
    wait_for_release,
)

CONFIRM_PHRASE = "SEND DODGE INPUT"
#: frames sampled to verify that a match is running; every one must pass
MATCH_SAMPLE_FRAMES = 10
EXIT_REFUSED = 2
RESULTS = ROOT / "live_artifacts" / "preflight" / "preflight_results.json"

_ACCEPTED_RESULTS = (ApplyResult.APPLIED, ApplyResult.NO_CHANGE)


class InputTestRefused(RuntimeError):
    """A precondition failed before any key was sent."""


class InputTestAborted(RuntimeError):
    """The test stopped while running (F10, focus loss, refused send)."""


@dataclass
class InputTestFactories:
    """Injection points (tests use fakes; ``None`` = the real component)."""

    source: Callable[[], Any] | None = None
    detector: Callable[[], Any] | None = None
    tracker: Callable[[int, int], Any] | None = None
    backend: Callable[[], Any] | None = None
    keymap: Callable[[], Any] | None = None
    f10_pressed: Callable[[], bool] | None = None
    intent_cls: Any = None


def _resolve(factories: InputTestFactories | None) -> InputTestFactories:
    f = factories or InputTestFactories()
    source, detector, tracker = f.source, f.detector, f.tracker
    keymap, f10_pressed = f.keymap, f.f10_pressed
    if source is None:
        from bsc.capture import PrintWindowSource as source  # noqa: N813
    if detector is None:
        from bsc.vision import YoloDetector

        def detector() -> Any:
            return YoloDetector(device=0)
    if tracker is None:
        from bsc.config import TRACKER_CORE
        from bsc.tracking import ExistingTrackerAdapter

        def tracker(width: int, height: int) -> Any:
            return ExistingTrackerAdapter(width=width, height=height, tracker_core_path=TRACKER_CORE)
    if keymap is None:
        from bsc.controller import load_keymap as keymap
    if f10_pressed is None:
        from bsc.winfocus import f10_pressed
    return InputTestFactories(
        source=source,
        detector=detector,
        tracker=tracker,
        backend=f.backend or Win32InputBackend,
        keymap=keymap,
        f10_pressed=f10_pressed,
        intent_cls=f.intent_cls or _control_intent_class(),
    )


class _TrialController:
    """What ``_dodge_trial`` needs, on top of the S1 ``SafeController``.

    Every key goes through ``SafeController.apply``.  A refused or partial
    send, focus loss or F10 aborts the trial; the S1 key safety then runs.
    """

    require_foreground = True

    def __init__(self, controller: SafeController, session: ControlSession, keymap: Any,
                 f10_pressed: Callable[[], bool], intent_cls: Any) -> None:
        self._controller = controller
        self._session = session
        self.keymap = keymap
        self._f10 = f10_pressed
        self._intent_cls = intent_cls
        self.applied_count = 0
        self.last_intent: Any = None
        self.results: list[str] = []

    @property
    def allow_live_input(self) -> bool:
        return bool(self._controller.live_input)

    @property
    def closed(self) -> bool:
        return bool(self._session.locked_out)

    @property
    def _pressed(self) -> set[int]:
        return {int(k.vk) for k in self._session.snapshot().owned}

    def _send(self, intent: Any) -> None:
        if self._f10():
            self._session.request_stop("f10")
            raise InputTestAborted("F10 pressed")
        result = self._controller.apply(intent)
        self.applied_count += 1
        self.last_intent = intent
        self.results.append(result)
        if result not in _ACCEPTED_RESULTS:
            raise InputTestAborted(f"the controller did not apply the intent: {result}")

    def apply(self, intent: Any) -> None:
        self._send(intent)

    def release_all(self) -> None:
        self._send(self._intent_cls(steer=0.0, move_y=0.0, jump=False, boost=False, release_all=True))


# ---------------------------------------------------------------------------
def verify_match_running(source: Any, detector: Any, tracker: Any,
                         frames: int = MATCH_SAMPLE_FRAMES) -> tuple[bool, dict[str, Any]]:
    """Every sampled frame must show the tracked player, the ball and both
    identified calibration markers.  Reads frames only; sends nothing."""
    counts = {"sampled": 0, "player": 0, "ball": 0, "identified_markers": 0, "capture_none": 0}
    for _ in range(int(frames)):
        packet = source.read()
        if packet is None:
            counts["capture_none"] += 1
            continue
        counts["sampled"] += 1
        vision = detector.infer(packet)
        tracking = tracker.update(vision)
        _player, present, _conflict = _tracked_player(tracking)
        ball = getattr(tracking, "ball", None)
        if present:
            counts["player"] += 1
        if ball is not None and getattr(ball, "present", False):
            counts["ball"] += 1
        if hud_from_objects(list(vision.objects)).ref_identity_confident:
            counts["identified_markers"] += 1
    n = int(frames)
    ok = counts["sampled"] == n and all(counts[k] == n for k in ("player", "ball", "identified_markers"))
    return ok, counts


# ---------------------------------------------------------------------------
def _dodge_trial(
    source: Any,
    detector: Any,
    controller: Any,
    *,
    hold_direction: bool,
    seconds: float = 1.6,
    tracker: Any | None = None,
    intent_cls: Any = None,
) -> dict[str, Any]:
    """One instrumented dodge trial (moved from ``checks.py`` in S3).

    ``controller`` is a ``_TrialController`` (the S1 ``SafeController``
    underneath).  Requires an ``ExistingTrackerAdapter`` (or a compatible
    fake in tests); measures ``tracking.player`` instead of selecting the
    first ``car`` box.  Controller events are recorded numerically in RAM.
    """
    ControlIntent = intent_cls or _control_intent_class()

    if tracker is None:
        raise ValueError("tracker is required; use ExistingTrackerAdapter")

    aspects: list[tuple[float, float]] = []
    sample_records: list[dict[str, Any]] = []
    vision_loss: list[dict[str, Any]] = []
    key_events: list[dict[str, Any]] = []
    phase_events: list[dict[str, Any]] = []
    tracking_ids: list[int | None] = []
    measured_frames = 0
    predicted_frames = 0
    identity_conflicts = 0
    missing_player_frames = 0
    tracking_ms: list[float] = []

    keymap_before = _keymap_snapshot(controller)
    controller_before = _controller_snapshot(controller)
    started = time.perf_counter()
    deadline = started + seconds
    plan = [
        (0.30, "release_jump"),
        (0.36, "hold_up" if hold_direction else "no_direction"),
        (0.42, "second_press"),
        (0.48, "release_all"),
    ]

    def apply_recorded(intent: Any, phase: str, now_s: float) -> None:
        _record_key_event(key_events, controller, intent, phase=phase, now_s=now_s,
                          send_input_called=True)
        phase_events.append(
            {
                "phase": phase,
                "scheduled_t": None,
                "actual_t": round(float(now_s), 4),
                "applied_count_before": int(getattr(controller, "applied_count", 0)),
            }
        )
        controller.apply(intent)
        key_events[-1]["controller_after"] = _controller_snapshot(controller)
        key_events[-1]["applied_count_after"] = int(getattr(controller, "applied_count", 0))
        phase_events[-1]["applied_count_after"] = int(getattr(controller, "applied_count", 0))

    # t=0.00 jump (press)
    apply_recorded(ControlIntent(steer=0.0, move_y=0.0, jump=True, boost=False), "t0_jump", 0.0)
    phase_events[0]["scheduled_t"] = 0.0

    stage = 0
    while time.perf_counter() < deadline:
        now = time.perf_counter() - started
        if stage < len(plan) and now >= plan[stage][0]:
            scheduled, action = plan[stage]
            if action == "release_jump":
                intent = ControlIntent(steer=0.0, move_y=0.0, jump=False, boost=False)
            elif action == "hold_up":
                intent = ControlIntent(steer=0.0, move_y=1.0, jump=False, boost=False)
            elif action == "second_press":
                intent = ControlIntent(
                    steer=0.0,
                    move_y=1.0 if hold_direction else 0.0,
                    jump=True,
                    boost=False,
                )
            else:
                intent = ControlIntent(
                    steer=0.0, move_y=0.0, jump=False, boost=False, release_all=True
                )
            apply_recorded(intent, action, now)
            phase_events[-1]["scheduled_t"] = scheduled
            stage += 1

        packet = source.read()
        if packet is None:
            vision_loss.append({"t": round(time.perf_counter() - started, 4), "reason": "capture_none"})
            continue
        vision = detector.infer(packet)
        try:
            tracking = tracker.update(vision)
        except Exception as exc:  # noqa: BLE001
            vision_loss.append(
                {"t": round(time.perf_counter() - started, 4), "reason": f"tracker_error:{exc!r}"}
            )
            continue

        player, present, conflict = _tracked_player(tracking)
        box = tuple(float(v) for v in player.bbox) if present else None
        track_id = int(player.track_id) if present else None
        tracking_ids.append(track_id)
        tracking_ms.append(float(getattr(tracking, "tracking_ms", 0.0)))
        status = str(getattr(player, "status", "missing")) if present else "missing"
        if conflict:
            identity_conflicts += 1
        if not present:
            missing_player_frames += 1
            vision_loss.append({"t": round(time.perf_counter() - started, 4), "reason": "player_missing"})
            continue
        if conflict:
            vision_loss.append({"t": round(time.perf_counter() - started, 4), "reason": "player_opponent_same"})
            continue
        if status == "MeasurementStatus.MEASURED" or str(getattr(player.status, "value", status)) == "measured":
            measured_frames += 1
        else:
            predicted_frames += 1

        width = max(1.0, box[2] - box[0])
        height = max(1.0, box[3] - box[1])
        aspect = height / width
        t = time.perf_counter() - started
        aspects.append((t, aspect))
        sample_records.append(
            {
                "t": round(t, 4),
                "frame_index": int(getattr(tracking, "frame_index", -1)),
                "tracked": True,
                "track_id": track_id,
                "track_key": getattr(player, "track_key", f"car:{track_id}"),
                "role": getattr(player, "role", None),
                "bbox": [round(v, 4) for v in box],
                "width_px": round(width, 4),
                "height_px": round(height, 4),
                "aspect": round(aspect, 4),
                "confidence": float(getattr(player, "confidence", 0.0)),
                "status": status,
                "age_frames": int(getattr(player, "age_frames", 0)),
                "hits": int(getattr(player, "hits", 0)),
                "player_opponent_same": conflict,
                "all_car_ids": list(getattr(tracking, "all_car_ids", ())),
                "tracking_ms": float(getattr(tracking, "tracking_ms", 0.0)),
                "detection_count": int(getattr(tracking, "detection_count", 0)),
            }
        )

    end_t = time.perf_counter() - started
    controller.release_all()
    controller_after = _controller_snapshot(controller)
    tracked_ids = [t for t in tracking_ids if t is not None]
    id_changes = sum(1 for a, b in zip(tracked_ids, tracked_ids[1:]) if a != b)
    stable_id = len(set(tracked_ids)) == 1 if tracked_ids else False
    tracking_stability = {
        "frames_seen": len(tracking_ids),
        "tracked_player_frames": len(tracked_ids),
        "missing_player_frames": missing_player_frames,
        "identity_conflict_frames": identity_conflicts,
        "track_id_changes": id_changes,
        "stable_single_track_id": stable_id,
        "measured_frames": measured_frames,
        "predicted_frames": predicted_frames,
        "max_age_frames": max((s["age_frames"] for s in sample_records), default=0),
        "min_hits": min((s["hits"] for s in sample_records), default=0),
        "mean_tracking_ms": round(sum(tracking_ms) / max(1, len(tracking_ms)), 4),
    }
    return {
        "hold_direction": hold_direction,
        "samples": len(aspects),
        "max_aspect": round(max((a for _t, a in aspects), default=0.0), 3),
        "final_aspect": round(aspects[-1][1], 3) if aspects else 0.0,
        "aspect_curve": [[round(t, 3), round(a, 3)] for t, a in aspects],
        "sample_records": sample_records,
        "phase_timings": {
            "start": round(started, 4),
            "t0_jump": 0.0,
            "scheduled_plan": plan,
            "phase_events": phase_events,
            "end_t": round(end_t, 4),
            "duration_s": round(end_t, 4),
            "deadline_s": seconds,
        },
        "vision_loss": vision_loss,
        "tracking_stability": tracking_stability,
        "key_events": key_events,
        "keymap": keymap_before,
        "controller_before": controller_before,
        "controller_after": controller_after,
        "controller": "S1 SafeController (Policy B)",
        "mechanical_simulation_results_separate": True,
        "real_game_results_separate": True,
    }


def _dodge_verdict(details: dict[str, Any], problems: list[str]) -> None:
    max_control = float(details["trial_a_control_jump_only"]["max_aspect"])
    max_test = float(details["trial_b_dodge_up"]["max_aspect"])
    details["max_aspect_control"] = max_control
    details["max_aspect_dodge_up"] = max_test
    details["expected"] = (
        "the control jump keeps the car horizontal (h/w < 1); the upward "
        "dodge makes it vertical (h/w > 1)"
    )
    if max_test <= 1.0:
        problems.append(
            f"the upward dodge did not turn the car: the sprite stayed wide "
            f"(max h/w = {max_test}), so the dodge direction did not reach "
            "the stick as 'up'"
        )
    if max_control >= 1.0:
        problems.append(
            f"the control jump also turned the car (max h/w = {max_control}); "
            "the measurement cannot discriminate the direction"
        )
    if max_test - max_control < 0.4:
        problems.append(
            f"the discrimination between the trials is too small "
            f"({max_control:.2f} vs {max_test:.2f})"
        )


# ---------------------------------------------------------------------------
def run_dodge_test(
    *,
    input_fn: Callable[[str], str] = input,
    factories: InputTestFactories | None = None,
    session: ControlSession | None = None,
    trial_seconds: float = 1.6,
    pause_s: float = 1.2,
    pending_timeout: float | None = None,
    results_path: Path | None = RESULTS,
    out: Callable[[str], None] = print,
) -> tuple[int, dict[str, Any]]:
    """The dodge A/B test.  The caller has checked ``--authorize-input``."""
    details: dict[str, Any] = {}
    problems: list[str] = []
    outcome: dict[str, Any] = {"check": "dodge", "passed": False, "problems": problems, "details": details}

    # -- 2. typed confirmation (nothing has been opened yet) --------------
    try:
        typed = input_fn(f'This test sends REAL game input. Type "{CONFIRM_PHRASE}" to continue: ')
    except (EOFError, KeyboardInterrupt):
        typed = None
    if (typed or "").strip() != CONFIRM_PHRASE:
        problems.append("refused: the confirmation phrase was not typed")
        details["refused"] = "confirmation_not_given"
        out("REFUSED: the confirmation phrase was not typed; nothing was opened or sent")
        return EXIT_REFUSED, outcome

    f = _resolve(factories)
    if session is None:
        session = ControlSession(report_dir=ROOT / "live_artifacts")
    atexit.register(session.atexit_fallback)
    source: Any = None
    attached = False
    try:
        try:
            source = f.source()
            source.open()
            viewport = source.viewport
            hwnd = int(viewport.window.hwnd)
            width, height = int(viewport.width), int(viewport.height)
            details["window_hwnd"] = hwnd

            # -- 3. Policy B: BlueStacks must already be in front ----------
            backend = f.backend()
            if backend.foreground() != hwnd:
                raise InputTestRefused("bluestacks_not_foreground: bring BlueStacks to the front yourself")

            # -- 4. a match must be running ---------------------------------
            detector = f.detector()
            match_ok, match = verify_match_running(source, detector, f.tracker(width, height))
            details["match_check"] = match
            if not match_ok:
                raise InputTestRefused("match_not_running: player, ball and both identified markers "
                                       "were not seen in every sampled frame")
            if backend.foreground() != hwnd:
                raise InputTestRefused("bluestacks_not_foreground")

            # -- 5. the S1 SafeController -----------------------------------
            keymap = f.keymap()
            try:
                controller = SafeController(session, backend, hwnd, keymap, live_input=True)
            except (UnsafeKeymapError, KeyAlreadyDownError) as exc:
                raise InputTestRefused(f"controller_refused: {exc}") from exc
            session.attach_controller(controller)
            attached = True
            trial = _TrialController(controller, session, keymap, f.f10_pressed, f.intent_cls)

            try:
                details["trial_a_control_jump_only"] = _dodge_trial(
                    source, detector, trial, hold_direction=False, seconds=trial_seconds,
                    tracker=f.tracker(width, height), intent_cls=f.intent_cls)
                time.sleep(pause_s)
                details["trial_b_dodge_up"] = _dodge_trial(
                    source, detector, trial, hold_direction=True, seconds=trial_seconds,
                    tracker=f.tracker(width, height), intent_cls=f.intent_cls)
            except InputTestAborted as exc:
                problems.append(f"aborted: {exc}")
                details["aborted"] = str(exc)
            details["apply_results"] = list(trial.results)
            if not problems:
                _dodge_verdict(details, problems)
        except InputTestRefused as exc:
            problems.append(f"refused: {exc}")
            details["refused"] = str(exc)
    finally:
        # S1: lock out key-downs, then the Policy B key safety (key-ups only,
        # only while BlueStacks is in front).
        session.request_stop("input_test_done")
        result = session.key_safety(wait_s=2.0, origin="input_test")
        details["key_safety"] = result.to_dict()
        details["controller_attached"] = attached
        if source is not None:
            try:
                source.close()
            except Exception as exc:  # noqa: BLE001
                details["source_close_error"] = repr(exc)

    exit_code = 0 if not problems else EXIT_REFUSED
    wait_outcome = "not_needed"
    if not is_safe_result(session.key_safety_result) and session.status().get("owned_keys"):
        wait_outcome = wait_for_release(session, timeout_s=pending_timeout, out=out)
    details["release_wait"] = wait_outcome
    if not session.status().get("owned_keys"):
        atexit.unregister(session.atexit_fallback)
    if wait_outcome in ("abandoned_interrupt", "abandoned_timeout", "abandoned"):
        problems.append("keys were left held: " + ", ".join(session.status().get("owned_keys") or []))
        exit_code = EXIT_ABANDONED
    elif wait_outcome == "orphaned":
        problems.append("keys were orphaned: " + ", ".join(session.status().get("owned_keys") or []))
        exit_code = EXIT_ORPHANED

    outcome["passed"] = not problems
    if results_path is not None:
        _save_outcome(Path(results_path), outcome)
    return exit_code, outcome


def _save_outcome(path: Path, outcome: dict[str, Any]) -> None:
    results: dict[str, Any] = {"schema": "gsb.v2.preflight.v1", "checks": {}}
    if path.is_file():
        results = json.loads(path.read_text(encoding="utf-8"))
    results.setdefault("checks", {})["dodge"] = outcome
    results["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None, *, input_fn: Callable[[str], str] = input,
         factories: InputTestFactories | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", choices=("dodge",), default="dodge")
    parser.add_argument("--authorize-input", action="store_true",
                        help="required: this test presses real game keys")
    parser.add_argument("--trial-seconds", type=float, default=1.6)
    parser.add_argument("--pending-timeout", type=float, default=None,
                        help="stop waiting for BlueStacks after this many seconds (keys stay held)")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    if args.trial_seconds < 0.6:
        parser.error("--trial-seconds must be at least 0.6 (the dodge plan ends at 0.48 s)")

    # -- 1. explicit authorization (nothing is opened before this) --------
    if not args.authorize_input:
        print("REFUSED: this test sends real game input; run it with --authorize-input "
              "(and only with separate, explicit approval). Nothing was opened or sent.")
        return EXIT_REFUSED

    code, outcome = run_dodge_test(input_fn=input_fn, factories=factories, trial_seconds=args.trial_seconds,
                                   pending_timeout=args.pending_timeout, results_path=args.results)
    status = "PASS" if outcome["passed"] else "FAIL"
    print(f"[{status}] dodge")
    for problem in outcome["problems"]:
        print(f"        ! {problem}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
