"""Live runner: capture -> YOLO -> tracker -> bridge -> policy -> keyboard.

Safety properties (S1, Policy B - see ``live/safe_control.py``):

* ``SafeController`` is the only key sender.  A key-down or key-up is only
  sent while BlueStacks is the foreground window; nothing here ever sets the
  foreground window.  The SendInput focus race documented in
  ``live/safe_control.py`` cannot be prevented: the runner does not
  guarantee that every event reaches BlueStacks.
* The run aborts at start-up if BlueStacks is not in front, if the keymap
  contains a key outside W/A/S/D/Space/Shift, or if a mapped key is already
  down.  Focus loss during the run ends the run (no automatic resume).
* Stop, F10, every exception and a capture-thread failure all leave through
  one serialized cleanup path: key safety first (Policy B), then resources.
  Unexpected exceptions are recorded with their traceback and re-raised.
* F10 is polled globally and stops the run.
* No frame, image or video is written; only numeric JSON metrics.

Added by the repair stages (docs/handoff/GSB-REPAIR-STATUS.md):

* S2 runtime reliability (``live/runtime_guard.py``): frame freshness,
  tracking reliability, capture stalls and a W-A watchdog (it only requests
  the S1 safe stop).  A run that can send real input needs approved
  ``runtime_limits`` - none are approved yet.
* S4 orientation (``live/orientation.py``): the bridges play the simulator
  role of the configured screen convention (own goal right -> role orange,
  attack -X, whatever the team colour); no intent is applied unless the
  orientation is CONFIRMED (operator confirmation + kickoff evidence;
  ``kickoff_frames`` is not approved yet).
* S5 strict calibration (``live/calibration_state.py``): only a calibration
  VERIFIED for the current frame reaches the policy or ``apply``;
  K / T / spread are not approved yet.
* S6 model contract (``live/model_contract.py``): checkpoint hash, input /
  action shape and kept-field layout are checked at start; the time features
  use the trained episode horizon (interim policy); capture timestamps drive
  velocities.
* S7 ``status_snapshot()`` feeds the launcher's status panel.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
for extra in (str(PROJECT), str(Path(__file__).resolve().parents[2] / "bluestacks-connection")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

# The BlueStacks connection package needs OpenCV and Ultralytics, which live in
# the project's vision runtime.  Its imports are therefore deferred into
# ``run()`` so that this module (and its safety helpers) stay importable with a
# plain Python interpreter.

from live.bridge import ActionBridge, ObservationBridge  # noqa: E402
from live.safe_control import (  # noqa: E402
    ApplyResult,
    ControlSession,
    KeyAlreadyDownError,
    SafeController,
    UnsafeKeymapError,
    VK_NAMES,
    Win32InputBackend,
)
from live.calibration_state import CalibrationLimits, StrictSceneCalibration  # noqa: E402  (S5)
from live.scfield_calibration import ScFieldCalibration, ScFieldCalibrationParams  # noqa: E402  (S.C. Field)
from live.recovery import (  # noqa: E402  (ACTIVE / RECOVERY / SAFE HOLD)
    CONTROL_ACTIVE,
    CONTROL_RECOVERY,
    CONTROL_SAFE_HOLD,
    RECOVERABLE_BALL_REASONS,
    RecoveryContext,
    RecoveryStats,
    decide as recovery_decide,
)
from live.ball_filter import ScreenFixedBallFilter  # noqa: E402  (false-ball fix A)
from live.kickoff_detect import KickoffDetector  # noqa: E402  (automatic kickoff mark)
from live.kickoff_detect import limits_for_calibration as kickoff_limits_for  # noqa: E402
from live.kickoff_input import (  # noqa: E402  (F9 incident: operator key events)
    VK_F9, VK_F10, LowLevelKeyboardListener, OperatorKeyEvents, PressTracker, foreground_info, vk_name,
)
from live.test_run_record import (  # noqa: E402  (TEST RUN record v3)
    COLUMNS_V3, DETECTION_FIELDS, SCHEMA_V3, ball_track_columns, detection_records,
)
from live.floor_probe import floor_edge_row, row_profiles  # noqa: E402  (numbers only)
from observations.memory import MEMORY_DIM, MemoryFeatures  # noqa: E402
from live.model_contract import (  # noqa: E402  (S6 model input semantics)
    resolve_heading_mode,
    resolve_velocity_mode,
    BRIDGE_STEPS_PER_SECOND,
    TIME_FEATURE_POLICY,
    check_model_contract,
    checkpoint_training_arenas,
    resolve_observation_horizon,
)
from live.orientation import (  # noqa: E402  (S4 field orientation)
    FieldOrientation,
    OrientationMonitor,
    car_goal_area_side,
    gate_orientation,
    goal_direction_check,
)
from live.runtime_guard import (  # noqa: E402  (S2 runtime reliability)
    RuntimeGuardState,
    RuntimeLimits,
    Verdict,
)
from observations.v2 import OBS_V2_DIM  # noqa: E402
from observations.v3 import OBS_V3_DIM, ObservationV3  # noqa: E402
from training.ppo import (  # noqa: E402
    FactorisedCategoricalPolicy,
    RunningNormaliser,
    load_checkpoint,
)


class CaptureFailedError(RuntimeError):
    """The capture thread failed; the original exception is the ``__cause__``."""


@dataclass
class RunnerFactories:
    """Injectable dependencies (defaults: the BlueStacks connection classes)."""

    source: Callable[[], Any] | None = None
    detector: Callable[..., Any] | None = None
    tracker: Callable[..., Any] | None = None
    backend: Callable[[], Any] | None = None
    keymap: Callable[[], Any] | None = None
    f10_pressed: Callable[[], bool] | None = None
    # final mission: the operator's kickoff hotkey (F9, read like F10 with
    # GetAsyncKeyState - BlueStacks keeps the focus, nothing is sent)
    kickoff_pressed: Callable[[], bool] | None = None
    # F9 incident: the shared operator key-event record (the launcher's, so the
    # launcher and the runner see the same F9 event).  None = the runner starts
    # its own passive keyboard listener when it reads the real keyboard.
    operator_keys: Any = None
    # which process owns the foreground when focus is lost (diagnostics only)
    foreground_info: Callable[[], dict] | None = None
    # False = never start a keyboard listener (the launcher: kickoff and stop
    # are buttons; F9 / F10 stay optional key-state extras)
    keyboard_listener: bool = True
    clock: Callable[[], float] | None = None
    tracker_core_path: Any = None
    yolo_weights: Any = None
    # S2: optional watchdog factory (tests); default RuntimeWatchdog
    watchdog: Callable[..., Any] | None = None


#: S2: per-frame metric lists bounded to ``RuntimeLimits.metrics_window``
_BOUNDED_METRIC_FIELDS: tuple[str, ...] = (
    "capture_ms", "capture_read_ms", "capture_wait_ms", "capture_queue_age_ms",
    "vision_ms", "tracking_ms", "observation_ms", "policy_ms", "safety_gate_ms",
    "decision_ms", "control_ms", "input_ms", "total_ms", "ball_speed_cm_s",
    "car_speed_cm_s", "decision_age_ms", "frame_gap_ms",
)


@dataclass
class LiveMatchConfig:
    duration_s: float = 60.0
    warmup_frames: int = 8
    required_ready_streak: int = 5
    # S8 (I-28): ``warmup_frames``, ``max_dt_s``, ``focus_retry_s`` and
    # ``max_lost_frames`` are accepted for compatibility but NOT read by the
    # runner (audit I-16).  Frame age / gaps and sustained vision loss are
    # handled by the S2 ``runtime_limits``; there is no match-end detection.
    max_dt_s: float = 0.20
    focus_retry_s: float = 8.0
    max_frames: int = 0  # counts applied (controlled) frames only
    decision_hz: float = 0.0  # 0 = every frame
    # GSB-VERTICAL-REFERENCE.md: record numbers-only floor row profiles of
    # every processed frame next to the calibration's ground line
    floor_probe: bool = False
    # GSB-FOCUS-PAUSE.md: when BlueStacks loses the foreground, send nothing,
    # wait, and resume when it is back in front (instead of ending the run)
    pause_on_focus_loss: bool = False
    max_lost_frames: int = 90  # not read (see above)
    pipeline_capture: bool = True  # overlap the capture with the inference
    # Preflight safety gate: the control may only be engaged on a valid
    # calibration, and the depth independent ref1 -> ref2 scale must have
    # been seen once, otherwise the absolute positions would drift with the
    # ball's depth (the defect the compatibility audit found).
    require_valid_calibration: bool = True
    calibration_ref_timeout_s: float = 30.0
    # S2: approved runtime limits.  ``None`` = not approved: real input is
    # refused (fail closed); runs that cannot send real input keep S1 behaviour.
    runtime_limits: Any = None
    # S4: approved kickoff-evidence settings (``OrientationEvidenceLimits``).
    # ``None`` = not approved: orientation can never be CONFIRMED and a run
    # that could send real input is refused.
    orientation_evidence: Any = None
    # S5: strict calibration settings (``CalibrationLimits``).  ``None`` = not
    # approved: a run that could send real input is refused; other runs keep
    # the existing SceneCalibration.  ``ref_timeout_s`` defaults to
    # ``calibration_ref_timeout_s`` above (I-08: now enforced).
    calibration_limits: Any = None
    # S11: run one detector inference on a real frame before the timed loop
    # (the first YOLO predict() pays the device initialisation cost - 3.5 s
    # recorded - which must not count as a control-loop stall).  ``None`` =
    # on for the real YOLO detector, off for an injected (test) detector.
    detector_warmup: Any = None
    # S6 (I-21): the horizon of the elapsed/remaining time features, in
    # seconds.  ``None`` = the episode length the checkpoint was trained with
    # (its training_config.json).  Never the run duration, never one step.
    observation_horizon_s: Any = None
    # S6 (I-25): when set, the checkpoint's SHA-256 must equal it.
    expected_checkpoint_sha256: Any = None
    # user-run: before the input setup, WAIT (no timeout) until the operator
    # brings BlueStacks to the front, instead of refusing at once.  The
    # launcher / CLI have the focus when the run is started.  Nothing is
    # sent and no key is owned while waiting; stop / F10 end the wait; the
    # foreground is never forced (Policy B).  False = refuse at once.
    await_foreground: bool = False
    # First supervised run (S.C. Field).  ``field`` selects the geometry of
    # the whole run: "scfield" = the S.C. Field dolly calibration
    # (live/scfield_calibration.py) and the elevated-goal observation
    # contract; "basic_legacy" = the previous ref1->ref2 span path (kept for
    # compatibility; never valid for live control on S.C. Field).
    field: str = "basic_legacy"
    # the operator-APPROVED S.C. Field calibration (ScFieldCalibrationParams)
    scfield_calibration: Any = None
    # TEST RUN only: the PROPOSED calibration, used when nothing is approved
    # (never for real input; labelled "PROPOSED" in the panel)
    scfield_calibration_proposal: Any = None
    # True only when runtime_limits / orientation_evidence / the calibration
    # came from the operator's approval file (live/approved_values.apply_to).
    # A real-input run refuses anything else (TEST RUN may rehearse proposals).
    values_approved: bool = False
    # Per-run operator acknowledgement that the checkpoint was NOT trained on
    # the selected field (it is told the real geometry, but never learned it).
    accept_untrained_field: bool = False
    # Recovery movement (live/recovery.py RecoveryLimits).  ``None`` = not
    # validated: a ball-only loss is SAFE HOLD (all keys up), as before.
    recovery_limits: Any = None
    # Automatic kickoff mark (live/kickoff_detect.py): the S.C. Field kickoff
    # configuration opens the same kickoff-evidence window as the KICKOFF
    # button.  It never confirms anything: the 10-frame evidence decides.
    auto_kickoff: bool = False
    # A kickoff window that EXPIRED without enough evidence waits for the next
    # kickoff instead of ending the run (CONTRADICTED still ends it).  Each
    # window needs its own consecutive valid frames.
    kickoff_retry_after_expiry: bool = False


FIELD_SCFIELD = "scfield"
CAR_HALF_LENGTH_CM = 85.0  # physics.json vehicle default_physics_data body polygon (+-85 cm)
FIELD_LEGACY = "basic_legacy"
PROCESSED_TIMING_LIMIT = 36000  # per-frame timing rows kept (memory bound)


@dataclass
class LiveMatchMetrics:
    frames: int = 0
    decisions: int = 0
    control_applies: int = 0
    control_changes: int = 0
    release_count: int = 0
    safety_release_count: int = 0
    release_reasons: dict[str, int] = field(default_factory=dict)
    vision_loss_events: int = 0
    vision_loss_frames: int = 0
    invalid_observation_frames: int = 0
    invalid_calibration_frames: int = 0
    frame_errors: int = 0
    safety_gate_failures: int = 0
    safety_gate_reasons: dict[str, int] = field(default_factory=dict)
    ref_scale_frames: int = 0
    first_ref_scale_at_s: float | None = None
    aborted: bool = False
    abort_reason: str = ""
    f10_stop: bool = False
    jump_presses: int = 0
    jump_held_frames: int = 0
    boost_frames: int = 0
    degraded_flips: int = 0
    unsupported_action_frames: int = 0
    action_histogram: dict[int, list[int]] = field(default_factory=dict)
    calibration_sources: dict[str, int] = field(default_factory=dict)
    capture_ms: list[float] = field(default_factory=list)
    capture_read_ms: list[float] = field(default_factory=list)
    capture_wait_ms: list[float] = field(default_factory=list)
    capture_queue_age_ms: list[float] = field(default_factory=list)
    capture_dropped_frames: int = 0
    capture_frame_order_errors: int = 0
    capture_duplicate_frames: int = 0
    vision_ms: list[float] = field(default_factory=list)
    tracking_ms: list[float] = field(default_factory=list)
    observation_ms: list[float] = field(default_factory=list)
    policy_ms: list[float] = field(default_factory=list)
    safety_gate_ms: list[float] = field(default_factory=list)
    decision_ms: list[float] = field(default_factory=list)
    control_ms: list[float] = field(default_factory=list)
    input_ms: list[float] = field(default_factory=list)
    total_ms: list[float] = field(default_factory=list)
    ball_speed_cm_s: list[float] = field(default_factory=list)
    car_speed_cm_s: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    # S2 runtime reliability.  ``capture_queue_age_ms`` measures only the time
    # a frame waited in the queue; ``decision_age_ms`` is the frame's age when
    # its control decision is sent, ``frame_gap_ms`` the gap between frames.
    decision_age_ms: list[float] = field(default_factory=list)
    frame_gap_ms: list[float] = field(default_factory=list)
    stale_frames_dropped: int = 0
    invalid_timestamp_frames: int = 0
    out_of_order_frames: int = 0
    future_timestamp_frames: int = 0
    decision_rejections: dict[str, int] = field(default_factory=dict)
    tracking_rejections: dict[str, int] = field(default_factory=dict)
    capture_stall_releases: int = 0

    def to_dict(self) -> dict[str, Any]:
        def stats(values: list[float]) -> dict[str, float]:
            if not values:
                return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
            arr = np.asarray(values, dtype=np.float64)
            return {
                "mean": float(arr.mean()),
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "max": float(arr.max()),
            }

        return {
            "frames": self.frames,
            "decisions": self.decisions,
            "control_applies": self.control_applies,
            "control_changes": self.control_changes,
            "release_count": self.release_count,
            "safety_release_count": self.safety_release_count,
            "release_reasons": dict(self.release_reasons),
            "vision_loss_events": self.vision_loss_events,
            "vision_loss_frames": self.vision_loss_frames,
            "invalid_observation_frames": self.invalid_observation_frames,
            "invalid_calibration_frames": self.invalid_calibration_frames,
            "frame_errors": self.frame_errors,
            "safety_gate_failures": self.safety_gate_failures,
            "safety_gate_reasons": dict(self.safety_gate_reasons),
            "ref_scale_frames": self.ref_scale_frames,
            "first_ref_scale_at_s": self.first_ref_scale_at_s,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "f10_stop": self.f10_stop,
            "jump_presses": self.jump_presses,
            "jump_held_frames": self.jump_held_frames,
            "boost_frames": self.boost_frames,
            "degraded_flips": self.degraded_flips,
            "unsupported_action_frames": self.unsupported_action_frames,
            "action_histogram": {
                str(axis): counts
                for axis, counts in sorted(self.action_histogram.items())
            },
            "calibration_sources": dict(self.calibration_sources),
            "timing_ms": {
                "capture": stats(self.capture_ms),
                "capture_read": stats(self.capture_read_ms),
                "capture_wait": stats(self.capture_wait_ms),
                "capture_queue_age": stats(self.capture_queue_age_ms),
                "capture_dropped_frames": self.capture_dropped_frames,
                "capture_frame_order_errors": self.capture_frame_order_errors,
                "capture_duplicate_frames": self.capture_duplicate_frames,
                "vision": stats(self.vision_ms),
                "tracking": stats(self.tracking_ms),
                "observation": stats(self.observation_ms),
                "policy": stats(self.policy_ms),
                "safety_gate": stats(self.safety_gate_ms),
                "decision": stats(self.decision_ms),
                "control": stats(self.control_ms),
                "input": stats(self.input_ms),
                "total": stats(self.total_ms),
            },
            "observed_speed_cm_s": {
                "ball": stats(self.ball_speed_cm_s),
                "car": stats(self.car_speed_cm_s),
            },
            "runtime_reliability": {
                "decision_age_ms": stats(self.decision_age_ms),
                "frame_gap_ms": stats(self.frame_gap_ms),
                "stale_frames_dropped": self.stale_frames_dropped,
                "invalid_timestamp_frames": self.invalid_timestamp_frames,
                "out_of_order_frames": self.out_of_order_frames,
                "future_timestamp_frames": self.future_timestamp_frames,
                "decision_rejections": dict(self.decision_rejections),
                "tracking_rejections": dict(self.tracking_rejections),
                "capture_stall_releases": self.capture_stall_releases,
            },
            "extra": dict(self.extra),
        }


class _RunState:
    """Resources created by one ``run()``; cleaned up only by the runner thread."""

    def __init__(self) -> None:
        self.source: Any = None
        self.detector: Any = None
        self.tracker: Any = None
        self.capture_thread: threading.Thread | None = None
        self.capture_stop = threading.Event()


class _ReleaseIntent:
    steer = 0.0
    move_y = 0.0
    jump = False
    boost = False
    release_all = True


_RELEASE_INTENT = _ReleaseIntent()


class LiveMatchRunner:
    def __init__(
        self,
        checkpoint: Path,
        config: LiveMatchConfig | None = None,
        live_input: bool = False,
        greedy: bool = True,
        *,
        session: ControlSession | None = None,
        factories: RunnerFactories | None = None,
        orientation: FieldOrientation | None = None,
    ) -> None:
        self.config = config or LiveMatchConfig()
        self.live_input = bool(live_input)
        self.greedy = bool(greedy)
        rng = np.random.default_rng(0)
        self.checkpoint_path = Path(checkpoint)  # S6 (I-25): recorded as run
        self.policy, _optimiser, self.normaliser, self.meta = load_checkpoint(checkpoint, rng)
        # the heading estimate the checkpoint was trained with (GSB-HEADING-ESTIMATE.md)
        self.heading_mode, self.heading_mode_source = resolve_heading_mode(Path(checkpoint))
        self.velocity_mode, self.velocity_mode_source = resolve_velocity_mode(Path(checkpoint))
        # S6: the shape of the policy as loaded from the checkpoint (the
        # contract describes the model file, not a later replacement object)
        self._loaded_model_shape = SimpleNamespace(
            obs_dim=int(self.policy.obs_dim),
            action_dims=tuple(int(d) for d in self.policy.action_dims),
            hidden_sizes=tuple(int(h) for h in getattr(self.policy, "hidden_sizes", ())),
        )
        self._policy_rng = np.random.default_rng(0)
        self.observation_bridge = ObservationBridge(heading_mode=self.heading_mode,
                                                    velocity_mode=self.velocity_mode)
        # A Training V2 policy consumes the 52 screen-deliverable fields; the
        # V1 policy consumes the full 73.  The projection is the *same* code
        # the training environment uses, so the two cannot drift apart.
        self.obs_projection = (
            ObservationV3() if int(self.policy.obs_dim) in (OBS_V3_DIM, MEMORY_DIM) else None
        )
        # GSB-TRAINING-V5.md: a memory checkpoint gets the 116-value input,
        # built at every decision exactly as in training
        self._memory = MemoryFeatures() if int(self.policy.obs_dim) == MEMORY_DIM else None
        self._memory_last_t: float | None = None
        self.action_bridge = ActionBridge()
        self.metrics = LiveMatchMetrics()
        self._log_messages: list[str] = []
        # S1: shared, thread-safe control state.  Plain Python - no Win32 here.
        self.session = session if session is not None else ControlSession()
        self.factories = factories if factories is not None else RunnerFactories()
        self.controller: SafeController | None = None
        self.hwnd: int | None = None
        self._cleanup_lock = threading.Lock()
        self._cleanup_done = False
        self._capture_error: BaseException | None = None
        self._capture_traceback: str | None = None
        # S2: runtime reliability guard for this run (None = S1 behaviour)
        self._runtime: RuntimeGuardState | None = None
        # S4: the configured field orientation.  A valid orientation selects
        # the simulator role of the bridges (I-01); the gate then requires the
        # orientation to be CONFIRMED for this run (see live/orientation.py).
        self.orientation = orientation
        self._orientation_monitor: OrientationMonitor | None = None
        # S5: the strict live calibration of the current run (None = the
        # bridge's own SceneCalibration, used only where no real input can
        # be sent).
        self._strict_calibration: StrictSceneCalibration | None = None
        # S7: the result of the last safety-gate evaluation (for the panel)
        self._last_gate: tuple[bool, str] | None = None
        # S11: the detector has run its first (warm-up) inference
        self._detector_ready = False
        # display only (launcher "Bot" row): the keys the policy wants on the
        # latest decision, before any gate, and the latest hold-back reason
        self._intended_keys: tuple[str, ...] | None = None
        self._last_release_reason: str | None = None
        # ACTIVE / RECOVERY / SAFE HOLD (live/recovery.py); display and metrics
        self._control_state = CONTROL_SAFE_HOLD
        self._recovery_engaged = False  # a recovery move may hold A or D right now
        self._recovery_stats = RecoveryStats()
        # final mission: the operator's kickoff mark (runner clock time)
        self._kickoff_mark_t: float | None = None
        self._kickoff_lock = threading.Lock()
        self._kickoff_accepting = False  # True from the loop start: F9 counts from then on
        self._own_key_listener = None
        # the launcher's KICKOFF button (GUI thread) -> consumed by the loop like an F9 press
        self._kickoff_request: str | None = None
        self._kickoff_button = {"clicks": 0, "accepted": 0, "refused": 0}
        # the observation's field contract follows the run's field (explicit)
        self._field = str(getattr(self.config, "field", FIELD_LEGACY) or FIELD_LEGACY)
        bridge_field = FIELD_SCFIELD if self._field == FIELD_SCFIELD else ObservationBridge.FIELD_LEGACY
        self.observation_bridge = ObservationBridge(field=bridge_field, heading_mode=self.heading_mode,
                                                    velocity_mode=self.velocity_mode)
        self._scfield_calibration: ScFieldCalibration | None = None
        if orientation is not None and orientation.valid:
            self.observation_bridge = ObservationBridge(
                orientation.sim_role, field=bridge_field, heading_mode=self.heading_mode,
                velocity_mode=self.velocity_mode,
            )
            self.action_bridge = ActionBridge(orientation.sim_role)

    def mark_kickoff(self) -> bool:
        """Final mission: the operator marks the kickoff (F9, polled in the loop).
        Thread-safe; only the first mark of a run counts.  Sends nothing."""
        clock = getattr(getattr(self, "factories", None), "clock", None) or time.perf_counter
        with self._kickoff_lock:
            if self._kickoff_mark_t is not None:
                return False
            self._kickoff_mark_t = float(clock())
            return True

    def request_kickoff(self, source: str = "button") -> bool:
        """The operator's KICKOFF button (any thread): the same kickoff mark as an
        F9 press.  Accepted only while the run is waiting for the mark (the loop
        is running and nothing is marked yet); the loop marks it at its next
        iteration.  It only opens the existing kickoff-evidence window: the
        orientation is CONFIRMED only by the consecutive valid frames.  Sends nothing."""
        with self._kickoff_lock:
            self._kickoff_button["clicks"] += 1
            ok = (getattr(self, "_orientation_monitor", None) is not None
                  and bool(getattr(self, "_kickoff_accepting", False)) and self._kickoff_mark_t is None)
            if ok:
                self._kickoff_request = str(source)  # a second click before the loop takes it: the same request
                self._kickoff_button["accepted"] += 1
            else:
                self._kickoff_button["refused"] += 1
            return ok

    def _take_kickoff_request(self) -> bool:
        with self._kickoff_lock:
            request, self._kickoff_request = self._kickoff_request, None
        return request is not None

    def _policy_output_ok(self, actions: Any, logp: Any, value: Any) -> bool:
        """final: the action vector matches the loaded model's heads and every
        provided log-probability / value is finite."""
        dims = tuple(getattr(getattr(self, "_loaded_model_shape", None), "action_dims", ()) or ())
        try:
            row = np.asarray(actions)[0]
        except Exception:  # noqa: BLE001
            return False
        if dims and (row.shape != (len(dims),) or any(not 0 <= int(a) < d for a, d in zip(row, dims))):
            return False
        for extra in (logp, value):
            if extra is not None and not np.all(np.isfinite(np.asarray(extra, dtype=np.float64))):
                return False
        return True

    def status_snapshot(self) -> dict[str, Any]:
        """S7: the structured status the launcher panel shows (read-only).

        Built from the live objects of the current run: the session stage,
        counters, the last gate result, the S4 orientation monitor, the S5
        strict calibration, the S6 model contract and time features.
        """
        metrics = self.metrics
        totals = list(metrics.total_ms)[-30:]
        mean_ms = sum(totals) / len(totals) if totals else 0.0
        monitor = getattr(self, "_orientation_monitor", None)
        strict = getattr(self, "_strict_calibration", None)
        diagnostics = metrics.extra.get("last_diagnostics") or {}
        return {
            "stage": getattr(self.session, "stage", None),
            "frames": metrics.frames,
            "decisions": metrics.decisions,
            "control_applies": metrics.control_applies,
            "aborted": bool(metrics.aborted),
            "abort_reason": metrics.abort_reason,
            "loop_fps": (1000.0 / mean_ms) if mean_ms > 0 else None,
            "last_gate": getattr(self, "_last_gate", None),
            "detector_ready": bool(getattr(self, "_detector_ready", False)),
            "live_input": bool(getattr(self, "live_input", False)),
            "intended_keys": getattr(self, "_intended_keys", None),
            "last_release_reason": getattr(self, "_last_release_reason", None),
            "kickoff_marked": getattr(self, "_kickoff_mark_t", None) is not None,
            # the prompt shows exactly while an F9 press would be taken as the mark
            "awaiting_kickoff_mark": bool(
                monitor is not None and getattr(self, "_kickoff_accepting", False)
                and getattr(self, "_kickoff_mark_t", None) is None and str(monitor.state) == "CONFIGURED_UNVERIFIED"
                and monitor.reason in ("orientation_awaiting_kickoff_mark", "orientation_awaiting_kickoff_evidence")),
            "orientation": None if monitor is None else monitor.summary(),
            "calibration": None if strict is None else strict.summary(),
            "field": getattr(self, "_field", None),
            "kickoff_mark": metrics.extra.get("kickoff_mark"),
            "kickoff_button": dict(getattr(self, "_kickoff_button", {}) or {}),
            "auto_kickoff": (None if getattr(self, "_kickoff_detector", None) is None
                             else self._kickoff_detector.summary()),
            "control_state": getattr(self, "_control_state", None),
            "recovery": getattr(self, "_recovery_stats", None).summary() if getattr(self, "_recovery_stats", None) else None,
            "recovery_enabled": bool(getattr(self.config, "recovery_limits", None) is not None
                                     and not self.config.recovery_limits.problems()),
            "field_contract": metrics.extra.get("field_contract"),
            "processed_frames": (metrics.extra.get("processed_timing") or {}).get("frames", 0),
            "processed_fps": _fps_from_gaps((metrics.extra.get("processed_timing") or {}).get("frame_gap_ms")),
            "legacy_calibration_valid": diagnostics.get("calibration_valid"),
            "model_contract": metrics.extra.get("model_contract"),
            "time_features": metrics.extra.get("time_features"),
        }

    def _recovery_inputs(self) -> tuple[Any, Any]:
        """The calibration and orientation monitor RECOVERY reads (one seam)."""
        return self._scfield_calibration, self._orientation_monitor

    def _recovery_step(self, tracking: Any, packet: Any, packet_ts: float, packet_gap: Any, guard: Any,
                       controller: Any, hwnd: Any, clock: Any) -> str:
        """RECOVERY for one frame whose only failure is a ball prediction beyond the
        tracking limits.  Returns "moved" (a steer-only intent was applied),
        "hold" (RECOVERY, keys up), "safe_hold" (SAFE HOLD) or "abort"."""
        stats = self._recovery_stats
        limits = getattr(self.config, "recovery_limits", None)
        if limits is None or limits.problems():
            stats.note(CONTROL_SAFE_HOLD, "recovery_movement_not_validated")
            return "safe_hold"
        cal, monitor = self._recovery_inputs()
        index = int(packet.frame_index)
        verified = cal is not None and cal.valid_for(index)
        fresh = guard.freshness.check_decision(packet_ts, packet_gap, clock())[0] == Verdict.OK
        player_ok = guard.tracking.check_role(tracking, "player", packet_ts)[0]
        car = getattr(tracking, "player", None)
        ball = getattr(tracking, "ball", None)
        status = getattr(ball, "status", None)
        status = str(getattr(status, "value", status) or "").lower() if ball is not None else None
        car_x = car_bottom = ball_x = None
        try:
            if verified and player_ok and car is not None:
                car_x = cal.world_x_cm(float(car.center_px[0]))
                car_bottom = cal.to_cm(float(car.center_px[0]), float(car.bbox[3]))[1]
            if verified and ball is not None and status == "predicted":
                ball_x = cal.world_x_cm(float(ball.center_px[0]))
        except (RuntimeError, TypeError, ValueError):
            verified = False
        orientation = getattr(monitor, "orientation", None)
        ctx = RecoveryContext(
            frame_fresh=fresh, calibration_verified=verified,
            orientation_confirmed=bool(monitor is not None and monitor.confirmed),
            defended_sign=int(getattr(orientation, "defended_sign", 0) or 0),
            player_ok=bool(player_ok), car_x_cm=car_x, car_bottom_cm=car_bottom, ball_status=status,
            ball_age_frames=getattr(ball, "age_frames", None),
            ball_since_measured_s=(guard.tracking.since_measured("ball", getattr(ball, "track_id", None), packet_ts)
                                   if ball is not None else None),
            ball_x_cm=ball_x, cm_per_diameter=cal.cm_per_diameter if cal is not None else None,
            half_width_cm=float(cal.spec.half_width_cm) if cal is not None else 0.0,
            car_half_length_cm=CAR_HALF_LENGTH_CM)
        decision = recovery_decide(limits, ctx)
        stats.note(decision.state, decision.reason, decision)
        if decision.action != "move":
            return "hold" if decision.action == "hold" else "safe_hold"
        # the same final checks as the ACTIVE path, immediately before apply
        if guard.recorder.tripped or not guard.check_health():
            return "abort"
        if guard.freshness.check_decision(packet_ts, None, clock())[0] != Verdict.OK:
            stats.note(CONTROL_SAFE_HOLD, "frame_not_fresh_at_apply")
            return "safe_hold"
        if monitor is None or not monitor.confirmed or cal is None or not cal.valid_for(index):
            return "safe_hold"
        from live.bridge import _control_intent_class

        intent = _control_intent_class()(steer=float(decision.steer), move_y=0.0, jump=False, boost=False,
                                         release_all=False)
        self.observation_bridge.shadow.note_action((1, 0, 0, 0), packet_ts, False, False)
        self._control_state = CONTROL_RECOVERY  # the state of this frame, from the decision on
        result = controller.apply(intent)
        metrics = self.metrics
        if result == ApplyResult.REFUSED_NOT_FOREGROUND:
            metrics.aborted, metrics.abort_reason = True, "focus_lost"
            return "abort"
        if result in (ApplyResult.REFUSED_LOCKED, ApplyResult.REFUSED_ABANDONED):
            return "abort"
        if result in (ApplyResult.PARTIAL, ApplyResult.MISDELIVERY):
            metrics.aborted = True
            metrics.abort_reason = "control_partial_insert" if result == ApplyResult.PARTIAL else "possible_misdelivery"
            return "abort"
        self._control_state = CONTROL_RECOVERY
        self._recovery_engaged = True
        metrics.extra["recovery_moves"] = metrics.extra.get("recovery_moves", 0) + 1
        return "moved"

    def _record_processed_frame(self, packet: Any, tracking: Any, loop_start: float, capture_done: float,
                                vision_done: float, tracking_done: float, observation_start: float,
                                observation_done: float) -> None:
        """Stage timings of EVERY frame that reached the observation, whatever the
        gates decide (the old counters only counted applied frames, so a TEST RUN
        recorded none).  Numbers only; bounded; never read by the control path."""
        try:
            proc = self.metrics.extra.setdefault("processed_timing", {
                "frames": 0, "truncated": False, "frame_age_ms": [], "frame_gap_ms": [], "loop_ms": [],
                "capture_wait_ms": [], "vision_ms": [], "tracking_ms": [], "observation_ms": [],
                "ball_status": {}, "player_status": {}, "ball_predicted_age_frames": [],
                "player_predicted_age_frames": []})
            proc["frames"] += 1
            if len(proc["loop_ms"]) >= PROCESSED_TIMING_LIMIT:
                proc["truncated"] = True
                return
            ts = float(getattr(packet, "timestamp_s", float("nan")))
            last = getattr(self, "_processed_last_ts", None)
            if np.isfinite(ts):
                proc["frame_age_ms"].append(round((observation_done - ts) * 1000.0, 3))
                if last is not None and ts > last:
                    proc["frame_gap_ms"].append(round((ts - last) * 1000.0, 3))
                self._processed_last_ts = ts
            proc["loop_ms"].append(round((observation_done - loop_start) * 1000.0, 3))
            proc["capture_wait_ms"].append(round((capture_done - loop_start) * 1000.0, 3))
            proc["vision_ms"].append(round((vision_done - capture_done) * 1000.0, 3))
            proc["tracking_ms"].append(round((tracking_done - vision_done) * 1000.0, 3))
            proc["observation_ms"].append(round((observation_done - observation_start) * 1000.0, 3))
            for role in ("ball", "player"):
                snap = getattr(tracking, role, None)
                status = getattr(getattr(snap, "status", None), "value", getattr(snap, "status", None))
                status = str(status).lower() if status is not None else "none"
                proc[f"{role}_status"][status] = proc[f"{role}_status"].get(status, 0) + 1
                if status == "predicted" and isinstance(getattr(snap, "age_frames", None), int):
                    proc[f"{role}_predicted_age_frames"].append(int(snap.age_frames))
        except Exception:  # noqa: BLE001 - diagnostics never affect the run
            pass

    def _log(self, message: str) -> None:
        """Thread-safe log storage. Safe to call at any point, including during
        __init__ before other subsystems are ready."""
        try:
            self._log_messages.append(f"[{time.perf_counter():.3f}] {message}")
        except Exception:
            pass  # Never let logging crash the runner

    # ------------------------------------------------------------------
    def request_stop(self, reason: str = "user_stop"):
        """Stop the run and permanently lock out key-downs (any thread)."""
        return self.session.request_stop(reason)

    def release_all(self):
        """Compatibility alias for ``request_stop()``; sends no input itself."""
        return self.request_stop("user_stop")

    # ------------------------------------------------------------------
    def _release(self, reason: str, controller, hwnd: int | None = None, safety: bool = True) -> None:
        """Stop pressing keys for ``reason`` and count it.

        With a ``SafeController`` this is a normal Policy B control transition
        (key-ups only, only while BlueStacks is in front, refused once locked
        out).  Other controller objects (test doubles) are released through
        their own ``release_all()`` if they have one.
        """
        metrics = self.metrics
        self._last_release_reason = reason
        self._control_state = CONTROL_SAFE_HOLD
        self._recovery_engaged = False
        try:
            if isinstance(controller, SafeController):
                controller.apply(_RELEASE_INTENT)
            elif controller is not None and callable(getattr(controller, "release_all", None)):
                controller.release_all()
        except Exception as exc:  # noqa: BLE001
            metrics.abort_reason = f"release_error:{reason}:{type(exc).__name__}:{exc}"
        metrics.release_count += 1
        metrics.release_reasons[reason] = metrics.release_reasons.get(reason, 0) + 1
        if reason in {"capture_none", "vision_lost", "vision_error", "tracking_error", "identity_conflict", "match_ended"}:
            metrics.vision_loss_events += 1
        if safety:
            metrics.safety_release_count += 1

    # ------------------------------------------------------------------
    def _safety_gate(self, diagnostics: dict[str, Any]) -> tuple[bool, str]:
        """The pre-input safety gate.

        Returns ``(ok, reason)``.  When it is not ok the caller must not send
        a single key.

        With an orientation configured (every run that can send real input)
        this is ``_orientation_safety_gate`` (S4): a CONFIRMED orientation,
        the bridge in the configured simulator role and attack direction, own
        goal behind / opponent goal ahead along that direction, known and
        distinct teams, identified markers and a valid calibration.

        Without an orientation (simulator / fake / no-input runs only) the
        legacy checks below apply.  They are blue-only (audit I-02): own goal
        behind the car means ``own_goal_cos < 0`` and the opponent's goal
        ahead ``goal_cos > 0``, which a role-orange frame can never pass.

        1. the player identity: known and distinct teams,
        2. the attack direction must match the team (blue +X, orange -X),
        3. own goal behind the car / opponent goal ahead (blue-only signs),
        4. the calibration: identified markers and a valid calibration.
        """
        if getattr(self, "orientation", None) is not None or getattr(self, "_orientation_monitor", None) is not None:
            return self._orientation_safety_gate(diagnostics)
        attack = float(diagnostics.get("attack_dir", 0.0))
        own_cos = float(diagnostics.get("own_goal_cos", 0.0))
        goal_cos = float(diagnostics.get("goal_cos", 0.0))
        agent_team = str(diagnostics.get("agent_team", ""))
        opponent_team = str(diagnostics.get("opponent_team", ""))

        if agent_team not in ("blue", "orange") or opponent_team not in (
            "blue",
            "orange",
        ):
            return False, "unknown_player_team"
        if agent_team == opponent_team:
            return False, "player_and_opponent_share_a_team"
        # Attack direction must match the team: blue attacks +X, orange -X.
        expected_attack = 1.0 if agent_team == "blue" else -1.0
        if attack * expected_attack <= 0.0:
            return False, "attack_direction_not_match_team"
        # Own goal should be behind the car (opposite of attack direction),
        # the opponent goal ahead (in attack direction); inside a goal area
        # the check of that goal uses its back plane (GSB-GOAL-ENTRY-STOP).
        # Blue-only signs (I-02): the goal-area exemption is only for blue.
        side = car_goal_area_side(diagnostics, self._gate_geometry(), -1, "blue") if agent_team == "blue" else 0
        direction_reason = goal_direction_check(own_cos, goal_cos, 1.0, side)
        if direction_reason:
            return False, direction_reason
        # goal_cos * attack_dir > 0 (not while inside the opponent's goal area,
        # side +1 for blue, already checked against its back plane above).
        if side != 1 and goal_cos * attack <= 0.0:
            return False, "opponent_goal_not_in_attack_direction"
        if not diagnostics.get("ref_identity_ok", False):
            return False, "calibration_markers_unidentified"
        if not diagnostics.get("calibration_valid", False):
            return False, "calibration_invalid"
        return True, ""

    def _gate_geometry(self) -> dict[str, Any] | None:
        """The bridge's field geometry for the goal-area test of the gate
        (GSB-GOAL-ENTRY-STOP): ``half_width_cm``, ``goal_back_cm`` and
        ``goal_centres`` - the same values the observation's goal vectors use.
        None (strict goal-centre check) when the bridge has none."""
        geometry = getattr(getattr(self, "observation_bridge", None), "_geometry", None)
        return geometry if isinstance(geometry, dict) else None

    def _orientation_safety_gate(self, diagnostics: dict[str, Any]) -> tuple[bool, str]:
        """S4: the gate when an orientation is configured for the run.

        1. the orientation is CONFIRMED for this run, the bridge plays the
           configured simulator role and attack direction, and the own goal
           is behind / the opponent's goal ahead of the car along that
           direction (``live.orientation.gate_orientation``, fails closed);
        2. the player identity: known, distinct teams;
        3. the calibration: identified markers and a valid calibration.
        """
        ok, reason = gate_orientation(getattr(self, "_orientation_monitor", None), diagnostics,
                                      self._gate_geometry())
        if not ok:
            return False, reason
        agent_team = str(diagnostics.get("agent_team", ""))
        opponent_team = str(diagnostics.get("opponent_team", ""))
        if agent_team not in ("blue", "orange") or opponent_team not in ("blue", "orange"):
            return False, "unknown_player_team"
        if agent_team == opponent_team:
            return False, "player_and_opponent_share_a_team"
        if not diagnostics.get("ref_identity_ok", False):
            return False, "calibration_markers_unidentified"
        if not diagnostics.get("calibration_valid", False):
            return False, "calibration_invalid"
        return True, ""

    # ------------------------------------------------------------------
    def run(self, stop_event: threading.Event | None = None) -> LiveMatchMetrics:
        """Run the live loop.  Every exit goes through ``_cleanup_once``.

        Unexpected exceptions are recorded (type, message, stage, traceback)
        and the *same* exception object is re-raised after cleanup, with any
        cleanup errors attached as notes.  A capture-thread failure is raised
        as ``CaptureFailedError`` with the original exception as its cause.
        """
        session = self.session
        session.runner_started(threading.current_thread())
        state = _RunState()
        pending_exc: BaseException | None = None
        cleanup_errors: list[str] = []
        try:
            self._run_body(state, stop_event)
        except BaseException as exc:  # noqa: BLE001 - recorded and re-raised
            pending_exc = exc
            self._record_exception(exc)
        finally:
            try:
                cleanup_errors = self._cleanup_once(state)
            finally:
                self._kickoff_accepting = False
                listener = getattr(self, "_own_key_listener", None)
                if listener is not None:  # passive observer: holds no key
                    listener.stop()
                session.runner_finished()
        if pending_exc is not None:
            for error in cleanup_errors:
                try:
                    pending_exc.add_note(f"GSB cleanup error: {error}")
                except Exception:  # noqa: BLE001
                    pass
            raise pending_exc
        if self._capture_error is not None:
            raise CaptureFailedError(
                f"capture thread failed: {type(self._capture_error).__name__}: {self._capture_error}"
            ) from self._capture_error
        return self.metrics

    # ------------------------------------------------------------------
    def _record_exception(self, exc: BaseException) -> None:
        metrics = self.metrics
        metrics.aborted = True
        metrics.abort_reason = f"exception:{type(exc).__name__}:{exc}"
        metrics.extra["exception"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "stage": str(self.session.stage),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        }

    def _record_capture_failure(self) -> None:
        metrics = self.metrics
        exc = self._capture_error
        metrics.aborted = True
        metrics.abort_reason = (
            f"capture_failed:{type(exc).__name__}:{exc}" if exc is not None else "capture_failed"
        )
        metrics.extra["capture_exception"] = {
            "type": type(exc).__name__ if exc is not None else None,
            "message": str(exc) if exc is not None else None,
            "traceback": self._capture_traceback,
        }
        self.session.request_stop("capture_failed")

    # ------------------------------------------------------------------
    def _cleanup_once(self, state: _RunState) -> list[str]:
        """The single serialized cleanup path: keys first, then resources.

        Key safety (Policy B) may run from here only; resources are released
        only by the runner thread.  Never raises: errors are collected.
        """
        with self._cleanup_lock:
            if self._cleanup_done:
                return []
            self._cleanup_done = True
        errors: list[str] = []
        metrics = self.metrics
        session = self.session
        monitor = getattr(self, "_orientation_monitor", None)
        if monitor is not None:  # S4
            metrics.extra["orientation"] = monitor.summary()
        strict_calibration = getattr(self, "_strict_calibration", None)
        if strict_calibration is not None:  # S5
            metrics.extra["calibration_strict"] = strict_calibration.summary()
        # S2: the watchdog is stopped and joined first, so it never overlaps
        # the S1 key safety below.  It holds no resources and sends no input.
        guard = getattr(self, "_runtime", None)
        if guard is not None:
            session.set_stage("cleanup:watchdog")
            try:
                summary = guard.shutdown(join_timeout=2.0)
                metrics.extra["runtime_guard"] = summary
                if not summary.get("watchdog_stopped", True):
                    errors.append("watchdog thread did not stop within 2 s")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"watchdog_shutdown: {type(exc).__name__}: {exc}")
        session.set_stage("cleanup:keys")
        try:
            session.request_stop(session.stop_reason or "runner_cleanup")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"request_stop: {type(exc).__name__}: {exc}")
        try:
            result = session.key_safety(wait_s=2.0, origin="runner_finally")
            metrics.extra["key_safety"] = result.to_dict()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"key_safety: {type(exc).__name__}: {exc}")
        try:
            status = session.status()
            metrics.extra["control_status"] = {
                key: status[key]
                for key in ("owned_keys", "alert", "lockout", "abandoned", "stop_reason", "report_path")
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"status: {type(exc).__name__}: {exc}")
        session.set_stage("cleanup:resources")
        join_timeout = False
        try:
            state.capture_stop.set()
            thread = state.capture_thread
            if thread is not None:
                thread.join(timeout=2.0)
                if thread.is_alive():
                    join_timeout = True
                    metrics.extra["capture_thread_join_timeout"] = True
                    errors.append("capture thread did not stop within 2 s; capture source left open")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"capture_join: {type(exc).__name__}: {exc}")
        if state.source is not None and not join_timeout:
            try:
                state.source.close()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"source.close: {type(exc).__name__}: {exc}")
        state.detector = None
        state.tracker = None
        if errors:
            metrics.extra["cleanup_errors"] = list(errors)
        session.set_stage("finished")
        return errors

    # ------------------------------------------------------------------
    def _run_body(self, state: _RunState, stop_event: threading.Event | None) -> None:
        cfg = self.config
        metrics = self.metrics
        session = self.session
        factories = self.factories
        clock = factories.clock or time.perf_counter

        def stop_requested() -> bool:
            if stop_event is not None and stop_event.is_set() and not session.stop_event.is_set():
                session.request_stop("stop_requested")
            return session.stop_event.is_set()

        def setup_stopped() -> None:
            metrics.aborted = True
            metrics.abort_reason = "stop_requested"
            if guard is not None and guard.recorder.reason:  # S2: a tripped watchdog names the fault
                metrics.abort_reason = guard.recorder.reason

        # -- S2: runtime reliability guard ----------------------------------
        # No limit has an operational default.  Without an approved, complete
        # set of limits a run that could send real input is refused (fail
        # closed); a run that cannot send real input keeps S1 behaviour.
        guard: RuntimeGuardState | None = None
        limits = getattr(cfg, "runtime_limits", None)
        if limits is None:
            if self.live_input and factories.backend is None:
                metrics.aborted = True
                metrics.abort_reason = "runtime_limits_not_approved"
                metrics.extra["runtime_limits_missing"] = RuntimeLimits().missing()
                session.request_stop("runtime_limits_not_approved")
                return
        else:
            problems = limits.problems() if isinstance(limits, RuntimeLimits) else ["not_a_RuntimeLimits"]
            if problems:
                metrics.aborted = True
                metrics.abort_reason = "runtime_limits_invalid"
                metrics.extra["runtime_limits_problems"] = problems
                session.request_stop("runtime_limits_invalid")
                return
            if factories.source is None and factories.clock not in (None, time.perf_counter):
                # The real capture source stamps frames with time.perf_counter.
                metrics.aborted = True
                metrics.abort_reason = "clock_contract_violation"
                session.request_stop("clock_contract_violation")
                return
            guard = RuntimeGuardState(session, limits, clock, log=self._log)
            self._runtime = guard

        # -- S4: field orientation ------------------------------------------
        # A run that could send real input needs a valid orientation that the
        # operator confirmed for this run and approved kickoff-evidence
        # settings; otherwise it is refused before anything is opened.
        orientation = getattr(self, "orientation", None)
        evidence = getattr(cfg, "orientation_evidence", None)
        if self.live_input and factories.backend is None:
            refusal = None
            if orientation is None:
                refusal = "orientation_not_configured"
            elif not orientation.valid:
                refusal = "orientation_invalid"
                metrics.extra["orientation_problems"] = orientation.problems()
            elif not orientation.operator_confirmed:
                refusal = "orientation_not_confirmed_by_operator"
            elif evidence is None or evidence.problems():
                refusal = "orientation_evidence_not_approved"
            if refusal is not None:
                metrics.aborted = True
                metrics.abort_reason = refusal
                session.request_stop(refusal)
                return
        if orientation is not None:
            self._orientation_monitor = OrientationMonitor(orientation, evidence)

        # -- S5: strict calibration -----------------------------------------
        # With approved limits the runner's bridge uses StrictSceneCalibration
        # (no estimated scale is ever valid).  A run that could send real input
        # without them is refused before anything is opened.
        cal_limits = getattr(cfg, "calibration_limits", None)
        strict_cal: StrictSceneCalibration | None = None
        real_input_run = self.live_input and factories.backend is None
        if self._field == FIELD_SCFIELD:
            # S.C. Field: the dolly calibration replaces the ref1->ref2 span.
            # Real input needs APPROVED parameters; a TEST RUN may rehearse
            # the proposal (clearly labelled; nothing is ever sent).
            params = getattr(cfg, "scfield_calibration", None)
            approved = params is not None and bool(getattr(cfg, "values_approved", False))
            if params is None and not real_input_run:
                params = getattr(cfg, "scfield_calibration_proposal", None)
            scal = ScFieldCalibration(params if isinstance(params, ScFieldCalibrationParams) else None,
                                      approved=approved)
            metrics.extra["scfield_calibration"] = {
                "params": None if scal.params is None else scal.params.to_dict(),
                "approved": scal.approved, "problems": list(scal.config_problems)}
            arenas, arenas_source = checkpoint_training_arenas(self.checkpoint_path)
            trained = arenas is not None and FIELD_SCFIELD in arenas
            metrics.extra["field_contract"] = {
                "field": FIELD_SCFIELD, "checkpoint_training_arenas": arenas, "source": arenas_source,
                "trained_for_field": trained,
                "operator_accepted_untrained_field": bool(getattr(cfg, "accept_untrained_field", False))}
            refusal = None
            if real_input_run:
                if not getattr(cfg, "values_approved", False):
                    refusal = "values_not_approved"
                elif not scal.approved:
                    refusal = "scfield_calibration_not_approved"
                elif not trained and not getattr(cfg, "accept_untrained_field", False):
                    refusal = "checkpoint_not_trained_for_field_not_acknowledged"
            if refusal is not None:
                metrics.aborted = True
                metrics.abort_reason = refusal
                session.request_stop(refusal)
                return
            self.observation_bridge.calibration = scal
            self._scfield_calibration = scal
            strict_cal = scal
        elif cal_limits is not None:
            if not isinstance(cal_limits, CalibrationLimits):
                cal_problems = ["not_a_CalibrationLimits"]
            else:
                if cal_limits.ref_timeout_s is None:
                    cal_limits = dataclasses.replace(cal_limits, ref_timeout_s=float(cfg.calibration_ref_timeout_s))
                cal_problems = cal_limits.problems()
            if cal_problems:
                metrics.aborted = True
                metrics.abort_reason = "calibration_limits_invalid"
                metrics.extra["calibration_limits_problems"] = cal_problems
                session.request_stop("calibration_limits_invalid")
                return
            strict_cal = StrictSceneCalibration(cal_limits)
            self.observation_bridge.calibration = strict_cal
        elif self.live_input and factories.backend is None:
            metrics.aborted = True
            metrics.abort_reason = "calibration_limits_not_approved"
            metrics.extra["calibration_limits_problems"] = CalibrationLimits().problems()
            session.request_stop("calibration_limits_not_approved")
            return
        self._strict_calibration = strict_cal

        # -- S6: the model input contract and the time-feature horizon -------
        real_input = self.live_input and factories.backend is None
        contract, contract_problems = check_model_contract(
            self._loaded_model_shape, self.checkpoint_path,
            expected_sha256=getattr(cfg, "expected_checkpoint_sha256", None),
            require_live_contract=real_input,
        )
        metrics.extra["model_contract"] = contract
        if contract_problems:
            metrics.aborted = True
            metrics.abort_reason = "model_contract_violation"
            session.request_stop("model_contract_violation")
            return
        horizon_s, horizon_source, horizon_problems = resolve_observation_horizon(
            self.checkpoint_path, getattr(cfg, "observation_horizon_s", None)
        )
        if horizon_problems or (horizon_s is None and real_input):
            metrics.aborted = True
            metrics.abort_reason = "observation_horizon_invalid" if horizon_problems else "observation_horizon_unknown"
            metrics.extra["observation_horizon_problems"] = horizon_problems
            session.request_stop(metrics.abort_reason)
            return
        if horizon_s is not None:
            obs_max_steps = int(round(horizon_s * BRIDGE_STEPS_PER_SECOND))
        else:  # no horizon known and no real input possible: unchanged behaviour
            obs_max_steps = int(cfg.duration_s * 30)
        metrics.extra["heading_estimate"] = {"mode": self.heading_mode, "source": self.heading_mode_source,
                                             "velocity_mode": self.velocity_mode,
                                             "velocity_source": self.velocity_mode_source}
        metrics.extra["time_features"] = {
            "horizon_s": horizon_s,
            "horizon_source": horizon_source,
            "max_steps": obs_max_steps,
            "policy": TIME_FEATURE_POLICY if horizon_s is not None else "legacy: run duration (no real input)",
        }

        if real_input_run and self._field != FIELD_SCFIELD:
            # The ref1->ref2 span calibration is proven wrong for S.C. Field
            # (docs/handoff/GSB-RUNTIME-CALIBRATION-DESIGN.md): real input
            # only runs on a field with a verified geometry.
            metrics.aborted = True
            metrics.abort_reason = "field_not_verified_for_live_control"
            session.request_stop("field_not_verified_for_live_control")
            return

        session.set_stage("setup:imports")
        PrintWindowSource = factories.source
        if PrintWindowSource is None:
            from bsc.capture import PrintWindowSource
        YoloDetector = factories.detector
        if YoloDetector is None:
            from bsc.vision import YoloDetector
        ExistingTrackerAdapter = factories.tracker
        if ExistingTrackerAdapter is None:
            from bsc.tracking import ExistingTrackerAdapter
        load_keymap = factories.keymap
        if load_keymap is None:
            from bsc.controller import load_keymap
        f10_pressed = factories.f10_pressed
        if f10_pressed is None:
            from bsc.winfocus import f10_pressed
        kickoff_pressed = factories.kickoff_pressed or f9_pressed
        foreground_info_fn = factories.foreground_info or foreground_info
        operator_keys = factories.operator_keys
        if (operator_keys is None and factories.f10_pressed is None and factories.kickoff_pressed is None
                and factories.keyboard_listener):
            # the real keyboard without a launcher: a passive listener for this run
            operator_keys = OperatorKeyEvents()
            self._own_key_listener = LowLevelKeyboardListener(operator_keys)
            self._own_key_listener.start()
        key_cursor = operator_keys.seq if operator_keys is not None else 0  # events from this run on
        tracker_core = factories.tracker_core_path
        yolo_weights = factories.yolo_weights
        if factories.tracker is None or factories.detector is None:
            from bsc.config import TRACKER_CORE, YOLO_WEIGHTS

            tracker_core = tracker_core or TRACKER_CORE
            yolo_weights = yolo_weights or YOLO_WEIGHTS
        backend_factory = factories.backend or Win32InputBackend

        if stop_requested():
            setup_stopped()
            return

        # -- capture (opened once) --------------------------------------
        session.set_stage("setup:capture")
        source = PrintWindowSource()
        state.source = source
        source.open()
        hwnd = int(source.viewport.window.hwnd)
        self.hwnd = hwnd
        if stop_requested():
            setup_stopped()
            return

        # -- input: never force the foreground; abort instead -------------
        session.set_stage("setup:input")
        backend = backend_factory()
        if getattr(cfg, "await_foreground", False) and backend.foreground() != hwnd:
            session.set_stage("setup:await_foreground")
            self._log("[RUNNER] Waiting for BlueStacks to be in front (click its window; nothing is sent)...")
            while backend.foreground() != hwnd:
                if stop_requested():
                    setup_stopped()
                    return
                if f10_pressed():
                    metrics.f10_stop = True
                    metrics.aborted = True
                    metrics.abort_reason = "f10_stop_while_waiting_for_bluestacks"
                    session.request_stop("f10_stop")
                    return
                time.sleep(FOREGROUND_POLL_S)
            self._log("[RUNNER] BlueStacks is in front")
            session.set_stage("setup:input")
        if backend.foreground() != hwnd:
            metrics.aborted = True
            metrics.abort_reason = "bluestacks_not_foreground"
            session.request_stop("bluestacks_not_foreground")
            return
        try:
            controller = SafeController(session, backend, hwnd, load_keymap(), live_input=self.live_input)
        except UnsafeKeymapError as exc:
            metrics.aborted = True
            metrics.abort_reason = f"unsafe_keymap:{exc}"
            session.request_stop("unsafe_keymap")
            return
        except KeyAlreadyDownError as exc:
            metrics.aborted = True
            metrics.abort_reason = f"mapped_key_already_down:{exc}"
            session.request_stop("mapped_key_already_down")
            return
        session.attach_controller(controller)
        self.controller = controller
        if guard is not None:
            # S2: the watchdog (W-A only) starts once the controller exists.
            try:
                guard.start_watchdog(
                    factories.watchdog,
                    lambda: {
                        "stopping": session.stop_event.is_set() or state.capture_stop.is_set(),
                        "capture_failed": self._capture_error is not None,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - fail closed
                metrics.aborted = True
                metrics.abort_reason = f"watchdog_start_failed:{type(exc).__name__}:{exc}"
                session.request_stop("watchdog_start_failed")
                return
        if stop_requested():
            setup_stopped()
            return
        if f10_pressed():
            metrics.f10_stop = True
            metrics.aborted = True
            metrics.abort_reason = "f10_already_down"
            session.request_stop("f10_already_down")
            return

        # -- vision and tracking (created once) ---------------------------
        session.set_stage("setup:detector")
        if guard is not None:  # S2 heartbeat
            guard.stage("setup:detector")
        self._log("[RUNNER] Creating YOLO detector (this may take time on first load)...")
        detector = YoloDetector(device=0)
        state.detector = detector
        self._log("[RUNNER] YOLO detector loaded")
        if stop_requested():
            setup_stopped()
            return

        # -- S11: detector warm-up (a SETUP stage, before the timed loop) ----
        # One inference on one real frame; the result is discarded.  No
        # tracker, policy or controller call happens here, and the watchdog
        # monitors this as a setup stage (progress always; a stall fault only
        # with an approved setup_stage_limit_s - none is set by default).
        warmup = getattr(cfg, "detector_warmup", None)
        if warmup is None:
            warmup = factories.detector is None  # the real YOLO detector
        if not warmup:
            self._detector_ready = True
            metrics.extra["detector_warmup"] = {"done": False, "reason": "disabled (injected detector or config)"}
        else:
            session.set_stage("setup:warmup")
            if guard is not None:  # S2 heartbeat (setup stage)
                guard.stage("setup:warmup")
            self._log("[RUNNER] Warming up the detector (first inference)...")
            warm_started = clock()
            try:
                warm_packet = source.read()
            except Exception as exc:  # noqa: BLE001 - fail closed, reported
                warm_packet = None
                metrics.extra["detector_warmup_error"] = f"{type(exc).__name__}: {exc}"
            if stop_requested():
                setup_stopped()
                return
            if warm_packet is None:
                metrics.aborted = True
                metrics.abort_reason = "detector_warmup_no_frame"
                session.request_stop("detector_warmup_no_frame")
                return
            try:
                detector.infer(warm_packet)
            except Exception as exc:  # noqa: BLE001 - fail closed, reported
                metrics.aborted = True
                metrics.abort_reason = f"detector_warmup_failed:{type(exc).__name__}"
                metrics.extra["detector_warmup_error"] = f"{type(exc).__name__}: {exc}"
                session.request_stop("detector_warmup_failed")
                return
            warm_ms = (clock() - warm_started) * 1000.0
            metrics.extra["detector_warmup"] = {
                "done": True,
                "ms": round(warm_ms, 1),
                "frame_index": getattr(warm_packet, "frame_index", None),
            }
            self._detector_ready = True
            self._log(f"[RUNNER] Detector warm-up done ({warm_ms:.0f} ms)")
            if stop_requested():
                setup_stopped()
                return
        session.set_stage("setup:tracker")
        if guard is not None:  # S2 heartbeat
            guard.stage("setup:tracker")
        tracker = ExistingTrackerAdapter(
            width=source.viewport.width,
            height=source.viewport.height,
            tracker_core_path=tracker_core,
        )
        state.tracker = tracker
        if stop_requested():
            setup_stopped()
            return
        metrics.extra.update(
            {
                "source": getattr(source, "name", type(source).__name__),
                "window_hwnd": hwnd,
                "viewport": list(getattr(source.viewport, "global_rect", ()) or ()),
                "yolo_weights": str(yolo_weights),
                "tracker_core": str(tracker_core),
                "checkpoint": str(self.checkpoint_path),  # S6 (I-25)
                "checkpoint_sha256": contract.get("checkpoint_sha256"),
                "media_files_written": False,
                "obs_dim": int(self._loaded_model_shape.obs_dim),  # S6 (I-25): the policy's input
                "observation_built_dim": OBS_V2_DIM,
                "live_input": self.live_input,
                "greedy": self.greedy,
                "control": "live.safe_control.SafeController (Policy B)",
                "keymap": dict(controller.key_names),
            }
        )

        # -- S2: bounded per-frame metric storage ---------------------------
        if guard is not None:
            window = int(guard.limits.metrics_window)
            for name in _BOUNDED_METRIC_FIELDS:
                setattr(metrics, name, collections.deque(getattr(metrics, name), maxlen=window))
            heartbeats = guard.heartbeats

        # -- capture thread -----------------------------------------------
        # one slot: the loop always gets the NEWEST frame (the producer replaces an
        # unread one).  With two slots it took the older of two (~32 ms p50 extra
        # frame age; GSB-VISION-LATENCY-BENCHMARK.md).
        frames: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        capture_failed = threading.Event()
        capture_read_times: dict[int, float] = {}

        capture_exit: dict = {"reason": None, "reads": 0}  # diagnostics: why the worker ended
        self._capture_exit = capture_exit

        def capture_loop() -> None:
            capture_exit["reason"] = "running"
            try:
                while not state.capture_stop.is_set() and not session.stop_event.is_set():
                    read_started = clock()
                    if guard is not None:  # S2 capture heartbeat
                        heartbeats.capture_read_started_t = read_started
                    packet = source.read()
                    read_ms = (clock() - read_started) * 1000.0
                    if guard is not None:
                        heartbeats.capture_read_started_t = None
                        if packet is not None:
                            heartbeats.capture_last_frame_t = clock()
                    if packet is None:
                        raise CaptureFailedError("the capture source returned no frame")
                    capture_exit["reads"] += 1
                    if state.capture_stop.is_set() or session.stop_event.is_set():
                        capture_exit["reason"] = "stop_requested"
                        return
                    capture_read_times[int(packet.frame_index)] = read_ms
                    try:
                        frames.put_nowait(packet)
                    except queue.Full:
                        metrics.capture_dropped_frames += 1
                        try:
                            frames.get_nowait()
                            frames.put_nowait(packet)
                        except (queue.Empty, queue.Full):  # pragma: no cover
                            pass
                capture_exit["reason"] = "stop_requested"
            except BaseException as exc:  # noqa: BLE001 - propagated to the runner
                capture_exit["reason"] = f"error:{type(exc).__name__}"
                self._capture_error = exc
                self._capture_traceback = traceback.format_exc()
                capture_failed.set()
            finally:
                if capture_exit["reason"] == "running":  # no path above: never expected
                    capture_exit["reason"] = "ended_unexpectedly"

        if cfg.pipeline_capture:
            capture_thread = threading.Thread(target=capture_loop, name="gsb-capture", daemon=True)
            state.capture_thread = capture_thread
            capture_thread.start()
            # Incident 2026-12-06 19:04 (capture_thread_died during setup): the
            # thread used to be handed to the watchdog BEFORE start(), with the
            # loop already marked started, so a watchdog tick in between saw a
            # not-yet-started thread as "not alive".  Publish it only after
            # start() has returned (the thread is running from then on).
            if guard is not None:
                heartbeats.capture_thread = capture_thread
        if guard is not None:
            heartbeats.loop_started_t = clock()  # capture silence is measured from here

        def next_packet():
            if cfg.pipeline_capture:
                deadline = clock() + 2.0
                if guard is not None:
                    # S2: with approved limits, stop waiting after capture_stall_s
                    # (the loop then releases keys and escalates at capture_dead_s).
                    deadline = clock() + float(guard.limits.capture_stall_s)
                while True:
                    if capture_failed.is_set() or stop_requested():
                        return None
                    if guard is not None and guard.recorder.tripped:
                        return None
                    try:
                        return frames.get(timeout=0.05)
                    except queue.Empty:
                        if clock() >= deadline:
                            return None
            try:
                if guard is not None:  # S2 capture heartbeat (synchronous mode)
                    heartbeats.capture_read_started_t = clock()
                packet = source.read()
                if guard is not None:
                    heartbeats.capture_read_started_t = None
                    if packet is not None:
                        heartbeats.capture_last_frame_t = clock()
            except Exception as exc:  # noqa: BLE001
                self._capture_error = exc
                self._capture_traceback = traceback.format_exc()
                capture_failed.set()
                return None
            if packet is None:
                self._capture_error = CaptureFailedError("the capture source returned no frame")
                capture_failed.set()
            return packet

        def runtime_abort() -> None:
            """S2: a critical runtime fault ends the run (latch already set)."""
            metrics.aborted = True
            metrics.abort_reason = guard.recorder.reason or "runtime_fault"
            thread = state.capture_thread
            metrics.extra["capture_thread"] = {
                "pipelined": bool(cfg.pipeline_capture), "started": bool(thread is not None and thread.ident),
                "alive": bool(thread is not None and thread.is_alive()), "exit_reason": capture_exit["reason"],
                "frames_read": capture_exit["reads"], "capture_failed": capture_failed.is_set(),
                "capture_error": None if self._capture_error is None else repr(self._capture_error),
                "capture_traceback": self._capture_traceback}

        def tracking_loss_sustained() -> bool:
            """S2: True once ball/player have been unusable for sustained_loss_s."""
            if guard is None:
                return False
            if guard.loss_streak.fail(clock(), float(guard.limits.sustained_loss_s)):
                metrics.aborted = True
                metrics.abort_reason = "vision_lost_sustained"
                session.request_stop("vision_lost_sustained")
                return True
            return False

        packet_ts = 0.0
        packet_gap: float | None = None

        # -- the loop -------------------------------------------------------
        session.set_stage("loop")
        # calibration evidence (TEST RUN only, numbers only): the exact inputs
        # the strict S5 calibration receives per frame, for an offline replay
        # (evaluation/calibration_evidence_recovery.py --runs).  Never read by
        # the control path; never recorded when live input is possible.
        cal_inputs: list | None = None
        # fix A: the screen-fixed false-ball filter (one per run; resets on a
        # viewport change).  Its counters are kept in metrics.extra.
        ball_filter = ScreenFixedBallFilter()
        self._ball_filter = ball_filter
        metrics.extra["ball_filter"] = ball_filter.summary()
        if not self.live_input:
            cal_inputs = metrics.extra.setdefault("calibration_inputs", {
                "schema": SCHEMA_V3, "columns": list(COLUMNS_V3), "detection_fields": list(DETECTION_FIELDS),
                "rows": [], "truncated": False})["rows"]
        had_ball_track = False  # TEST RUN record: "lost" = a track ended this frame
        f9_was_down = bool(self._orientation_monitor is not None and kickoff_pressed())
        live_trace = metrics.extra.setdefault("live_trace", {
            "schema": "gsb.live_trace.v1", "columns": list(LIVE_TRACE_COLUMNS), "rows": [], "truncated": False,
            "decision_hz": float(getattr(cfg, "decision_hz", 0.0) or 0.0),
            # the policy's raw input per row (same order as "rows"), for the
            # sim-vs-live observation comparison (GSB-HEADING-ESTIMATE.md)
            "obs_rows": []})
        # numbers only: whether / when the operator's F9 kickoff mark reached the loop
        kickoff_diag = metrics.extra.setdefault("kickoff_mark", {
            "monitor": self._orientation_monitor is not None, "f9_down_at_loop_start": f9_was_down,
            "f9_presses_seen": 0, "marked_at_loop_s": None, "loop_started": True})
        # F9 incident: the keyboard-event path (shared with the launcher).  Presses
        # during setup are counted and reported, never used as the mark.
        f9_events = PressTracker(VK_F9)
        f10_events = PressTracker(VK_F10)
        f10_event_pending = False
        other_keys: dict[str, int] = {}
        if operator_keys is not None:
            early, key_cursor = operator_keys.events_after(key_cursor)
            for e in early:
                f9_events.feed(e)
                f10_event_pending = f10_events.feed(e) or f10_event_pending
        kickoff_diag.update({
            "f9_presses_before_prompt": f9_events.presses, "f9_key_state_presses": 0, "f9_event_presses": 0,
            "f9_presses_after_mark": 0, "received_via": None, "other_special_keys": other_keys,
            "kickoff_button_presses": 0,
            "listener": operator_keys.status() if operator_keys is not None else {"listener": "not_used"}})
        started = clock()
        focus_pause = bool(getattr(cfg, "pause_on_focus_loss", False)) and isinstance(controller, SafeController)
        if focus_pause:
            controller.pause_on_focus_loss = True
        focus_paused_since: float | None = None
        self._kickoff_accepting = True
        # automatic kickoff mark: S.C. Field with a kickoff-evidence monitor only
        # (its cm limits follow an approved per-axis scale; unchanged without one)
        self._kickoff_detector = (KickoffDetector(kickoff_limits_for(self._scfield_calibration))
                                  if (getattr(cfg, "auto_kickoff", False)
                                  and self._scfield_calibration is not None
                                  and self._orientation_monitor is not None) else None)
        kickoff_diag["auto_kickoff_enabled"] = self._kickoff_detector is not None
        ready_streak = 0
        control_enabled = False
        last_signature: tuple | None = None
        jump_held = False
        boost_held = False
        last_decision = 0.0
        self._lost_streak = 0
        decision_period = 0.0 if cfg.decision_hz <= 0 else 1.0 / cfg.decision_hz
        pending_action = np.zeros(6, dtype=np.int64)

        while True:
            loop_start = clock()
            session.set_stage("loop")
            if guard is not None:  # S2 heartbeat
                guard.stage("loop")
            if guard is not None:
                # S2: a tripped latch or an unhealthy watchdog ends the run.
                if guard.recorder.tripped or not guard.check_health():
                    runtime_abort()
                    break
            if stop_requested():
                self._release("stop_requested", controller, hwnd)
                break
            f9_event_press = False
            if operator_keys is not None:
                # F9 incident: every F9 / F10 key event since the last iteration
                # (a tap shorter than one iteration is not lost; nothing is consumed)
                evs, key_cursor = operator_keys.events_after(key_cursor)
                for e in evs:
                    f10_event_pending = f10_events.feed(e) or f10_event_pending
                    if f9_events.feed(e):
                        f9_event_press = True
                    elif (e.down and not e.injected and e.vk not in (VK_F9, VK_F10)
                          and self._kickoff_mark_t is None):
                        name = vk_name(e.vk)
                        other_keys[name] = other_keys.get(name, 0) + 1
            button_press = self._take_kickoff_request()  # the launcher's KICKOFF button
            if self._orientation_monitor is not None and self._kickoff_mark_t is None:
                # final mission: the operator's kickoff mark = the KICKOFF button, or
                # (optional) an F9 press edge (a key already held at the loop start
                # does not count)
                f9_now = bool(kickoff_pressed())
                f9_poll_press = f9_now and not f9_was_down
                if f9_poll_press:
                    kickoff_diag["f9_key_state_presses"] += 1
                if f9_event_press:
                    kickoff_diag["f9_event_presses"] += 1
                if f9_poll_press or f9_event_press:
                    kickoff_diag["f9_presses_seen"] += 1
                if button_press:
                    kickoff_diag["kickoff_button_presses"] += 1
                if (button_press or f9_poll_press or f9_event_press) and self.mark_kickoff():
                    kickoff_diag["marked_at_loop_s"] = round(clock() - started, 3)
                    kickoff_diag["received_via"] = ("button" if button_press else
                                                    "keyboard_event" if f9_event_press else "key_state")
                    self._log(f"[KICKOFF] {kickoff_diag['received_via']}: kickoff marked; "
                              "the orientation evidence window is open")
                f9_was_down = f9_now
            elif f9_event_press and self._kickoff_mark_t is not None:
                kickoff_diag["f9_presses_after_mark"] += 1
            if f10_event_pending or f10_pressed():
                metrics.extra["f10_via"] = "keyboard_event" if f10_event_pending else "key_state"
                metrics.f10_stop = True
                session.request_stop("f10")
                self._release("f10", controller, hwnd)
                break
            if capture_failed.is_set():
                self._record_capture_failure()
                break
            if cfg.duration_s > 0 and (clock() - started) >= cfg.duration_s:
                break
            if cfg.max_frames and metrics.frames >= cfg.max_frames:
                break
            if not controller.focus_ok():
                if focus_pause:
                    if focus_paused_since is None:
                        focus_paused_since = clock()
                        pauses = metrics.extra.setdefault("focus_pauses", {"count": 0, "total_s": 0.0, "to": []})
                        pauses["count"] += 1
                        if len(pauses["to"]) < 20:
                            pauses["to"].append(foreground_info_fn())  # process name + window class only
                        self._last_release_reason = "focus_lost_paused"
                        self._control_state = CONTROL_SAFE_HOLD
                        metrics.release_reasons["focus_lost_paused"] = (
                            metrics.release_reasons.get("focus_lost_paused", 0) + 1)
                    control_enabled = False
                    ready_streak = 0
                    session.set_stage("focus_pause")
                    if guard is not None:
                        guard.stage("focus_pause")
                    next_packet()   # keep the capture alive; the frame is not used
                    time.sleep(FOREGROUND_POLL_S)
                    continue
                metrics.extra["focus_lost_to"] = foreground_info_fn()  # process name + window class only
                metrics.aborted = True
                metrics.abort_reason = "focus_lost"
                session.request_stop("focus_lost")
                break
            if focus_paused_since is not None:
                # BlueStacks is back in front: release what is still held
                # (Policy B key-ups), then gather a fresh ready streak
                pauses = metrics.extra["focus_pauses"]
                pauses["total_s"] = round(pauses["total_s"] + (clock() - focus_paused_since), 3)
                focus_paused_since = None
                self._release("focus_regained", controller, hwnd)

            session.set_stage("capture")
            if guard is not None:  # S2 heartbeat
                guard.stage("capture")
            packet = next_packet()
            if packet is None:
                if capture_failed.is_set():
                    self._record_capture_failure()
                    break
                if stop_requested():
                    continue
                if guard is not None:
                    if guard.recorder.tripped:
                        runtime_abort()
                        break
                    # S2: capture stall escalation.
                    last = heartbeats.capture_last_frame_t or heartbeats.loop_started_t
                    silence = clock() - last
                    if silence > float(guard.limits.capture_dead_s):
                        guard.critical("capture_dead", f"no_frame_s={silence:.3f}")
                        runtime_abort()
                        break
                    if not guard.capture_stall_active:
                        guard.capture_stall_active = True
                        metrics.capture_stall_releases += 1
                self._release("capture_none", controller, hwnd)
                ready_streak = 0
                control_enabled = False
                continue
            capture_done = clock()

            kickoff_monitor = self._orientation_monitor
            if kickoff_monitor is not None:
                # S11 + final mission: the window opens at the operator's
                # kickoff mark; every dequeued frame opens a kickoff-evidence
                # frame; a frame without eligible evidence breaks the
                # consecutive run; the window never reopens.
                mark = self._kickoff_mark_t
                if mark is not None and kickoff_monitor.kickoff_mark_s is None:
                    kickoff_monitor.mark_kickoff(mark)
                kickoff_monitor.begin_frame(capture_done)
                if kickoff_monitor.expired and getattr(cfg, "kickoff_retry_after_expiry", False):
                    # no evidence in this window: keys up, wait for the next kickoff
                    self._release("orientation_kickoff_window_expired", controller, hwnd)
                    if kickoff_monitor.rearm_after_expiry():
                        with self._kickoff_lock:
                            self._kickoff_mark_t = None
                        kickoff_diag["expired_windows"] = kickoff_diag.get("expired_windows", 0) + 1
                        self._log("[KICKOFF] the kickoff window closed without enough evidence; waiting for "
                                  "the next kickoff")
                if kickoff_monitor.expired:
                    self._release("orientation_kickoff_window_expired", controller, hwnd)
                    metrics.aborted = True
                    metrics.abort_reason = "orientation_kickoff_window_expired"
                    session.request_stop("orientation_kickoff_window_expired")
                    break

            if guard is not None:
                # S2: frame timestamp validation and age when dequeued.
                guard.capture_stall_active = False
                verdict, age_s, gap_s = guard.freshness.check_packet(packet, clock())
                if gap_s is not None:
                    metrics.frame_gap_ms.append(gap_s * 1000.0)
                if verdict != Verdict.OK:
                    if verdict == Verdict.STALE:
                        metrics.stale_frames_dropped += 1
                    elif verdict == Verdict.INVALID_TIMESTAMP:
                        metrics.invalid_timestamp_frames += 1
                    elif verdict == Verdict.OUT_OF_ORDER:
                        metrics.out_of_order_frames += 1
                    elif verdict == Verdict.FUTURE:
                        metrics.future_timestamp_frames += 1
                    self._release(f"frame_{verdict}", controller, hwnd)
                    ready_streak = 0
                    control_enabled = False
                    if guard.freshness.dequeue_streak.fail(clock(), float(guard.limits.freshness_escalation_s)):
                        guard.critical("stale_frames_sustained", f"last_verdict={verdict}")
                        runtime_abort()
                        break
                    continue
                guard.freshness.dequeue_streak.clear()
                packet_ts = float(packet.timestamp_s)
                packet_gap = gap_s

            session.set_stage("vision")
            if guard is not None:  # S2 heartbeat
                guard.stage("vision")
            try:
                vision = detector.infer(packet)
            except Exception as exc:
                metrics.frame_errors += 1
                metrics.extra["last_frame_error"] = f"vision: {exc!r}"
                raise
            # fix A: a "ball" that stays fixed on SCREEN while the camera pans
            # (proven with ref1) is not the ball; it is removed here, before
            # the tracker, the HUD, the calibration and the observation.
            # TEST RUN record v3 only: the detector's own objects BEFORE the
            # filter (a reference, read-only; the decisions below are unchanged)
            raw_objects = (list(getattr(vision, "objects", ()) or ())
                           if (cal_inputs is not None or self._scfield_calibration is not None) else None)
            vision = ball_filter.filter_vision(vision)
            if stop_requested():
                self._release("stop_requested", controller, hwnd)
                break
            vision_done = clock()

            session.set_stage("tracking")
            if guard is not None:  # S2 heartbeat
                guard.stage("tracking")
            try:
                tracking = tracker.update(vision)
            except Exception as exc:
                metrics.frame_errors += 1
                metrics.extra["last_frame_error"] = f"tracking: {exc!r}"
                raise
            raw_ball = getattr(tracking, "ball", None)  # the tracker's real status (record v2)
            suppressed_before = ball_filter.suppressed_tracked
            tracking = ball_filter.filter_tracking(tracking)  # fix A: no coasting false ball
            ball_suppressed = ball_filter.suppressed_tracked != suppressed_before
            if (ball_filter.rejected_total, ball_filter.suppressed_tracked, ball_filter.static_total) != (
                    metrics.extra["ball_filter"]["rejected_detections"],
                    metrics.extra["ball_filter"]["tracked_ball_suppressed"],
                    metrics.extra["ball_filter"]["static_ambiguous_detections"]):
                metrics.extra["ball_filter"] = ball_filter.summary()
            if stop_requested():
                self._release("stop_requested", controller, hwnd)
                break
            tracking_done = clock()

            # the v3 detection rows of this frame (numbers only): the S.C. Field
            # calibration consumes exactly the format its evidence was measured on
            frame_records = None
            if raw_objects is not None:
                frame_records = detection_records(objects=raw_objects, filter_status=ball_filter.last_filter_status,
                                                  ball=raw_ball, player=getattr(tracking, "player", None),
                                                  opponent=getattr(tracking, "opponent", None))
            if cal_inputs is not None:
                if len(cal_inputs) < CAL_INPUT_RECORD_LIMIT:
                    rec_hud = hud_from_objects(vision.objects)
                    rec_ts = float(getattr(packet, "timestamp_s", float("nan")))
                    cal_inputs.append([
                        int(packet.frame_index), round(rec_ts, 6) if np.isfinite(rec_ts) else None,
                        int(source.viewport.width), int(source.viewport.height),
                        _box_list(rec_hud.ref1_boxes[0]) if len(rec_hud.ref1_boxes) == 1 else None,
                        _box_list(rec_hud.ref2_boxes[0]) if len(rec_hud.ref2_boxes) == 1 else None,
                        len(rec_hud.ref_boxes),
                        _box_list(tracking.player.bbox) if tracking.player and tracking.player.bbox else None,
                        _box_list(tracking.ball.bbox) if tracking.ball and tracking.ball.bbox else None,
                    ] + ball_track_columns(
                        raw_ball=raw_ball, suppressed=ball_suppressed,
                        ball_objects=[o for o in vision.objects if getattr(o, "class_name", "") == "ball"],
                        filter_status=ball_filter.last_filter_status, had_track_before=had_ball_track)
                      + [frame_records if frame_records is not None else []])
                else:
                    metrics.extra["calibration_inputs"]["truncated"] = True
            had_ball_track = raw_ball is not None
            if strict_cal is not None:
                # S5 (I-09): the calibration is reassessed on EVERY frame,
                # tagged with this frame's index, timestamp and viewport,
                # before any vision-loss / ready-streak early exit.
                cal_hud = hud_from_objects(vision.objects)
                frame_ts = packet_ts if guard is not None else float(getattr(packet, "timestamp_s", float("nan")))
                strict_cal.begin_frame(
                    frame_index=int(packet.frame_index),
                    timestamp_s=frame_ts,
                    viewport=(int(source.viewport.width), int(source.viewport.height)),
                )
                if self._scfield_calibration is not None:
                    floor_prof = row_profiles(getattr(packet, "frame_bgr", None))
                    strict_cal.update(detections=frame_records,
                                      floor_edge_px=floor_edge_row(floor_prof) if floor_prof else None)
                else:
                    strict_cal.update(
                        ball_bbox=tracking.ball.bbox if tracking.ball else None,
                        car_bbox=tracking.player.bbox if tracking.player else None,
                        ref1_box=cal_hud.ref1_boxes[0] if len(cal_hud.ref1_boxes) == 1 else None,
                        ref2_box=cal_hud.ref2_boxes[0] if len(cal_hud.ref2_boxes) == 1 else None,
                        ref_boxes=list(cal_hud.ref_boxes),
                        goal_boxes=cal_hud.goal_boxes,
                    )
                if strict_cal.reset_this_frame:  # I-10: the viewport changed
                    if control_enabled:
                        self._release("calibration_reset", controller, hwnd)
                    control_enabled = False
                    ready_streak = 0
                if strict_cal.failed:  # I-08: no genuine reference in time
                    self._release("calibration_failed", controller, hwnd)
                    metrics.aborted = True
                    metrics.abort_reason = f"calibration_failed:{strict_cal.failure_reason}"
                    session.request_stop("calibration_failed")
                    break
            if getattr(cfg, "floor_probe", False) and self._scfield_calibration is not None:
                probe = metrics.extra.setdefault("floor_probe", {
                    "schema": "gsb.floor_probe.v1",
                    "columns": ["frame", "t_s", "state", "ground_px", "ground_source", "zoom_px",
                                "u_r1", "v_r1", "viewport_h", "grass", "luma"],
                    "rows": [], "truncated": False})
                if len(probe["rows"]) < LIVE_TRACE_LIMIT:
                    try:
                        prof = floor_prof if self._scfield_calibration is not None else None
                        sc = self._scfield_calibration
                        t = getattr(sc, "_t", {}) or {}
                        cal_state = str(sc.state)
                        probe["rows"].append([
                            int(packet.frame_index), round(float(clock() - started), 3), cal_state,
                            None if t.get("ground") is None else round(float(t["ground"]), 2),
                            t.get("ground_source"),
                            None if t.get("d") is None else round(float(t["d"]), 3),
                            None if t.get("u_r1") is None else round(float(t["u_r1"]), 1),
                            None, int(source.viewport.height),
                            prof["grass"] if prof else None, prof["luma"] if prof else None,
                        ])
                    except Exception as exc:  # noqa: BLE001 - diagnostics only
                        metrics.extra["floor_probe_error"] = repr(exc)
                else:
                    probe["truncated"] = True
            if self._scfield_calibration is not None and self._orientation_monitor is not None:
                # S.C. Field kickoff evidence needs HORIZONTAL positions only:
                # the field-x of both cars from this frame's horizontal
                # calibration (a vertical reference is often missing at the
                # kickoff).  Control still needs the full VERIFIED state.
                scal = self._scfield_calibration
                evidence = {"calibration_valid": scal.horizontal_valid_for(int(packet.frame_index)),
                            "car_cm": None, "opponent_cm": None}
                if evidence["calibration_valid"]:
                    for key, snap in (("car_cm", getattr(tracking, "player", None)),
                                      ("opponent_cm", getattr(tracking, "opponent", None))):
                        centre = getattr(snap, "center_px", None) if snap is not None and getattr(
                            snap, "present", False) else None
                        if centre is not None:
                            try:
                                evidence[key] = (scal.world_x_cm(float(centre[0])), 0.0)
                            except RuntimeError:
                                evidence[key] = None
                self._orientation_monitor.observe(evidence)
                ko_detector = self._kickoff_detector  # (not `detector`: that is the YOLO detector)
                if ko_detector is not None and self._kickoff_mark_t is None:
                    # automatic kickoff mark from MEASURED positions only (ball and
                    # player car), horizontal calibration of this frame
                    ball_x = player_x = None
                    if evidence["calibration_valid"]:
                        for name, snap in (("ball", getattr(tracking, "ball", None)),
                                           ("player", getattr(tracking, "player", None))):
                            status = getattr(getattr(snap, "status", None), "value", getattr(snap, "status", None))
                            centre = getattr(snap, "center_px", None) if snap is not None else None
                            if status == "measured" and centre is not None:
                                try:
                                    x = scal.world_x_cm(float(centre[0]))
                                except RuntimeError:
                                    x = None
                                if name == "ball":
                                    ball_x = x
                                else:
                                    player_x = x
                    if ko_detector.update(capture_done, horizontal_valid=bool(evidence["calibration_valid"]),
                                       ball_x=ball_x, player_x=player_x) and self.mark_kickoff():
                        kickoff_diag["marked_at_loop_s"] = round(clock() - started, 3)
                        kickoff_diag["received_via"] = "auto"
                        self._log("[KICKOFF] auto: kickoff configuration detected; the orientation evidence "
                                  "window is open")
                if self._orientation_monitor.contradicted:
                    self._release("orientation_contradicted", controller, hwnd)
                    metrics.aborted = True
                    metrics.abort_reason = "orientation_contradicted"
                    session.request_stop("orientation_contradicted")
                    break

            ball_ok = tracking.ball is not None and tracking.ball.present
            player_ok = tracking.player is not None and tracking.player.present
            if not (ball_ok and player_ok):
                metrics.vision_loss_frames += 1
                self._lost_streak += 1
                if control_enabled:
                    self._release("vision_lost", controller, hwnd)
                    control_enabled = False
                    ready_streak = 0
                else:
                    ready_streak = 0
                # Temporary vision loss is not match completion.  Release keys,
                # keep capturing, retry tracking/calibration, and resume only
                # when the unchanged safety gate accepts a valid observation.
                if tracking_loss_sustained():  # S2
                    break
                continue
            self._lost_streak = 0
            if tracking.player_opponent_same:
                metrics.vision_loss_frames += 1
                self._release("identity_conflict", controller, hwnd)
                control_enabled = False
                ready_streak = 0
                continue
            if guard is not None:
                # S2: predicted / unconfirmed tracks beyond the approved limits
                # take the existing vision-loss path.
                track_ok, track_reason = guard.tracking.check(tracking, packet_ts)
                if not track_ok:
                    metrics.tracking_rejections[track_reason] = (
                        metrics.tracking_rejections.get(track_reason, 0) + 1
                    )
                    metrics.vision_loss_frames += 1
                    outcome = "safe_hold"
                    if track_reason in RECOVERABLE_BALL_REASONS:
                        # RECOVERY: only the ball is unreliable; everything else
                        # must be independently valid (live/recovery.py decide)
                        outcome = self._recovery_step(tracking, packet, packet_ts, packet_gap, guard,
                                                      controller, hwnd, clock)
                    if outcome == "abort":
                        break
                    if outcome == "moved":
                        control_enabled = True  # recovery keys may be down: every later path releases
                        jump_held = boost_held = False
                    elif control_enabled:
                        self._release("vision_lost", controller, hwnd)
                        control_enabled = False
                    if outcome == "hold":
                        self._control_state = CONTROL_RECOVERY
                    ready_streak = 0
                    guard.freshness.decision_streak.clear()
                    # the loss timer keeps running in RECOVERY: SAFE HOLD and the
                    # end of the run follow sustained_loss_s exactly as before
                    if tracking_loss_sustained():
                        break  # the cleanup path releases every key (key safety first)
                    continue
                guard.loss_streak.clear()
                if self._recovery_engaged:
                    # good frames again: recovery keys up NOW, then the normal
                    # re-entry streak (required_ready_streak) before ACTIVE
                    self._release("recovery_ended", controller, hwnd)
                    control_enabled = False
                    ready_streak = 0

            ready_streak += 1
            if ready_streak < cfg.required_ready_streak:
                continue

            observation_start = clock()
            session.set_stage("hud")
            if guard is not None:  # S2 heartbeat
                guard.stage("hud")
            hud = hud_from_objects(vision.objects)
            session.set_stage("observation")
            if guard is not None:  # S2 heartbeat
                guard.stage("observation")
            ball_px = tracking.ball.center_px if tracking.ball else None
            car_px = tracking.player.center_px if tracking.player else None
            opp_px = tracking.opponent.center_px if tracking.opponent else None
            car_bbox = tracking.player.bbox if tracking.player else None
            now_s = time.perf_counter()
            elapsed_s = now_s - started
            if guard is not None:
                # S2: observation timing on the capture timeline.  The frame
                # timestamp is validated (finite, strictly increasing, not in
                # the future), so velocity deltas are positive; the bridge
                # already zeroes deltas <= 1 ms or > 0.5 s.  Elapsed time keeps
                # its meaning (time since the loop started), clamped at 0.
                now_s = packet_ts
                elapsed_s = max(0.0, now_s - started)
            elif factories.source is None:
                # S6 (I-22): the real capture source stamps every frame with
                # perf_counter after the read; use that capture time (the same
                # timeline as ``started``) instead of the processing time.
                capture_ts = float(getattr(packet, "timestamp_s", float("nan")))
                if np.isfinite(capture_ts):
                    now_s = capture_ts
                    elapsed_s = max(0.0, now_s - started)
            if horizon_s:
                # one training episode per horizon: the shadow's cumulative
                # counters restart with the wrapped time features, as they do
                # at every training reset (GSB-HEADING-ESTIMATE.md part 4)
                epoch = int(elapsed_s // horizon_s)
                if epoch != getattr(self, "_shadow_epoch", 0):
                    self._shadow_epoch = epoch
                    self.observation_bridge.shadow.reset()
            observation, diagnostics = self.observation_bridge.build(
                ball_px=ball_px,
                car_px=car_px,
                opponent_px=opp_px,
                ball_bbox=tracking.ball.bbox if tracking.ball else None,
                car_bbox=car_bbox,
                hud=hud,
                now_s=now_s,
                frame_height=source.viewport.height,
                # time features wrap at the training horizon (TIME_FEATURE_POLICY)
                elapsed_s=(elapsed_s % horizon_s) if horizon_s else elapsed_s,
                max_steps=obs_max_steps,  # S6 (I-21): never the run duration
            )
            if not np.all(np.isfinite(observation)):
                metrics.invalid_observation_frames += 1
                self._release("invalid_observation", controller, hwnd)
                control_enabled = False
                ready_streak = 0
                continue

            if self.obs_projection is not None:
                # The Training V2 policy only sees the fields the screen can
                # deliver; the 21 unavailable ones are dropped, never faked.
                observation = self.obs_projection.project(observation)
            observation_done = clock()
            self._record_processed_frame(packet, tracking, loop_start, capture_done, vision_done,
                                         tracking_done, observation_start, observation_done)

            if strict_cal is not None and not strict_cal.valid_for(int(packet.frame_index)):
                # S5: only a calibration VERIFIED for this very frame passes;
                # anything else is released here, before the policy runs.
                cal_state = strict_cal.assessment.state
                rejections = metrics.extra.setdefault("calibration_rejections", {})
                rejections[cal_state] = rejections.get(cal_state, 0) + 1
                self._release(f"calibration_{cal_state.lower()}", controller, hwnd)
                control_enabled = False
                ready_streak = 0
                continue

            orientation_monitor = self._orientation_monitor
            if orientation_monitor is not None:
                # S4: kickoff evidence; a contradiction is final for the run.
                orientation_monitor.observe(diagnostics)
                if orientation_monitor.contradicted:
                    self._release("orientation_contradicted", controller, hwnd)
                    metrics.aborted = True
                    metrics.abort_reason = "orientation_contradicted"
                    session.request_stop("orientation_contradicted")
                    break

            # -- the calibration gate -------------------------------------
            calibration = diagnostics.get("calibration", {})
            scale_source = calibration.get("scale_source", "none")
            if scale_source == "ref1_ref2_span":
                metrics.ref_scale_frames += 1
                if metrics.first_ref_scale_at_s is None:  # final: record the FIRST time only
                    metrics.first_ref_scale_at_s = now_s - started
            if cfg.require_valid_calibration and not diagnostics.get(
                "calibration_valid", False
            ):
                metrics.invalid_calibration_frames += 1
                self._release("calibration_invalid", controller, hwnd)
                control_enabled = False
                ready_streak = 0
                continue

            # -- the safety gate -------------------------------------------
            gate_start = clock()
            gate_ok, gate_reason = self._safety_gate(diagnostics)
            self._last_gate = (bool(gate_ok), str(gate_reason))  # S7: published status
            gate_done = clock()
            if not gate_ok:
                metrics.safety_gate_failures += 1
                metrics.safety_gate_reasons[gate_reason] = (
                    metrics.safety_gate_reasons.get(gate_reason, 0) + 1
                )
                self._release(f"gate:{gate_reason}", controller, hwnd)
                control_enabled = False
                ready_streak = 0
                continue

            session.set_stage("policy")
            if guard is not None:  # S2 heartbeat
                guard.stage("policy")
            policy_started = clock()
            if decision_period <= 0 or (now_s - last_decision) >= decision_period:
                try:
                    policy_input = observation
                    if self._memory is not None:
                        # a long gap (a gate, a pause) starts the memory afresh
                        if self._memory_last_t is None or now_s - self._memory_last_t > MEMORY_MAX_GAP_S:
                            self._memory.reset()
                        policy_input = self._memory.build(observation)
                    batch = self.normaliser.normalise(policy_input[None, :])
                    actions, _logp, _ent, _value = self.policy.act(
                        batch, self._policy_rng, greedy=self.greedy
                    )
                except Exception as exc:
                    metrics.frame_errors += 1
                    metrics.extra["last_frame_error"] = f"policy: {exc!r}"
                    raise
                if not self._policy_output_ok(actions, _logp, _value):
                    # final: a non-finite policy output (NaN/Inf logits) would
                    # make argmax pick action 0 silently; an out-of-range
                    # action has no defined control - never apply either.
                    metrics.extra["policy_output_invalid"] = metrics.extra.get("policy_output_invalid", 0) + 1
                    self._release("policy_output_invalid", controller, hwnd)
                    control_enabled = False
                    ready_streak = 0
                    continue
                pending_action = actions[0]
                if self._memory is not None:
                    self._memory.commit(observation, actions[0])
                    self._memory_last_t = now_s
                last_decision = now_s
                metrics.decisions += 1
            policy_done = clock()

            if guard is not None:
                # S2: decision-point freshness, checked before the intent is
                # built so that a rejected frame leaves no trace in the shadow
                # mechanics.  A rejected frame's intent is never applied.
                if guard.recorder.tripped or not guard.check_health():
                    runtime_abort()
                    break
                decision_verdict, _decision_age = guard.freshness.check_decision(
                    packet_ts, packet_gap, clock()
                )
                if decision_verdict != Verdict.OK:
                    metrics.decision_rejections[decision_verdict] = (
                        metrics.decision_rejections.get(decision_verdict, 0) + 1
                    )
                    self._release(f"decision_{decision_verdict}", controller, hwnd)
                    control_enabled = False
                    ready_streak = 0
                    if guard.freshness.decision_streak.fail(
                        clock(), float(guard.limits.freshness_escalation_s)
                    ):
                        guard.critical("stale_decisions_sustained", f"last_verdict={decision_verdict}")
                        runtime_abort()
                        break
                    continue
                guard.freshness.decision_streak.clear()

            session.set_stage("action")
            if guard is not None:  # S2 heartbeat
                guard.stage("action")
            action = tuple(int(v) for v in pending_action)
            try:
                intent, action_diag = self.action_bridge.to_intent(
                    action,
                    diagnostics["heading_rad"],
                    jump_held,
                    boost_held,
                )
                # The training contract (envs/screen_env.py _v3_control) notes
                # each action with its OWN jump/boost as "held", so the shadow
                # never counts a jump: jumps_used / rejected_jumps / dodge_timer
                # are 0 throughout training.  Live mirrors it exactly
                # (GSB-HEADING-ESTIMATE.md part 4); counting real presses put
                # these fields 9-15 sim standard deviations out of range.
                self.observation_bridge.shadow.note_action(
                    action, now_s, bool(action[1]), bool(action[2])
                )
            except Exception as exc:
                metrics.frame_errors += 1
                metrics.extra["last_frame_error"] = f"action: {exc!r}"
                raise
            if action[1] and not jump_held:
                metrics.jump_presses += 1
            if action[1]:
                metrics.jump_held_frames += 1
            if action[2]:
                metrics.boost_frames += 1
            for axis in range(len(action)):
                counts = metrics.action_histogram.setdefault(axis, [])
                while len(counts) <= int(action[axis]):
                    counts.append(0)
                counts[int(action[axis])] += 1
            jump_held = bool(action[1])
            boost_held = bool(action[2])
            if action_diag["unsupported_dims"]:
                metrics.unsupported_action_frames += 1
            if action_diag["flip_degraded"]:
                metrics.degraded_flips += 1

            if isinstance(controller, SafeController):
                try:  # display only: what the policy wants, before the gates
                    self._intended_keys = tuple(VK_NAMES.get(vk, str(vk)) for vk in
                                                sorted(controller.desired_vks(intent), key=controller._down_order))
                except Exception:  # noqa: BLE001 - never affects control
                    self._intended_keys = None
            # per-frame numeric trace (numbers only, no images): what the policy
            # saw in world cm, what it decided and which keys it wanted
            if len(live_trace["rows"]) < LIVE_TRACE_LIMIT:
                def _xy(key: str) -> tuple:
                    v = diagnostics.get(key)
                    return (round(float(v[0]), 1), round(float(v[1]), 1)) if v else (None, None)
                bx, by = _xy("ball_cm")
                cx, cy = _xy("car_cm")
                ox, oy = _xy("opponent_cm")
                heading = diagnostics.get("heading_rad")
                live_trace["rows"].append([
                    round(now_s - started, 3), int(packet.frame_index), bx, by, cx, cy, ox, oy,
                    None if heading is None else round(float(heading), 3),
                    *[int(v) for v in action[:4]], int(last_decision == now_s),
                    "+".join(self._intended_keys or ()),
                ])
                try:
                    live_trace.setdefault("obs_rows", []).append(
                        [round(float(v), 4) for v in np.asarray(observation, dtype=float).reshape(-1)])
                except Exception:  # noqa: BLE001 - diagnostics only
                    live_trace.setdefault("obs_rows", []).append(None)
            else:
                live_trace["truncated"] = True
            signature = (
                round(float(intent.steer), 3),
                round(float(intent.move_y), 3),
                bool(intent.jump),
                bool(intent.boost),
            )
            if signature != last_signature:
                metrics.control_changes += 1
                last_signature = signature

            session.set_stage("control")
            if guard is not None:  # S2 heartbeat
                guard.stage("control")
            if guard is not None:
                # S2: final check immediately before controller.apply(): the
                # permanent latch, watchdog health and the frame's age.
                if guard.recorder.tripped or not guard.check_health():
                    runtime_abort()
                    break
                final_verdict, _final_age = guard.freshness.check_decision(packet_ts, None, clock())
                if final_verdict != Verdict.OK:
                    metrics.decision_rejections[final_verdict] = (
                        metrics.decision_rejections.get(final_verdict, 0) + 1
                    )
                    self._release(f"decision_{final_verdict}", controller, hwnd)
                    control_enabled = False
                    ready_streak = 0
                    continue
            if self._orientation_monitor is not None and not self._orientation_monitor.confirmed:
                # S4: no intent is applied unless the orientation is CONFIRMED.
                self._release("orientation_not_confirmed", controller, hwnd)
                control_enabled = False
                ready_streak = 0
                continue
            if strict_cal is not None and not strict_cal.valid_for(int(packet.frame_index)):
                # S5: final check - the calibration of THIS frame is VERIFIED.
                self._release("calibration_not_verified", controller, hwnd)
                control_enabled = False
                ready_streak = 0
                continue
            control_start = clock()
            self._control_state = CONTROL_ACTIVE  # every gate passed: the state of this frame
            result = controller.apply(intent)
            control_done = clock()
            if result == ApplyResult.REFUSED_NOT_FOREGROUND and focus_pause:
                control_enabled = False
                ready_streak = 0
                continue
            if result == ApplyResult.REFUSED_NOT_FOREGROUND:
                metrics.extra["focus_lost_to"] = foreground_info_fn()  # process name + window class only
                metrics.aborted = True
                metrics.abort_reason = "focus_lost"
                break
            if result in (ApplyResult.REFUSED_LOCKED, ApplyResult.REFUSED_ABANDONED):
                break
            if result == ApplyResult.PARTIAL:
                metrics.aborted = True
                metrics.abort_reason = "control_partial_insert"
                break
            if result == ApplyResult.MISDELIVERY:
                metrics.aborted = True
                metrics.abort_reason = "possible_misdelivery"
                break
            control_enabled = True
            metrics.control_applies += 1
            self._control_state = CONTROL_ACTIVE
            self._recovery_stats.note(CONTROL_ACTIVE)
            self._last_release_reason = None  # display only: control passed every gate

            total_done = clock()
            metrics.frames += 1
            metrics.capture_ms.append((capture_done - loop_start) * 1000.0)
            metrics.capture_wait_ms.append((capture_done - loop_start) * 1000.0)
            packet_timestamp = float(getattr(packet, "timestamp_s", capture_done))
            metrics.capture_queue_age_ms.append((capture_done - packet_timestamp) * 1000.0)
            metrics.capture_read_ms.append(capture_read_times.get(int(packet.frame_index), 0.0))
            if guard is not None:
                # S2: the frame's age when its decision was sent, and bounded
                # read-time bookkeeping (dropped frames' entries removed too).
                metrics.decision_age_ms.append((control_start - packet_ts) * 1000.0)
                consumed = int(packet.frame_index)
                for key in [k for k in list(capture_read_times) if k <= consumed]:
                    capture_read_times.pop(key, None)
            metrics.vision_ms.append((vision_done - capture_done) * 1000.0)
            metrics.tracking_ms.append((tracking_done - vision_done) * 1000.0)
            metrics.observation_ms.append((observation_done - observation_start) * 1000.0)
            metrics.safety_gate_ms.append((gate_done - gate_start) * 1000.0)
            metrics.policy_ms.append((policy_done - policy_started) * 1000.0)
            metrics.decision_ms.append((control_start - tracking_done) * 1000.0)
            metrics.control_ms.append((control_done - control_start) * 1000.0)
            metrics.input_ms.append((control_done - control_start) * 1000.0)
            metrics.total_ms.append((total_done - loop_start) * 1000.0)
            metrics.ball_speed_cm_s.append(diagnostics["ball_speed_cm_s"])
            metrics.car_speed_cm_s.append(diagnostics["car_speed_cm_s"])
            # NOTE: the local name must not be "source" - that is the capture
            # object of this method (a bug that was caught by the preflight
            # before the first V2 live match).
            scale_source_name = diagnostics["calibration"].get("scale_source", "none")
            metrics.calibration_sources[scale_source_name] = (
                metrics.calibration_sources.get(scale_source_name, 0) + 1
            )
            metrics.extra["last_diagnostics"] = diagnostics

        # S2: a run that ended through another stop check after a critical
        # runtime fault still reports the fault as its abort reason.
        if guard is not None and guard.recorder.tripped and not metrics.abort_reason:
            runtime_abort()


VK_F9 = 0x78
CAL_INPUT_RECORD_LIMIT = 36000  # TEST RUN calibration-input rows kept (memory bound, not a limit)
#: per-control-frame numeric trace of live runs (memory bound: 20 min at 30 fps)
LIVE_TRACE_LIMIT = 36000
MEMORY_MAX_GAP_S = 0.35  # a decision more than this after the previous one starts the memory afresh
LIVE_TRACE_COLUMNS = ("t_s", "frame", "ball_x_cm", "ball_y_cm", "car_x_cm", "car_y_cm", "opp_x_cm", "opp_y_cm",
                      "heading_rad", "a_drive", "a_jump", "a_boost", "a_dodge", "new_decision", "keys")


def _fps_from_gaps(gaps: Any) -> float | None:
    """Processed frames per second from the last 30 frame gaps (display only)."""
    if not gaps:
        return None
    recent = list(gaps)[-30:]
    mean = sum(recent) / len(recent)
    return 1000.0 / mean if mean > 0 else None


def _box_list(box: Any) -> list[float]:
    return [round(float(v), 1) for v in box]
FOREGROUND_POLL_S = 0.1  # how often the await-foreground wait looks (not a limit)


def f9_pressed() -> bool:
    """final mission: read the global F9 state (GetAsyncKeyState, read-only;
    the same mechanism as the F10 stop key).  Never sends input."""
    try:
        import ctypes

        return bool(ctypes.windll.user32.GetAsyncKeyState(VK_F9) & 0x8000)
    except Exception:  # noqa: BLE001 - no key state = no mark (fail closed)
        return False


def hud_from_objects(objects: list[Any]):
    from live.bridge import hud_from_objects as _impl

    return _impl(objects)
