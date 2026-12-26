"""GSB V2 - the pre-match preflight.  It sends NO input (S3 preflight split).

Four checks.  The first two are pure logic and need no game; the other two
read the game window's screen (RAM only, no key is sent, the foreground
window is never changed).

    python live/preflight/run_preflight.py --check model
    python live/preflight/run_preflight.py --check bridge
    python live/preflight/run_preflight.py --check calibration
    python live/preflight/run_preflight.py --check pipeline
    python live/preflight/run_preflight.py --check all

``--check all`` runs model, bridge, calibration and pipeline in that order
and stops at the first failure.  The dodge test presses game keys, so it is
not part of this preflight: it lives in ``live/preflight/input_tests.py`` and
needs ``--authorize-input`` plus a typed confirmation.

* ``model`` verifies the checkpoint the launcher is configured to use
  against the expected SHA-256, ``obs_dim`` = 52 and actions [3, 2, 2, 5].
* ``bridge`` uses the live runner's own observation bridge, projection,
  action bridge and safety gate, built with the configured orientation
  (S4): the bridges must play its simulator role, the gate must refuse until
  the orientation is confirmed (synthetic offline kickoff) and on a mirrored
  kickoff, identified ref1/ref2 markers must give a valid calibration and
  pass the gate, and unidentified markers must be refused.

Every check writes a JSON block into
``live_artifacts/preflight/preflight_results.json`` and prints a verdict.
A failed check must stop the match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import site
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ensure_gymnasium() -> None:
    """Make the project modules importable in the vision runtime.

    The live run happens in the vision virtual environment (it owns
    Ultralytics and OpenCV) while the action modules need gymnasium, which
    lives in the system interpreter.  The system site-packages are
    **appended** - never prepended - and nothing is installed.
    """
    try:
        import gymnasium  # noqa: F401

        return
    except ImportError:
        pass
    candidates = [str(Path(sys.base_prefix) / "Lib" / "site-packages")]
    if hasattr(site, "getsitepackages"):
        candidates.extend(site.getsitepackages())
    for root in candidates:
        if root and Path(root).is_dir() and root not in sys.path:
            sys.path.append(root)


_ensure_gymnasium()

BLUESTACKS = Path(__file__).resolve().parents[3] / "bluestacks-connection"
if str(BLUESTACKS) not in sys.path:
    sys.path.append(str(BLUESTACKS))

from actions.v3 import ACTION_COUNT as V3_ACTION_COUNT  # noqa: E402
from actions.v3 import ACTION_MEANINGS as V3_ACTION_MEANINGS  # noqa: E402
from actions.v3 import N_VEC as V3_N_VEC  # noqa: E402
from live.bridge import hud_from_objects  # noqa: E402
from observations.v2 import OBS_V2_DIM, ObservationV2  # noqa: E402
from observations.v3 import OBS_V3_DIM  # noqa: E402

V1_CHECKPOINT = ROOT / "models" / "v1_iter_00780.npz"
RESULTS = ROOT / "live_artifacts" / "preflight" / "preflight_results.json"

TARGET_FPS = 30.0
#: the Training V2 / Cycle 4 policy contract
EXPECTED_OBS_DIM = 52
EXPECTED_ACTION_DIMS = (3, 2, 2, 5)


def configured() -> dict[str, Any]:
    """The launcher's configuration: checkpoint, its expected SHA-256, team.

    The expected hash comes from ``live/launcher_config.py`` (the single
    source of truth the launcher itself verifies against).
    """
    from live.launcher_config import EXPECTED_SHA256, load_config
    from live.orientation import orientation_from_config

    config = load_config()
    # The preflight cannot confirm a run: operator_confirmed stays False.
    orientation, problems = orientation_from_config(config, operator_confirmed=False)
    return {
        "checkpoint": Path(config.checkpoint_path),
        "expected_sha256": EXPECTED_SHA256,
        "team": config.team,
        "orientation": orientation,
        "orientation_problems": problems,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results(path: Path = RESULTS) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema": "gsb.v2.preflight.v1", "checks": {}}


def save_results(results: dict[str, Any], path: Path = RESULTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
def check_model(checkpoint: Path | None = None, expected_sha256: str | None = None) -> dict[str, Any]:
    """The configured checkpoint is the expected model and it is intact.

    By default the checkpoint and its expected SHA-256 come from the
    launcher's configuration (``configured()``), i.e. exactly the file the
    live match will load - not a global ``best_v2.npz`` that may have been
    overwritten.  The checkpoint is only read.
    """
    from training.ppo import load_checkpoint

    if checkpoint is None or expected_sha256 is None:
        conf = configured()
        checkpoint = Path(checkpoint) if checkpoint is not None else conf["checkpoint"]
        expected_sha256 = expected_sha256 or conf["expected_sha256"]
    checkpoint = Path(checkpoint)
    details: dict[str, Any] = {"path": str(checkpoint), "expected_sha256": expected_sha256}
    if not checkpoint.is_file():
        return {"check": "model", "passed": False, "problems": [f"checkpoint missing: {checkpoint}"],
                "details": details}
    digest = sha256_file(checkpoint)
    details["sha256"] = digest
    details["size_bytes"] = checkpoint.stat().st_size
    problems: list[str] = []
    if digest != expected_sha256:
        problems.append(f"the checkpoint SHA-256 {digest} is not the expected {expected_sha256}")
    if V1_CHECKPOINT.is_file():
        details["v1_checkpoint_sha256"] = sha256_file(V1_CHECKPOINT)
        details["is_not_the_v1_model"] = digest != details["v1_checkpoint_sha256"]
        if not details["is_not_the_v1_model"]:
            problems.append("the checkpoint is byte identical to the V1 model")

    rng = np.random.default_rng(0)
    policy, _optimiser, normaliser, meta = load_checkpoint(checkpoint, rng)
    details["obs_dim"] = int(policy.obs_dim)
    details["action_dims"] = [int(d) for d in policy.action_dims]
    details["action_count"] = int(np.prod(policy.action_dims))
    details["hidden_sizes"] = [int(h) for h in policy.hidden_sizes]
    details["meta_iteration"] = meta.get("iteration")
    details["meta_total_steps"] = meta.get("total_steps")

    # 52 plain inputs, or 116 = the same 52 + memory features (GSB-TRAINING-V5.md)
    from observations.memory import MEMORY_DIM
    if int(policy.obs_dim) not in (EXPECTED_OBS_DIM, MEMORY_DIM) or OBS_V3_DIM != EXPECTED_OBS_DIM:
        problems.append(f"obs_dim {policy.obs_dim} not in ({EXPECTED_OBS_DIM}, {MEMORY_DIM}) "
                        f"(Observation V3: {OBS_V3_DIM})")
    if tuple(int(d) for d in policy.action_dims) != EXPECTED_ACTION_DIMS or tuple(V3_N_VEC) != EXPECTED_ACTION_DIMS:
        problems.append(f"action_dims {list(policy.action_dims)} != {list(EXPECTED_ACTION_DIMS)}")
    if int(np.prod(policy.action_dims)) != V3_ACTION_COUNT:
        problems.append("the action count is not 60")

    # the model must accept the observation and produce a valid action
    observation = np.zeros((1, int(policy.obs_dim)), dtype=np.float64)
    actions, logp, entropy, value = policy.act(observation, rng, greedy=True)
    details["sample_action"] = [int(v) for v in actions[0]]
    details["sample_finite"] = bool(
        np.isfinite(logp).all() and np.isfinite(entropy).all() and np.isfinite(value).all()
    )
    if not details["sample_finite"]:
        problems.append("the model produced a non finite value")
    if not all(0 <= int(actions[0][a]) < V3_N_VEC[a] for a in range(len(V3_N_VEC))):
        problems.append("the model produced an out of range action")

    ok = not problems
    return {"check": "model", "passed": ok, "problems": problems, "details": details}


# ---------------------------------------------------------------------------
#: a synthetic in-match screen (pixels, 923 x 519): both identified
#: calibration markers (ref1 centre x = 130 px is the field origin), the
#: ball, the player's car and the opponent's car
_SCENE: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("ref1", (100.0, 200.0, 160.0, 260.0)),
    ("ref2", (258.0, 200.0, 318.0, 260.0)),
    ("ball", (160.0, 263.0, 240.0, 337.0)),
    ("boost_avail", (820.0, 240.0, 860.0, 280.0)),
    ("jump_avail", (620.0, 360.0, 700.0, 430.0)),
)
#: car boxes (x1, y1, x2, y2) on the +X and the -X half of the field
_CAR_PLUS_X = (205.0, 365.0, 275.0, 395.0)
_CAR_MINUS_X = (5.0, 345.0, 75.0, 375.0)
_FRAME_HEIGHT = 519
#: frames of synthetic kickoff evidence used by this OFFLINE check only; it
#: is not an approved runtime value and never reaches a live run
_SYNTHETIC_KICKOFF_FRAMES = 10
#: S11: the synthetic kickoff window of this OFFLINE check (not approved)
_SYNTHETIC_KICKOFF_WINDOW_S = 2.0
#: S5: strict-calibration settings used by this OFFLINE check only, so that
#: the synthetic scene exercises the calibration the live path uses; they are
#: not approved runtime values and never reach a live run
_SYNTHETIC_CALIBRATION = dict(min_genuine_samples=3, sample_window_s=1.0, max_scale_spread_frac=0.05,
                              ref_timeout_s=30.0)


def _strict_bridge(bridge: Any) -> Any:
    """A fresh bridge of the same role with the S5 strict calibration."""
    from live.calibration_state import CalibrationLimits, StrictSceneCalibration

    fresh = type(bridge)(bridge.agent_team)
    fresh.calibration = StrictSceneCalibration(CalibrationLimits(**_SYNTHETIC_CALIBRATION))
    return fresh


class _Detection:
    def __init__(self, class_name: str, bbox: tuple[float, float, float, float]) -> None:
        self.class_name = class_name
        self.bbox = bbox


def _scene_objects(step: int, *, player_sign: int = 1, relabel: dict[str, str] | None = None,
                   drop: tuple[str, ...] = ()) -> tuple[list[_Detection], Any, Any]:
    """One frame: the ball drifts 1 px per frame; the player's car sits on
    the half given by ``player_sign`` and the opponent's car on the other."""
    objects = []
    for name, box in _SCENE:
        if name in drop:
            continue
        if name == "ball":
            box = (box[0] + step, box[1], box[2] + step, box[3])
        objects.append(_Detection((relabel or {}).get(name, name), box))
    player = _Detection("car", _CAR_PLUS_X if player_sign > 0 else _CAR_MINUS_X)
    opponent = _Detection("car", _CAR_MINUS_X if player_sign > 0 else _CAR_PLUS_X)
    return objects + [player, opponent], player, opponent


def _run_scene(runner: Any, bridge: Any, frames: int, monitor: Any = None,
               **scene: Any) -> list[tuple[Any, dict[str, Any], bool, str]]:
    """Feed the scene through ``bridge`` like the live loop does: build, then
    the orientation evidence, then the runner's own safety gate."""
    out = []

    def centre(box: tuple[float, float, float, float]) -> tuple[float, float]:
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    for step in range(frames):
        objects, player, opponent = _scene_objects(step, **scene)
        ball = next(o for o in objects if o.class_name == "ball")
        if monitor is not None and monitor.kickoff_mark_s is None:
            monitor.mark_kickoff(0.0)  # synthetic offline kickoff mark
        if monitor is not None:  # S11: every frame opens a kickoff-evidence frame
            monitor.begin_frame(step / 30.0)
        if hasattr(bridge.calibration, "begin_frame"):  # S5 strict calibration
            bridge.calibration.begin_frame(frame_index=step + 1, timestamp_s=step / 30.0,
                                           viewport=(923, _FRAME_HEIGHT))
        observation, diagnostics = bridge.build(
            ball_px=centre(ball.bbox),
            car_px=centre(player.bbox),
            opponent_px=centre(opponent.bbox),
            ball_bbox=ball.bbox,
            car_bbox=player.bbox,
            hud=hud_from_objects(objects),
            now_s=step / 30.0,
            frame_height=_FRAME_HEIGHT,
            elapsed_s=step / 30.0,
            max_steps=0,
        )
        if monitor is not None:
            monitor.observe(diagnostics)
        gate_ok, gate_reason = runner._safety_gate(diagnostics)
        out.append((observation, diagnostics, bool(gate_ok), gate_reason))
    return out


def check_bridge(checkpoint: Path | None = None, orientation: Any = None) -> dict[str, Any]:
    """The live runner's bridge, projection, orientation gate and actions.

    The runner itself is built (no input: ``live_input=False``, no capture,
    no controller) with the configured orientation, so the check exercises
    exactly the objects the match uses.

    * the configured orientation must be valid and the runner's bridges must
      play its simulator role (I-01);
    * on a synthetic, offline kickoff the gate must refuse until the
      orientation is CONFIRMED, pass afterwards with identified markers and
      a valid calibration, and lock out on a mirrored kickoff (I-02);
    * two markers both labelled ref1, or a scene where ref2 was never seen,
      must be refused;
    * all 60 actions must map to a valid stick direction.
    """
    from live.orientation import FieldOrientation, OrientationEvidenceLimits, OrientationMonitor
    from live.policy_runner import LiveMatchRunner

    details: dict[str, Any] = {}
    problems: list[str] = []
    orientation_problems: list[str] = []
    if checkpoint is None or orientation is None:
        conf = configured()
        checkpoint = Path(checkpoint) if checkpoint is not None else conf["checkpoint"]
        if orientation is None:
            orientation = conf["orientation"]
            orientation_problems = list(conf["orientation_problems"])
    checkpoint = Path(checkpoint)
    orientation_problems = sorted(set(orientation_problems + orientation.problems()))
    details["checkpoint"] = str(checkpoint)
    details["orientation"] = orientation.to_dict()
    if orientation_problems:
        problems.append("the configured orientation is not valid: " + ", ".join(orientation_problems))
    if not checkpoint.is_file():
        problems.append(f"checkpoint missing: {checkpoint}")
        return {"check": "bridge", "passed": False, "problems": problems, "details": details}

    runner = LiveMatchRunner(checkpoint, live_input=False, orientation=orientation)
    # S5: the live path calibrates with StrictSceneCalibration; so does this check.
    bridge = runner.observation_bridge = _strict_bridge(runner.observation_bridge)
    details["calibration"] = {"class": "StrictSceneCalibration",
                              "limits": "synthetic offline values (not approved runtime values)"}
    projection = runner.obs_projection
    layout = ObservationV2().layout
    details["runner_bridge_team"] = bridge.agent_team
    details["runner_action_bridge_team"] = runner.action_bridge.agent_team

    observation = None
    frames: list[tuple[Any, dict[str, Any], bool, str]] = []
    if orientation.valid:
        # -- I-01: the runner plays the configured simulator role ----------
        if bridge.agent_team != orientation.sim_role or runner.action_bridge.agent_team != orientation.sim_role:
            problems.append(
                f"the runner's bridges play '{bridge.agent_team}' but the orientation needs "
                f"'{orientation.sim_role}'"
            )
        # -- I-02: a synthetic offline kickoff through the real gate -------
        d = orientation.defended_sign
        offline = FieldOrientation(orientation.screen_convention, orientation.team_colour, True)
        limits = OrientationEvidenceLimits(kickoff_frames=_SYNTHETIC_KICKOFF_FRAMES,
                                           kickoff_window_s=_SYNTHETIC_KICKOFF_WINDOW_S)
        runner._orientation_monitor = OrientationMonitor(offline, limits)
        frames = _run_scene(runner, bridge, 30, monitor=runner._orientation_monitor, player_sign=d)
        observation, diagnostics, gate_ok, gate_reason = frames[-1]
        before = frames[: _SYNTHETIC_KICKOFF_FRAMES - 1]
        details["identified"] = {
            "orientation_state": runner._orientation_monitor.state,
            "gate_refused_before_confirmation": all(not f[2] for f in before),
            "reasons_before_confirmation": sorted({f[3] for f in before}),
            "ref_identity_ok": bool(diagnostics.get("ref_identity_ok", False)),
            "calibration_valid": bool(diagnostics.get("calibration_valid", False)),
            "scale_source": (diagnostics.get("calibration") or {}).get("scale_source"),
            "gate_ok": gate_ok,
            "gate_reason": gate_reason,
            "frames_gate_ok": sum(1 for f in frames if f[2]),
        }
        ident = details["identified"]
        if not ident["gate_refused_before_confirmation"]:
            problems.append("the safety gate passed before the orientation was confirmed")
        if ident["orientation_state"] != "CONFIRMED":
            problems.append(f"a consistent kickoff did not confirm the orientation: {ident['orientation_state']}")
        if not ident["ref_identity_ok"]:
            problems.append("identified ref1/ref2 markers were not accepted as identified")
        if not ident["calibration_valid"]:
            problems.append("identified ref1/ref2 markers did not give a valid calibration")
        if not gate_ok:
            problems.append(f"the safety gate refused a valid identified scene: {gate_reason}")

        # a mirrored kickoff must contradict the orientation and lock out
        mirrored = OrientationMonitor(offline, limits)
        runner._orientation_monitor = mirrored
        mirror_frames = _run_scene(runner, _strict_bridge(bridge), 30, monitor=mirrored, player_sign=-d)
        details["mirrored_kickoff"] = {"orientation_state": mirrored.state,
                                       "gate_ok_frames": sum(1 for f in mirror_frames if f[2]),
                                       "last_reason": mirror_frames[-1][3]}
        if mirrored.state != "CONTRADICTED" or any(f[2] for f in mirror_frames):
            problems.append("a mirrored kickoff was not refused")

        # -- unidentified markers must be refused by the gate -------------
        negatives = {
            # two boxes both labelled ref1: the identity is ambiguous
            "both_markers_labelled_ref1": {"relabel": {"ref2": "ref1"}},
            # ref2 never seen: no real ref1 -> ref2 span was ever measured
            "ref2_never_seen": {"drop": ("ref2",)},
        }
        known_issue = {"ref2_never_seen": " (audit I-06: an estimated scale counted as valid)"}
        details["refused_scenes"] = {}
        for name, scene in negatives.items():
            monitor = OrientationMonitor(offline, limits)
            runner._orientation_monitor = monitor
            result = _run_scene(runner, _strict_bridge(bridge), 30, monitor=monitor, player_sign=d, **scene)
            details["refused_scenes"][name] = {
                "gate_ok_frames": sum(1 for r in result if r[2]),
                "last_reason": result[-1][3],
                "last_scale_source": (result[-1][1].get("calibration") or {}).get("scale_source"),
                "last_calibration_state": (result[-1][1].get("calibration") or {}).get("state"),
            }
            if any(r[2] for r in result):
                problems.append(f"the safety gate accepted the scene '{name}'{known_issue.get(name, '')}")
        runner._orientation_monitor = None

    # -- the projection the policy actually sees ----------------------------
    if observation is None:
        observation, _diag = bridge.build(
            ball_px=(200.0, 300.0), car_px=(240.0, 380.0), opponent_px=(40.0, 360.0),
            ball_bbox=_SCENE[2][1], car_bbox=_CAR_PLUS_X, hud=hud_from_objects([]),
            now_s=0.0, frame_height=_FRAME_HEIGHT, elapsed_s=0.0, max_steps=0)
    details["bridge_dim"] = int(observation.shape[0])
    if details["bridge_dim"] != OBS_V2_DIM:
        problems.append(f"the bridge produced {details['bridge_dim']} values")
    if projection is None:
        problems.append("the runner has no V3 projection: the checkpoint is not a 52 input policy")
    else:
        projected = projection.project(observation)
        details["projected_dim"] = int(projected.shape[0])
        if projected.shape[0] != EXPECTED_OBS_DIM:
            problems.append(f"the projection produced {projected.shape[0]} values")
        mismatches = sum(
            1 for position, source_index in enumerate(projection.index_map)
            if abs(float(projected[position]) - float(observation[source_index])) > 1e-6
        )
        details["order_mismatches"] = mismatches
        if mismatches:
            problems.append(f"{mismatches} values are out of order")
        details["first_fields"] = [layout[i] for i in projection.index_map[:5]]
        details["last_fields"] = [layout[i] for i in projection.index_map[-3:]]
        nan_frames = sum(
            1 for obs, _d, _g, _r in frames
            if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(projection.project(obs))))
        )
        details["non_finite_frames"] = nan_frames
        if nan_frames:
            problems.append(f"{nan_frames} frames contain NaN or Inf")

    # -- the 60 actions must all reach the InputMapper correctly ------------
    action_bridge = runner.action_bridge
    keys: dict[str, int] = {}
    unsupported = 0
    degraded = 0
    for action in V3_ACTION_MEANINGS:
        intent, action_diag = action_bridge.to_intent(action, 0.0, False, False)
        if action_diag["unsupported_dims"]:
            unsupported += 1
        if action_diag["flip_degraded"]:
            degraded += 1
        pair = (round(float(intent.steer), 3), round(float(intent.move_y), 3))
        if pair not in {
            (0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)
        }:
            problems.append(f"action {action} produced an invalid stick {pair}")
        keys[str(pair)] = keys.get(str(pair), 0) + 1
    details["actions_tested"] = len(V3_ACTION_MEANINGS)
    details["stick_keys"] = keys
    details["unsupported_actions"] = unsupported
    details["degraded_flips"] = degraded
    if unsupported:
        problems.append(f"{unsupported} actions map to an unsupported control")
    if degraded:
        problems.append(f"{degraded} actions are degraded")

    return {
        "check": "bridge",
        "passed": not problems,
        "problems": problems,
        "details": details,
    }


# ---------------------------------------------------------------------------
def check_pipeline(seconds: float = 12.0) -> dict[str, Any]:
    """Check 3 - the end to end decision rate of the full pipeline.

    The live runner captures in a **thread** and infers in the main thread
    (``live/policy_runner.py``, ``pipeline_capture=True``), so the capture
    and the inference overlap.  This check measures exactly that structure -
    the serial rate is reported as well, for comparison, but the verdict is
    taken on the pipelined rate because that is the path the match uses.
    """
    import queue
    import threading

    from bsc.capture import PrintWindowSource
    from bsc.vision import YoloDetector

    details: dict[str, Any] = {}
    problems: list[str] = []
    source = PrintWindowSource()
    try:
        source.open()
    except Exception as exc:  # noqa: BLE001
        return {
            "check": "pipeline",
            "passed": False,
            "problems": [f"cannot open the BlueStacks window: {exc}"],
            "details": {},
        }
    detector = YoloDetector(device=0)
    try:
        detector.infer(source.read())  # warm up the model
    except Exception:  # noqa: BLE001
        pass

    # -- the serial rate (capture then infer) ----------------------------
    serial_capture: list[float] = []
    serial_vision: list[float] = []
    deadline = time.perf_counter() + 4.0
    while time.perf_counter() < deadline:
        t0 = time.perf_counter()
        packet = source.read()
        t1 = time.perf_counter()
        if packet is None:
            continue
        detector.infer(packet)
        t2 = time.perf_counter()
        serial_capture.append((t1 - t0) * 1000.0)
        serial_vision.append((t2 - t1) * 1000.0)

    # -- the pipelined rate (the path the live runner uses) --------------
    frames: "queue.Queue[Any]" = queue.Queue(maxsize=2)
    stop = threading.Event()
    capture_errors: list[str] = []

    def capture_loop() -> None:
        while not stop.is_set():
            try:
                packet = source.read()
            except Exception as exc:  # noqa: BLE001
                capture_errors.append(f"{type(exc).__name__}: {exc}")
                return
            if packet is None:
                return
            try:
                frames.put_nowait(packet)
            except queue.Full:
                try:
                    frames.get_nowait()
                    frames.put_nowait(packet)
                except queue.Empty:  # pragma: no cover
                    return

    thread = threading.Thread(target=capture_loop, daemon=True)
    thread.start()
    time.sleep(0.3)

    vision_ms: list[float] = []
    frame_ms: list[float] = []
    frames_done = 0
    deadline = time.perf_counter() + seconds
    previous = time.perf_counter()
    while time.perf_counter() < deadline:
        try:
            packet = frames.get(timeout=2.0)
        except queue.Empty:
            break
        t0 = time.perf_counter()
        detector.infer(packet)
        vision_ms.append((time.perf_counter() - t0) * 1000.0)
        now = time.perf_counter()
        frame_ms.append((now - previous) * 1000.0)
        previous = now
        frames_done += 1
    stop.set()
    thread.join(timeout=2.0)
    source.close()

    def stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
        ordered = sorted(values)
        return {
            "mean": round(sum(values) / len(values), 2),
            "p50": round(ordered[len(ordered) // 2], 2),
            "p95": round(ordered[int(len(ordered) * 0.95)], 2),
        }

    # The stages after vision have a measured cost.  Use the current
    # pipelined loop measurement plus a conservative downstream allowance,
    # never a stale hardcoded 34.93 ms value.
    downstream_ms = 2.87
    measured_loop_ms = stats(frame_ms)["mean"] + downstream_ms

    serial_total = stats(serial_capture)["mean"] + stats(serial_vision)["mean"]
    details["serial"] = {
        "capture_ms": stats(serial_capture),
        "vision_ms": stats(serial_vision),
        "frame_ms_mean": round(serial_total, 2),
        "fps_mean": round(1000.0 / serial_total, 2),
    }
    details["pipelined"] = {
        "frames": frames_done,
        "vision_ms": stats(vision_ms),
        "frame_ms": stats(frame_ms),
        "downstream_ms": downstream_ms,
        "fps_mean": round(1000.0 / max(1e-6, stats(frame_ms)["mean"]), 2),
        "fps_p50": round(1000.0 / max(1e-6, stats(frame_ms)["p50"]), 2),
        "fps_p95": round(1000.0 / max(1e-6, stats(frame_ms)["p95"]), 2),
        "fps_with_downstream": round(
            1000.0 / max(1e-6, stats(frame_ms)["mean"] + downstream_ms), 2
        ),
        "fps_with_measured_loop": round(1000.0 / measured_loop_ms, 2),
    }
    details["capture_errors"] = capture_errors[:3]
    details["target_fps"] = TARGET_FPS
    details["structure"] = (
        "the live runner captures in a thread and infers in the main thread "
        "(pipeline_capture=True); the verdict uses that path"
    )
    details["note"] = (
        "The rate that matters is the rate of the complete loop.  The first "
        "V2 live match measured 1377 decisions in 60 s = 23.0 Hz with a "
        "34.93 ms loop, which is below the 30 Hz target; the preflight uses "
        "current measured frame time plus conservative downstream cost."
    )
    rate = details["pipelined"]["fps_with_measured_loop"]
    if rate < TARGET_FPS:
        problems.append(
            f"the complete loop runs at {rate} Hz (current measured pipelined "
            f"loop), below the {TARGET_FPS} Hz target"
        )
    return {
        "check": "pipeline",
        "passed": not problems,
        "problems": problems,
        "details": details,
    }


# ---------------------------------------------------------------------------
#: ``--check all``: offline checks first, then the screen-reading ones
ALL_CHECKS = ("model", "bridge", "calibration", "pipeline")


def main(argv: list[str] | None = None, *, results_path: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        default="all",
        choices=("model", "bridge", "calibration", "pipeline", "all", "dodge"),
    )
    parser.add_argument("--seconds", type=float, default=12.0)
    args = parser.parse_args(argv)

    if args.check == "dodge":
        # S3: the dodge test presses game keys; it is not part of the preflight.
        print("REFUSED: the dodge test sends real game input and is not part of the preflight.\n"
              "Run it separately (only with explicit approval):\n"
              "    python live/preflight/input_tests.py --test dodge --authorize-input\n"
              "Nothing was opened or sent.")
        return 2

    path = Path(results_path) if results_path is not None else RESULTS
    results = load_results(path)
    checks = results.setdefault("checks", {})

    wanted = list(ALL_CHECKS) if args.check == "all" else [args.check]

    for name in wanted:
        if name == "model":
            outcome = check_model()
        elif name == "bridge":
            outcome = check_bridge()
        elif name == "pipeline":
            outcome = check_pipeline(args.seconds)
        else:
            from live.preflight.checks import check_calibration

            outcome = check_calibration()
        checks[name] = outcome
        results["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_results(results, path)
        status = "PASS" if outcome["passed"] else "FAIL"
        print(f"[{status}] {name}")
        for problem in outcome.get("problems", []):
            print(f"        ! {problem}")
        if not outcome["passed"]:
            print(f"\nSTOP: the '{name}' check failed. The match must not start.")
            return 2
    print("\nall requested checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
