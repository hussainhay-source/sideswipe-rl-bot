"""S4 - field orientation plumbing and the orientation-aware safety gate.

Fakes only: no BlueStacks, no game, no real input.  The real Win32 backend
is guarded against construction.  All evidence settings are explicit TEST
values, never approved operational values.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live.policy_runner as pr  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.bridge import ObservationBridge, hud_from_objects  # noqa: E402
from live.launcher_config import LauncherConfig  # noqa: E402
from live.orientation import (  # noqa: E402
    FieldOrientation,
    OrientationEvidenceLimits,
    OrientationMonitor,
    OrientationState,
    gate_orientation,
    orientation_from_config,
)
from live.policy_runner import LiveMatchConfig, LiveMatchRunner, RunnerFactories  # noqa: E402
from live.runtime_guard import RuntimeLimits  # noqa: E402
from live.safe_control import ControlSession  # noqa: E402
from test_safe_controller import BS, KEYMAP, OTHER, FakeBackend  # noqa: E402

RIGHT = "own_goal_right"
LEFT = "own_goal_left"
EVIDENCE = OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=5.0)  # TEST values only
S2_TEST_LIMITS = RuntimeLimits(
    max_decision_frame_age_s=0.15, max_frame_gap_s=0.15, max_future_timestamp_s=0.01,
    freshness_escalation_s=1.0, capture_stall_s=0.25, capture_dead_s=2.0, loop_stage_limit_s=1.0,
    max_predicted_frames=2, max_time_since_measured_s=0.2, require_confirmed_ball=True,
    min_confirmed_hits=2, sustained_loss_s=3.0, metrics_window=50, watchdog_tick_s=0.002,
    watchdog_heartbeat_limit_s=1e6,
)

# screen geometry: ref1 centre x = 130 px is the field origin
REF1 = (100.0, 200.0, 160.0, 260.0)
REF2 = (258.0, 200.0, 318.0, 260.0)
BALL = (160.0, 263.0, 240.0, 337.0)
CAR_PLUS_X = (205.0, 365.0, 275.0, 395.0)
CAR_MINUS_X = (5.0, 345.0, 75.0, 375.0)


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from actions.v3 import N_VEC
    from observations.v3 import OBS_V3_DIM
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, RunningNormaliser, save_checkpoint

    rng = np.random.default_rng(5)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, tuple(N_VEC), (8,), rng)
    path = tmp_path_factory.mktemp("ckpt") / "tiny_v3.npz"
    save_checkpoint(path, policy, Adam(policy.params, 3e-4), RunningNormaliser(OBS_V3_DIM), PPOConfig(seed=5),
                    {"iteration": 1})
    return path


# ---------------------------------------------------------------------------
# FieldOrientation: both conventions, coordinate directions, goal sides
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("convention, role, attack, defended, own, opp", [
    (RIGHT, "orange", -1.0, 1, "right", "left"),
    (LEFT, "blue", 1.0, -1, "left", "right"),
])
@pytest.mark.parametrize("colour", ["blue", "orange", None])
def test_the_convention_decides_role_direction_and_goals(convention, role, attack, defended, own, opp, colour):
    o = FieldOrientation(convention, colour, True)
    assert o.valid and o.sim_role == role and o.attack_dir == attack and o.defended_sign == defended
    assert o.own_goal_side == own and o.opponent_goal_side == opp
    assert o.team_colour == colour  # recorded only: the role ignores colour (I-03)


def test_the_simulator_geometry_matches_the_roles():
    """Simulator: orange defends +X (its goal is at +goal_frame_x), blue -X."""
    for convention in (RIGHT, LEFT):
        o = FieldOrientation(convention, None)
        bridge = ObservationBridge(o.sim_role)
        assert bridge.attack_dir == o.attack_dir


@pytest.mark.parametrize("orientation, expected", [
    (FieldOrientation(None, "orange"), "screen_convention:missing"),
    (FieldOrientation("own_goal_up", "orange"), "screen_convention:unknown:own_goal_up"),
    (FieldOrientation(RIGHT, "green"), "team_colour:unknown:green"),
])
def test_missing_or_unknown_settings_are_problems(orientation, expected):
    assert expected in orientation.problems() and not orientation.valid


# ---------------------------------------------------------------------------
# configuration: missing and contradictory settings (I-24)
# ---------------------------------------------------------------------------
def test_a_missing_convention_is_never_derived_from_the_legacy_goals():
    config = LauncherConfig(team="orange", own_goal="right", opponent_goal="left")  # today's saved file
    orientation, problems = orientation_from_config(config, operator_confirmed=True)
    assert "screen_convention:missing" in problems
    assert config.is_valid is False and config.attack_direction is None


@pytest.mark.parametrize("own, opp, expected", [
    ("left", "right", "own_goal:contradicts_screen_convention:left"),
    ("right", "right", "goals:own_and_opponent_goal_on_the_same_side"),
    ("left", "left", "goals:own_and_opponent_goal_on_the_same_side"),
])
def test_contradictory_configuration_is_invalid(own, opp, expected):
    config = LauncherConfig(team="orange", own_goal=own, opponent_goal=opp, screen_convention=RIGHT)
    assert expected in config.orientation_problems() and not config.is_valid


@pytest.mark.parametrize("convention, own, opp, attack", [(RIGHT, "right", "left", -1.0), (LEFT, "left", "right", 1.0)])
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_a_consistent_configuration_derives_the_attack_direction(convention, own, opp, attack, team):
    config = LauncherConfig(team=team, own_goal=own, opponent_goal=opp, screen_convention=convention)
    assert config.is_valid and config.attack_direction == attack
    orientation, problems = orientation_from_config(config, operator_confirmed=False)
    assert problems == [] and orientation.team_colour == team and not orientation.operator_confirmed


def test_the_config_round_trips_the_convention():
    config = LauncherConfig(team="orange", own_goal="right", opponent_goal="left", screen_convention=RIGHT)
    assert LauncherConfig.from_dict(config.to_dict()).screen_convention == RIGHT


# ---------------------------------------------------------------------------
# OrientationMonitor: the fail-closed state machine
# ---------------------------------------------------------------------------
def diag(player_x, opponent_x, *, valid=True):
    return {"calibration_valid": valid, "car_cm": [player_x, 0.0], "opponent_cm": [opponent_x, 0.0]}


def feed(monitor, diagnostics, dt=0.033):
    """One loop frame as the runner does it (S11): open the frame, then observe."""
    if monitor.kickoff_mark_s is None:
        monitor.mark_kickoff(0.0)  # final mission: the operator's kickoff mark
    monitor.begin_frame(dt * monitor.frames_seen)
    return monitor.observe(diagnostics)


def test_missing_and_invalid_orientations_stay_unconfigured():
    assert OrientationMonitor(None, EVIDENCE).state == OrientationState.UNCONFIGURED
    m = OrientationMonitor(FieldOrientation(None, "orange", True), EVIDENCE)
    assert m.state == OrientationState.UNCONFIGURED and "screen_convention:missing" in m.reason
    for _ in range(10):
        feed(m, diag(500.0, -500.0))
    assert m.state == OrientationState.UNCONFIGURED
    m = OrientationMonitor(FieldOrientation(RIGHT, "orange", True), EVIDENCE, config_problems=["own_goal:x"])
    assert m.state == OrientationState.UNCONFIGURED


@pytest.mark.parametrize("orientation, limits, reason", [
    (FieldOrientation(RIGHT, "orange", False), EVIDENCE, "orientation_not_confirmed_by_operator"),
    (FieldOrientation(RIGHT, "orange", True), None, "orientation_evidence_not_approved"),
    (FieldOrientation(RIGHT, "orange", True), OrientationEvidenceLimits(), "orientation_evidence_not_approved"),
    (FieldOrientation(RIGHT, "orange", True), OrientationEvidenceLimits(kickoff_frames=0, kickoff_window_s=5.0),
     "orientation_evidence_not_approved"),
])
def test_without_confirmation_or_approved_evidence_it_never_confirms(orientation, limits, reason):
    m = OrientationMonitor(orientation, limits)
    for _ in range(20):
        feed(m, diag(500.0, -500.0))
    assert m.state == OrientationState.CONFIGURED_UNVERIFIED and m.reason == reason and not m.confirmed


@pytest.mark.parametrize("convention, sign", [(RIGHT, 1), (LEFT, -1)])
def test_kickoff_evidence_confirms_or_contradicts(convention, sign):
    good = OrientationMonitor(FieldOrientation(convention, "orange", True), EVIDENCE)
    feed(good, diag(sign * 600.0, -sign * 600.0, valid=False))  # ignored: no valid calibration
    assert good.player_x == []
    for _ in range(3):
        feed(good, diag(sign * 600.0, -sign * 600.0))
    assert good.confirmed
    bad = OrientationMonitor(FieldOrientation(convention, "orange", True), EVIDENCE)
    for _ in range(3):
        feed(bad, diag(-sign * 600.0, sign * 600.0))
    assert bad.contradicted
    both_same_side = OrientationMonitor(FieldOrientation(convention, "orange", True), EVIDENCE)
    for _ in range(3):
        feed(both_same_side, diag(sign * 600.0, sign * 300.0))
    assert both_same_side.contradicted
    for m, final in ((good, OrientationState.CONFIRMED), (bad, OrientationState.CONTRADICTED)):
        for _ in range(5):
            feed(m, diag(-sign * 900.0, sign * 900.0))
        assert m.state == final  # final for the run


# ---------------------------------------------------------------------------
# the orientation gate (I-02: both roles can pass, any mismatch refuses)
# ---------------------------------------------------------------------------
def confirmed_monitor(convention):
    m = OrientationMonitor(FieldOrientation(convention, "orange", True), EVIDENCE)
    sign = m.orientation.defended_sign
    for _ in range(3):
        feed(m, diag(sign * 600.0, -sign * 600.0))
    assert m.confirmed
    return m


def scene_diagnostics(role, player_sign):
    bridge = ObservationBridge(role)
    player = CAR_PLUS_X if player_sign > 0 else CAR_MINUS_X
    opponent = CAR_MINUS_X if player_sign > 0 else CAR_PLUS_X
    objects = [SimpleNamespace(class_name=n, bbox=b) for n, b in
               (("ref1", REF1), ("ref2", REF2), ("ball", BALL), ("car", player), ("car", opponent))]

    def centre(b):
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    out = None
    for step in range(5):
        out = bridge.build(ball_px=centre(BALL), car_px=centre(player), opponent_px=centre(opponent),
                           ball_bbox=BALL, car_bbox=player, hud=hud_from_objects(objects),
                           now_s=step / 30.0, frame_height=519, elapsed_s=0.0, max_steps=0)
    return out[1]


@pytest.mark.parametrize("convention", [RIGHT, LEFT])
def test_both_roles_pass_the_gate_when_confirmed(convention):
    m = confirmed_monitor(convention)
    d = scene_diagnostics(m.orientation.sim_role, m.orientation.defended_sign)
    assert d["calibration_valid"] and d["ref_identity_ok"]
    assert gate_orientation(m, d) == (True, "")


@pytest.mark.parametrize("convention", [RIGHT, LEFT])
def test_the_gate_refuses_every_orientation_failure(convention):
    m = confirmed_monitor(convention)
    o = m.orientation
    d = scene_diagnostics(o.sim_role, o.defended_sign)
    other = "blue" if o.sim_role == "orange" else "orange"
    assert gate_orientation(None, d) == (False, "orientation_missing")
    assert gate_orientation(OrientationMonitor(FieldOrientation(None), EVIDENCE), d)[1] == "orientation_unconfigured"
    assert gate_orientation(OrientationMonitor(o, EVIDENCE), d)[1] == "orientation_unverified"
    contradicted = OrientationMonitor(o, EVIDENCE)
    for _ in range(3):
        feed(contradicted, diag(-o.defended_sign * 600.0, o.defended_sign * 600.0))
    assert gate_orientation(contradicted, d)[1] == "orientation_contradicted"
    assert gate_orientation(m, dict(d, agent_team=other))[1] == "bridge_role_does_not_match_orientation"
    assert gate_orientation(m, dict(d, attack_dir=-o.attack_dir))[1] == "attack_direction_does_not_match_orientation"
    assert gate_orientation(m, dict(d, own_goal_cos=-d["own_goal_cos"]))[1] == "own_goal_not_behind_car"
    assert gate_orientation(m, dict(d, goal_cos=-d["goal_cos"]))[1] == "opponent_goal_not_ahead"
    # a bridge built for the other role (the I-01 defect) is refused
    wrong = scene_diagnostics(other, o.defended_sign)
    assert gate_orientation(m, wrong)[1] == "bridge_role_does_not_match_orientation"


def test_runner_gate_uses_orientation_and_keeps_the_calibration_checks(checkpoint):
    runner = LiveMatchRunner(checkpoint, orientation=FieldOrientation(RIGHT, "orange", True))
    assert runner.observation_bridge.agent_team == "orange" and runner.action_bridge.agent_team == "orange"
    d = scene_diagnostics("orange", 1)
    assert runner._safety_gate(d) == (False, "orientation_missing")  # no monitor yet: fails closed
    runner._orientation_monitor = confirmed_monitor(RIGHT)
    assert runner._safety_gate(d) == (True, "")
    assert runner._safety_gate(dict(d, ref_identity_ok=False)) == (False, "calibration_markers_unidentified")
    assert runner._safety_gate(dict(d, calibration_valid=False)) == (False, "calibration_invalid")
    assert runner._safety_gate(dict(d, opponent_team="orange")) == (False, "player_and_opponent_share_a_team")


def test_a_runner_without_orientation_keeps_the_legacy_gate(checkpoint):
    runner = LiveMatchRunner(checkpoint)
    assert runner.orientation is None and runner.observation_bridge.agent_team == "blue"
    assert runner._safety_gate({"agent_team": "green", "opponent_team": "orange"}) == (False, "unknown_player_team")


# ---------------------------------------------------------------------------
# runner integration: no input unless the orientation is CONFIRMED
# ---------------------------------------------------------------------------
class Rig:
    def __init__(self, tmp_path, checkpoint, *, orientation, evidence=EVIDENCE, player_sign=1, max_frames=8,
                 backend_none=False, limits=None, duration_s=0.0, kickoff_mark=True, kickoff_pressed=None,
                 live_input=True):
        self.backend = FakeBackend(fg=BS)
        self.opened = []
        self.player_sign = player_sign
        self.session = ControlSession(report_dir=tmp_path / "reports", confirm_interval_s=0.0,
                                      quiescence_timeout_s=0.1, release_lock_timeout_s=0.5, report_wait_s=0.5)
        # max_frames counts applied frames: a run that never applies is
        # bounded by duration_s instead.
        config = LiveMatchConfig(duration_s=duration_s, max_frames=max_frames, required_ready_streak=1,
                                 pipeline_capture=False, orientation_evidence=evidence, runtime_limits=limits)
        factories = RunnerFactories(
            source=self.source, detector=self.detector, tracker=self.tracker,
            backend=None if backend_none else (lambda: self.backend), keymap=lambda: KEYMAP,
            f10_pressed=lambda: False, tracker_core_path="fake", yolo_weights="fake",
            kickoff_pressed=kickoff_pressed or (lambda: False),
        )
        self.runner = LiveMatchRunner(checkpoint, config=config, live_input=live_input, session=self.session,
                                      factories=factories, orientation=orientation)
        self.runner.policy = SimpleNamespace(obs_dim=52, act=lambda b, r, greedy=True: (np.array([[2, 0, 1, 0]]),
                                                                                       None, None, None))
        self.runner.normaliser = SimpleNamespace(normalise=lambda x: x)
        self.applies: list = []
        if kickoff_mark:
            self.runner.mark_kickoff()  # final mission: the operator marks the kickoff

    def boxes(self):
        player = CAR_PLUS_X if self.player_sign > 0 else CAR_MINUS_X
        opponent = CAR_MINUS_X if self.player_sign > 0 else CAR_PLUS_X
        return player, opponent

    def source(self):
        rig = self

        class Source:
            def __init__(self):
                self.n = 0
                self.viewport = SimpleNamespace(window=SimpleNamespace(hwnd=BS), width=923, height=519)
                rig.opened.append("source")

            def open(self):
                pass

            def read(self):
                import time
                self.n += 1
                return SimpleNamespace(frame_index=self.n, timestamp_s=time.perf_counter(), frame_bgr=None)

            def close(self):
                pass

        return Source()

    def detector(self, device=0):
        rig = self

        class Detector:
            def infer(self, packet):
                player, opponent = rig.boxes()
                return SimpleNamespace(objects=[SimpleNamespace(class_name=n, bbox=b) for n, b in (
                    ("ref1", REF1), ("ref2", REF2), ("ball", BALL), ("car", player), ("car", opponent))])

        return Detector()

    def tracker(self, width, height, tracker_core_path=None):
        rig = self

        class Tracker:
            def update(self, vision):
                player, opponent = rig.boxes()

                def snap(box, tid):
                    return SimpleNamespace(present=True, bbox=box, center_px=((box[0] + box[2]) / 2,
                                                                              (box[1] + box[3]) / 2),
                                           status="measured", age_frames=0, hits=5, track_id=tid)

                return SimpleNamespace(ball=snap(BALL, 1), player=snap(player, 2), opponent=snap(opponent, 3),
                                       player_opponent_same=False)

        return Tracker()

    def spy(self, monkeypatch):
        original = sc.SafeController.apply
        rig = self

        def apply(controller, intent):
            m = rig.runner._orientation_monitor
            result = original(controller, intent)
            rig.applies.append((None if m is None else m.state, intent is pr._RELEASE_INTENT, result))
            return result

        monkeypatch.setattr(sc.SafeController, "apply", apply)

    def control_applies(self):
        return [a for a in self.applies if not a[1]]

    def downs(self):
        return [vk for vk, down, _fg in self.backend.events if down]


@pytest.mark.parametrize("orientation, evidence, reason", [
    (None, EVIDENCE, "orientation_not_configured"),
    (FieldOrientation(None, "orange", True), EVIDENCE, "orientation_invalid"),
    (FieldOrientation(RIGHT, "orange", False), EVIDENCE, "orientation_not_confirmed_by_operator"),
    (FieldOrientation(RIGHT, "orange", True), None, "orientation_evidence_not_approved"),
])
def test_real_input_is_refused_before_anything_opens(tmp_path, checkpoint, orientation, evidence, reason):
    rig = Rig(tmp_path, checkpoint, orientation=orientation, evidence=evidence, backend_none=True,
              limits=S2_TEST_LIMITS)
    rig.runner.factories.clock = None  # the S2 clock contract is satisfied
    metrics = rig.runner.run()
    assert metrics.aborted and metrics.abort_reason == reason
    assert rig.opened == [] and rig.session.locked_out


@pytest.mark.parametrize("convention, sign", [(RIGHT, 1), (LEFT, -1)])
def test_control_starts_only_after_the_orientation_is_confirmed(tmp_path, checkpoint, monkeypatch, convention, sign):
    rig = Rig(tmp_path, checkpoint, orientation=FieldOrientation(convention, "orange", True), player_sign=sign)
    rig.spy(monkeypatch)
    metrics = rig.runner.run()
    assert not metrics.aborted, metrics.abort_reason
    assert rig.runner.observation_bridge.agent_team == FieldOrientation(convention).sim_role
    controls = rig.control_applies()
    assert controls and all(state == OrientationState.CONFIRMED for state, _r, _res in controls)
    assert metrics.safety_gate_reasons.get("orientation_unverified") == EVIDENCE.kickoff_frames - 1
    assert metrics.extra["orientation"]["state"] == OrientationState.CONFIRMED
    assert rig.downs() and all(fg == BS for _vk, _d, fg in rig.backend.events)


@pytest.mark.parametrize("convention, sign", [(RIGHT, 1), (LEFT, -1)])
def test_a_mirrored_kickoff_locks_out_without_any_key(tmp_path, checkpoint, monkeypatch, convention, sign):
    rig = Rig(tmp_path, checkpoint, orientation=FieldOrientation(convention, "orange", True), player_sign=-sign)
    rig.spy(monkeypatch)
    metrics = rig.runner.run()
    assert metrics.aborted and metrics.abort_reason == "orientation_contradicted"
    assert rig.session.locked_out and rig.session.stop_reason == "orientation_contradicted"
    assert rig.control_applies() == [] and rig.downs() == []


@pytest.mark.parametrize("orientation, evidence", [
    (FieldOrientation(RIGHT, "orange", False), EVIDENCE),       # not confirmed by the operator
    (FieldOrientation(RIGHT, "orange", True), None),            # evidence settings not approved
    (FieldOrientation(None, "orange", True), EVIDENCE),         # missing convention
])
def test_an_unverified_orientation_never_reaches_input(tmp_path, checkpoint, monkeypatch, orientation, evidence):
    rig = Rig(tmp_path, checkpoint, orientation=orientation, evidence=evidence, duration_s=0.5)
    rig.spy(monkeypatch)
    metrics = rig.runner.run()
    assert rig.control_applies() == [] and rig.downs() == []
    assert metrics.safety_gate_failures > 0 and metrics.control_applies == 0
    assert metrics.extra["orientation"]["state"] in (OrientationState.UNCONFIGURED,
                                                     OrientationState.CONFIGURED_UNVERIFIED)


def test_the_final_check_blocks_apply_even_if_the_gate_were_bypassed(tmp_path, checkpoint, monkeypatch):
    rig = Rig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "orange", False), duration_s=0.5)
    rig.spy(monkeypatch)
    monkeypatch.setattr(LiveMatchRunner, "_safety_gate", lambda self, d: (True, ""))
    metrics = rig.runner.run()
    assert rig.control_applies() == [] and rig.downs() == []
    assert metrics.release_reasons.get("orientation_not_confirmed", 0) >= 1


# ---------------------------------------------------------------------------
# the CLI resolves the orientation before anything runs
# ---------------------------------------------------------------------------
def test_cli_refuses_live_without_a_confirmed_orientation(monkeypatch, capsys, tmp_path, checkpoint):
    import live.run_live_match as cli

    monkeypatch.setattr("live.launcher_config.load_config",
                        lambda: LauncherConfig(team="orange", own_goal="right", opponent_goal="left"))
    monkeypatch.setattr(cli, "LiveMatchRunner", lambda *a, **k: (_ for _ in ()).throw(AssertionError("runner")))
    base = ["--live", "--confirm-offline-bot-match", "--checkpoint", str(checkpoint)]
    assert cli.main(base) == 3  # saved config has no convention
    assert "screen_convention:missing" in capsys.readouterr().err
    assert cli.main(base + ["--screen-convention", RIGHT]) == 3  # not confirmed
    assert "--confirm-orientation missing" in capsys.readouterr().err
    args = cli.parse_args(base + ["--screen-convention", LEFT, "--confirm-orientation", "--team", "blue"])
    orientation, problems = cli.resolve_orientation(args)
    assert problems == [] and orientation.sim_role == "blue" and orientation.operator_confirmed
