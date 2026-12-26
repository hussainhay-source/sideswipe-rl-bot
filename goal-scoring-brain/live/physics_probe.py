"""In-game physics probe (numbers only, no screenshots).

Runs the real live pipeline (capture, YOLO, tracker, S.C. Field calibration,
safety gates, SafeController, live trace) exactly like the launcher, but the
policy is replaced by a FIXED schedule of moves, so the trace records how the
real game answers each move: single jump (tap / full hold), double jump,
dodges and boost (duration until the HUD fuel runs out, then whether it
refills).  Offline Exhibition only; same approvals and gates as the launcher.

    python live/physics_probe.py --i-confirm-offline-exhibition

Click BlueStacks after starting (nothing is sent until it is in front), then
start the Exhibition match.  The run record goes to
live_artifacts/physics_probe/probe_<stamp>.json.
"""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BLUESTACKS = Path(__file__).resolve().parents[2] / "bluestacks-connection"
if str(BLUESTACKS) not in sys.path:
    sys.path.append(str(BLUESTACKS))

#: the deployed 52-input model is loaded only to satisfy the model contract;
#: its policy is replaced before the run starts.
CONTRACT_CHECKPOINT = ROOT / "models" / "v6_iter_006000.npz"
CONTRACT_SHA256 = "934228e3acba5b5357af7d4656221f5ff467473710a9fa688db76f2ed41eec0d"

# action = (drive 0 back / 1 none / 2 forward, jump, boost, dodge 0 neutral / 1 up / 2 right / 3 down / 4 left)
IDLE = (1, 0, 0, 0)


def _trial(name, steps, rest=2.6):
    """steps: [(seconds, action)], then ``rest`` seconds idle to land and settle."""
    return [(name, d, a) for d, a in steps] + [(name + ":rest", rest, IDLE)]


def build_dodge_schedule() -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Dodges (ground: jump, then direction + jump) and double jumps only."""
    s: list = [("settle", 3.0, IDLE)]
    for i in range(4):
        for d, lab in ((2, "right"), (4, "left")):
            for pre in (3, 6):
                s += _trial(f"dodge_{lab}_{i}_p{pre}", [(0.1, (1, 1, 0, 0)), (0.2, IDLE), (0.35, (1, 1, 0, d))], rest=3.0)
        s += _trial(f"double_jump_{i}", [(0.1, (1, 1, 0, 0)), (0.2, IDLE), (0.15, (1, 1, 0, 0))], rest=3.0)
    s += [("end", 2.0, IDLE)]
    return s


def R(sx: float, sy: float, jump: int = 0, boost: int = 0):
    """A RAW control: screen stick (sx right, sy up), Jump, Boost - no bridge logic."""
    return ("R", float(sx), float(sy), int(jump), int(boost))


RIDLE = R(0, 0)


def build_air_schedule():
    """Air control (stick held while airborne) + single jumps, raw controls."""
    s: list = [("settle", 3.0, RIDLE)]
    for i in range(2):
        for lab, sx, sy in (("right", 1, 0), ("left", -1, 0), ("up", 0, 1), ("down", 0, -1), ("none", 0, 0)):
            s += [(f"air_{lab}_{i}", 0.4, R(0, 0, 1, 0)), (f"air_{lab}_{i}", 1.2, R(sx, sy)),
                  (f"air_{lab}_{i}:rest", 2.5, RIDLE)]
    for i in range(3):
        s += [(f"tap_jump_{i}", 0.1, R(0, 0, 1, 0)), (f"tap_jump_{i}:rest", 2.6, RIDLE)]
        s += [(f"hold_jump_{i}", 0.5, R(0, 0, 1, 0)), (f"hold_jump_{i}:rest", 2.8, RIDLE)]
    s += [("end", 2.0, RIDLE)]
    return s


def build_drive_schedule():
    """Drive acceleration / top speed, boost acceleration / cap, boost drain and refill, dodges."""
    s: list = [("settle", 3.0, RIDLE)]
    s += [("drive_right", 2.5, R(1, 0)), ("drive_right:rest", 2.0, RIDLE)]
    s += [("drive_left", 2.5, R(-1, 0)), ("drive_left:rest", 2.0, RIDLE)]
    s += [("boost_right", 1.2, R(1, 0, 0, 1)), ("boost_right:rest", 2.5, RIDLE)]
    s += [("boost_left", 1.2, R(-1, 0, 0, 1)), ("boost_left:rest", 2.5, RIDLE)]
    for k in range(6):
        sx = 1 if k % 2 == 0 else -1
        s += [("drain", 0.7, R(sx, 0, 0, 1))]
    s += [("refill_watch", 8.0, RIDLE)]
    s += [("boost_after_refill", 0.6, R(1, 0, 0, 1)), ("boost_after_refill:rest", 2.5, RIDLE)]
    for i in range(2):
        for d, lab in ((2, "right"), (4, "left")):
            s += _trial(f"dodge_{lab}_{i}", [(0.1, (1, 1, 0, 0)), (0.2, IDLE), (0.35, (1, 1, 0, d))], rest=3.0)
    s += [("end", 2.0, RIDLE)]
    return s


def build_schedule() -> list[tuple[str, float, tuple[int, int, int, int]]]:
    s: list = [("settle", 3.0, IDLE)]
    for i in range(3):
        s += _trial(f"tap_jump_{i}", [(0.1, (1, 1, 0, 0))])
    for i in range(3):
        s += _trial(f"hold_jump_{i}", [(0.4, (1, 1, 0, 0))])
    for i in range(3):
        s += _trial(f"double_jump_{i}", [(0.1, (1, 1, 0, 0)), (0.2, IDLE), (0.1, (1, 1, 0, 0))], rest=3.0)
    for i, d in enumerate((2, 4, 2, 4)):
        lab = {2: "right", 4: "left"}[d]
        s += _trial(f"dodge_{lab}_{i}", [(0.1, (1, 1, 0, 0)), (0.2, (1, 0, 0, d)), (0.1, (1, 1, 0, d))], rest=3.0)
    # boost: forward drive with boost held until well past empty, then idle to see a refill
    s += [("drive_only", 1.5, (2, 0, 0, 0))]
    s += [("drive_boost", 4.5, (2, 0, 1, 0))]
    s += [("refill_watch", 8.0, IDLE)]
    s += [("boost_again", 1.0, (2, 0, 1, 0))]
    s += [("end", 3.0, IDLE)]
    return s


class ScriptedPolicy:
    """Stands in for the trained policy: returns the scheduled action by wall time."""

    def __init__(self, schedule, obs_dim: int, action_dims) -> None:
        self.schedule = schedule
        self.obs_dim = obs_dim
        self.action_dims = tuple(action_dims)
        self.hidden_sizes = ()
        self.t0: float | None = None
        self.log: list[tuple[float, str]] = []
        self.done = False
        self.bridge = None
        self.default_prepress = 1
        self.raw = None
        ends, t = [], 0.0
        for name, dur, _a in schedule:
            t += dur
            ends.append(t)
        self.ends = ends

    def current(self, now: float):
        if self.t0 is None:
            self.t0 = now
        el = now - self.t0
        for (name, _d, a), end in zip(self.schedule, self.ends):
            if el < end:
                return name, a, el
        self.done = True
        return "finished", IDLE, el

    def act(self, batch, rng, greedy=True):
        name, a, el = self.current(time.perf_counter())
        if self.bridge is not None:
            import re
            m = re.search(r"_p(\d+)", name)
            self.bridge.flip_prepress_frames = int(m.group(1)) if m else self.default_prepress
        if not self.log or self.log[-1][1] != name:
            self.log.append((round(el, 3), name))
        n = int(np.asarray(batch).shape[0])
        if a and a[0] == "R":
            _r, sx, sy, j, b = a
            self.raw = (sx, sy, j, b)
            a = (1, j, b, 0)
        else:
            self.raw = None
        acts = np.tile(np.asarray(a, dtype=np.int64), (n, 1))
        z = np.zeros(n)
        return acts, z, z, z


class IdentityNormaliser:
    def normalise(self, x):
        return np.asarray(x, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--i-confirm-offline-exhibition", action="store_true", required=True)
    ap.add_argument("--duration", type=float, default=110.0)
    ap.add_argument("--wait-s", type=float, default=120.0, help="keep retrying until a match is on screen")
    ap.add_argument("--mode", choices=("full", "dodge", "air", "drive"), default="full")
    args = ap.parse_args()

    from live.approved_values import apply_to, load_approved_values
    from live.launcher import LIVE_DECISION_HZ
    from live.launcher_config import load_config
    from live.orientation import orientation_from_config
    from live.policy_runner import LiveMatchConfig, LiveMatchRunner, RunnerFactories
    from live.safe_control import ControlSession
    from types import SimpleNamespace

    saved = load_config()
    orientation, problems = orientation_from_config(
        SimpleNamespace(screen_convention=saved.screen_convention, team=saved.team,
                        own_goal=saved.own_goal, opponent_goal=saved.opponent_goal),
        operator_confirmed=True)
    if problems:
        print("REFUSED: orientation", problems)
        return 3
    approved = load_approved_values()
    print("approvals", approved.explain())
    config = LiveMatchConfig(duration_s=float(args.duration), max_frames=0, warmup_frames=5,
                             expected_checkpoint_sha256=CONTRACT_SHA256, await_foreground=True,
                             field="scfield")
    config.auto_kickoff = True
    config.kickoff_retry_after_expiry = True
    config.decision_hz = LIVE_DECISION_HZ
    config.pause_on_focus_loss = True
    config = apply_to(config, approved)

    deadline = time.time() + float(args.wait_s)
    attempt = 0
    while True:
        attempt += 1
        session = ControlSession(report_dir=ROOT / "live_artifacts")
        atexit.register(session.atexit_fallback)
        runner = LiveMatchRunner(checkpoint=CONTRACT_CHECKPOINT, config=config, live_input=True, greedy=True,
                                 session=session, orientation=orientation,
                                 factories=RunnerFactories(keyboard_listener=False))
        schedule = {"dodge": build_dodge_schedule, "air": build_air_schedule,
                    "drive": build_drive_schedule}.get(args.mode, build_schedule)()
        scripted = ScriptedPolicy(schedule, int(runner.policy.obs_dim), runner.policy.action_dims)
        runner.policy = scripted
        scripted.bridge = runner.action_bridge
        scripted.default_prepress = int(runner.action_bridge.flip_prepress_frames)
        runner.normaliser = IdentityNormaliser()

        # raw controls: the scripted stick / Jump / Boost replace the bridge's intent
        from live.bridge import _control_intent_class
        import live.policy_runner as pr
        ControlIntent = _control_intent_class()
        orig_to_intent = runner.action_bridge.to_intent

        def to_intent(action, heading, jump_held, boost_held):
            intent, diag = orig_to_intent(action, heading, jump_held, boost_held)
            if scripted.raw is not None:
                sx, sy, j, b = scripted.raw
                intent = ControlIntent(steer=float(sx), move_y=float(sy), jump=bool(j), boost=bool(b), release_all=False)
            return intent, diag

        runner.action_bridge.to_intent = to_intent

        # numbers-only instrumentation: car / ball boxes and the HUD boost / jump boxes per frame
        frames: list = []
        last = {"hud": []}
        orig_hud = pr.hud_from_objects
        KEEP = {"boost", "boost_avail", "boost_unavail", "full_tank", "jump_avail", "jump_unavail"}

        def hud_wrap(objects):
            last["hud"] = [[getattr(o, "class_name", ""), [round(float(v), 1) for v in o.bbox]]
                           for o in objects if getattr(o, "class_name", "") in KEEP]
            return orig_hud(objects)

        pr.hud_from_objects = hud_wrap
        orig_build = runner.observation_bridge.build

        def build_wrap(*a, **kw):
            now = time.perf_counter()
            box = lambda b: None if b is None else [round(float(v), 1) for v in b]
            pt = lambda q: None if q is None else [round(float(v), 1) for v in q]
            frames.append([None if scripted.t0 is None else round(now - scripted.t0, 4),
                           box(kw.get("car_bbox")), box(kw.get("ball_bbox")),
                           pt(kw.get("car_px")), pt(kw.get("ball_px")), last["hud"]])
            return orig_build(*a, **kw)

        runner.observation_bridge.build = build_wrap
        total = sum(d for _n, d, _a in schedule)
        print(f"schedule {len(schedule)} segments, {total:.1f} s after the first decision")
        print("Click BlueStacks, then start the offline Exhibition match.")
        try:
            runner.run()
        finally:
            pr.hud_from_objects = orig_hud
            if runner.metrics.frames > 0:
                out = ROOT / "live_artifacts" / "physics_probe"
                out.mkdir(parents=True, exist_ok=True)
                path = out / f"probe_{args.mode}_{time.strftime('%Y%m%d-%H%M%S')}.json"
                payload = {
                    "media_saved": False,
                    "attempt": attempt,
                    "schedule_done": bool(scripted.done),
                    "schedule": [[n, d, list(a)] for n, d, a in schedule],
                    "flip_prepress_frames": int(runner.action_bridge.flip_prepress_frames),
                    "segment_log": scripted.log,
                    "t0_perf": scripted.t0,
                    "frames_columns": ["el_s", "car_bbox", "ball_bbox", "car_px", "ball_px", "hud"],
                    "frames": frames,
                    "metrics": runner.metrics.to_dict(),
                }
                path.write_text(json.dumps(payload, default=str), encoding="utf-8")
                print("written", path, "schedule_done", scripted.done, flush=True)
        if not scripted.done and time.time() < deadline:
            print(f"attempt {attempt}: schedule not finished (frames {runner.metrics.frames}) - retrying", flush=True)
            time.sleep(1.0)
            continue
        break
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
