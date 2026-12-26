"""Run the trained GSB policy in a real BlueStacks Sideswipe match.

Usage (a real match against the game's own bot, Exhibition 1v1, offline)::

    python live/run_live_match.py --live --confirm-offline-bot-match \\
        --confirm-orientation \\
        --checkpoint training_artifacts_v2_cycle4/checkpoints/candidate_best_v2.npz \\
        --duration 60

S7 (audit I-26): ``--checkpoint`` is required (there is no V1 default); the
metrics go to a new timestamped file and an existing file is never
overwritten; ``run_start`` is recorded before the run; ``--navigate`` sends
ADB taps, so it needs ``--authorize-input`` and a typed confirmation.

Only numeric JSON metrics are written.  No image, frame or video is saved.

The run refuses to start unless the operator confirms that the game is in an
**offline** 1v1 match against the game's bot (Exhibition Match).  It never
joins an online playlist.

Key safety (S1, Policy B - see live/safe_control.py): if bot-owned keys are
still held when the run ends and BlueStacks is not in front, the script waits
and asks you to click the BlueStacks window; Ctrl+C stops waiting without
sending any input (exit code 5), a closed BlueStacks window gives exit code 6.
Metrics are written even when the run raises.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
for extra in (str(PROJECT), str(Path(__file__).resolve().parents[2] / "bluestacks-connection")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from live.launcher_config import EXPECTED_SHA256  # noqa: E402
from live.orientation import orientation_from_config  # noqa: E402
from live.policy_runner import LiveMatchConfig, LiveMatchRunner  # noqa: E402
from live.safe_control import (  # noqa: E402
    EXIT_ABANDONED,
    EXIT_ORPHANED,
    ControlSession,
    is_safe_result,
    wait_for_release,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,  # S7 (I-26): no V1 default
        help="the checkpoint to run (required)",
    )
    parser.add_argument("--live", action="store_true", help="enable real keyboard input")
    parser.add_argument(
        "--confirm-offline-bot-match",
        action="store_true",
        help="confirm the game is in an offline 1v1 Exhibition Match against the game bot",
    )
    # S4: the field orientation of this run (see live/orientation.py)
    parser.add_argument(
        "--screen-convention",
        choices=("own_goal_right", "own_goal_left"),
        default=None,
        help="the side of the screen your own goal is on (default: the launcher's saved setting)",
    )
    parser.add_argument(
        "--team",
        choices=("blue", "orange"),
        default=None,
        help="your team colour, recorded only (default: the launcher's saved setting)",
    )
    parser.add_argument(
        "--confirm-orientation",
        action="store_true",
        help="confirm that in THIS match your own goal is on the configured side; you then press "
             "F9 at the kickoff with BlueStacks in front (required with --live)",
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--required-ready-streak", type=int, default=5)
    parser.add_argument("--decision-hz", type=float, default=0.0)
    parser.add_argument(
        "--no-pipeline-capture",
        action="store_true",
        help="disable the threaded capture (serial capture + inference)",
    )
    parser.add_argument("--sampling", action="store_true", help="sample instead of argmax")
    parser.add_argument(
        "--navigate",
        action="store_true",
        help="SENDS INPUT (ADB taps): drive the menus into the offline 1v1 Exhibition Match "
             "before the run; needs --authorize-input and a typed confirmation",
    )
    parser.add_argument(
        "--authorize-input",
        action="store_true",
        help="required by --navigate, which sends ADB taps to the game",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="metrics file (default: a new timestamped file in live_artifacts); never overwritten",
    )
    parser.add_argument(
        "--pending-timeout",
        type=float,
        default=None,
        help="stop waiting for BlueStacks after this many seconds (keys stay held; no input sent)",
    )
    return parser.parse_args(argv)


def resolve_orientation(args: argparse.Namespace):
    """S4: the orientation from the CLI flags, else the launcher's saved
    settings.  Nothing is guessed: a missing convention stays missing."""
    from types import SimpleNamespace

    from live.launcher_config import load_config

    saved = load_config()
    team = args.team or saved.team
    if args.screen_convention is not None:
        source = SimpleNamespace(screen_convention=args.screen_convention, team=team)
    else:
        source = SimpleNamespace(screen_convention=saved.screen_convention, team=team,
                                 own_goal=saved.own_goal, opponent_goal=saved.opponent_goal)
    return orientation_from_config(source, operator_confirmed=bool(args.confirm_orientation))


NAVIGATION_CONFIRM_PHRASE = "SEND NAVIGATION INPUT"


def default_output_path(now: float | None = None) -> Path:
    """S7 (I-26): a new timestamped metrics file per run."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    return PROJECT / "live_artifacts" / f"live_match_metrics_{stamp}.json"


def main(argv: list[str] | None = None, *, input_fn=input) -> int:
    args = parse_args(argv)
    # S7 (I-26): never overwrite earlier evidence.
    if args.output is None:
        args.output = default_output_path()
    if args.output.exists():
        print(f"REFUSED: the output file already exists and is never overwritten: {args.output}",
              file=sys.stderr)
        return 3
    # S7 (I-26): menu navigation sends ADB taps - same authorization as input tests.
    if args.navigate:
        if not args.authorize_input:
            print("REFUSED: --navigate sends input (ADB taps); it needs --authorize-input", file=sys.stderr)
            return 3
        try:
            typed = input_fn(f'--navigate sends input. Type "{NAVIGATION_CONFIRM_PHRASE}" to continue: ')
        except (EOFError, KeyboardInterrupt):
            typed = None
        if (typed or "").strip() != NAVIGATION_CONFIRM_PHRASE:
            print("REFUSED: the navigation confirmation phrase was not typed", file=sys.stderr)
            return 3
    if args.live and not args.confirm_offline_bot_match:
        print(
            "REFUSED: --live requires --confirm-offline-bot-match "
            "(offline 1v1 Exhibition Match against the game bot)",
            file=sys.stderr,
        )
        return 3
    if not args.checkpoint.is_file():
        print(f"checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 3

    # S4: the orientation is resolved and checked before anything else runs.
    orientation, orientation_problems = resolve_orientation(args)
    if args.live and (orientation_problems or not args.confirm_orientation):
        reasons = list(orientation_problems)
        if not args.confirm_orientation:
            reasons.append("--confirm-orientation missing")
        print("REFUSED: --live needs a valid, confirmed orientation: " + "; ".join(reasons), file=sys.stderr)
        return 3

    checkpoint_hash_before = sha256_file(args.checkpoint)
    navigation: dict[str, Any] = {}
    if args.navigate:
        from live.menu import navigate_to_exhibition_match

        navigation = navigate_to_exhibition_match()
        print("navigation", json.dumps(navigation, ensure_ascii=False))
        if not navigation.get("ok"):
            # The menus were not reachable: a match may already be running.
            from live.menu import match_is_running

            running = match_is_running()
            print("match_is_running", running)
            if not running:
                print(
                    "REFUSED: could not reach the offline exhibition match",
                    file=sys.stderr,
                )
                return 4
            navigation = {"ok": True, "already_in_match": True, "steps": navigation.get("steps", [])}
    # S2/S4/S5: the operator-approved values (read only; all or nothing)
    from live.approved_values import apply_to, load_approved_values

    approved = load_approved_values()
    print("approvals", approved.explain())
    # S1: the shared control session exists before the runner starts.
    session = ControlSession(report_dir=PROJECT / "live_artifacts")
    atexit.register(session.atexit_fallback)
    runner = LiveMatchRunner(
        checkpoint=args.checkpoint,
        config=apply_to(LiveMatchConfig(
            duration_s=float(args.duration),
            warmup_frames=int(args.warmup_frames),
            required_ready_streak=int(args.required_ready_streak),
            max_frames=int(args.max_frames),
            decision_hz=float(args.decision_hz),
            pipeline_capture=not bool(args.no_pipeline_capture),
            # S9: with real input, the same expected model as the launcher
            expected_checkpoint_sha256=EXPECTED_SHA256 if args.live else None,
            await_foreground=True,  # this console has the focus when the run starts
        ), approved),
        live_input=bool(args.live),
        greedy=not args.sampling,
        session=session,
        orientation=orientation,
    )
    if args.live:
        # final mission: the kickoff mark is the F9 key (read globally like
        # F10); typing in this console would move the focus off BlueStacks.
        print("Press F9 at the kickoff with BlueStacks in front (opens the orientation evidence window).")
    print("Click the BlueStacks window: the run waits until it is in front (nothing is sent while waiting).")
    run_start = time.strftime("%Y-%m-%d %H:%M:%S")  # S7 (I-26): before the run
    print("run_start", run_start)
    pending_exc: BaseException | None = None
    try:
        runner.run()
    except BaseException as exc:  # noqa: BLE001 - metrics are written, then re-raised
        pending_exc = exc
    metrics = runner.metrics

    def write_metrics(wait_outcome: str | None) -> dict[str, Any]:
        payload = metrics.to_dict()
        payload["checkpoint_sha256_before"] = checkpoint_hash_before
        payload["checkpoint_sha256_after"] = sha256_file(args.checkpoint)
        payload["checkpoint_unchanged"] = (
            checkpoint_hash_before == payload["checkpoint_sha256_after"]
        )
        payload["media_files_written"] = False
        payload["run_start"] = run_start
        payload["metrics_written_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        payload["navigation"] = navigation
        payload["live_input_enabled"] = bool(args.live)
        payload["orientation_config"] = dict(orientation.to_dict(), problems=list(orientation_problems))
        payload["offline_bot_match"] = True
        payload["key_safety"] = (
            None if session.key_safety_result is None else session.key_safety_result.to_dict()
        )
        payload["pending_release_wait"] = wait_outcome
        if pending_exc is not None:
            payload["run_exception"] = {
                "type": type(pending_exc).__name__,
                "message": str(pending_exc),
                "traceback": "".join(
                    traceback.format_exception(type(pending_exc), pending_exc, pending_exc.__traceback__)
                ),
            }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return payload

    payload = write_metrics(None)

    # S1: Policy B pending-release wait on the main thread (no extra thread).
    wait_outcome = "not_needed"
    if not is_safe_result(session.key_safety_result) and session.status().get("owned_keys"):
        wait_outcome = wait_for_release(session, timeout_s=args.pending_timeout)
        payload = write_metrics(wait_outcome)
    if wait_outcome in ("released", "no_keys", "not_needed") and not session.status().get("owned_keys"):
        atexit.unregister(session.atexit_fallback)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"metrics_path {args.output.resolve()}")
    if pending_exc is not None:
        raise pending_exc
    if wait_outcome in ("abandoned_interrupt", "abandoned_timeout", "abandoned"):
        print("KEYS_LEFT_HELD", ", ".join(session.status().get("owned_keys") or []))
        return EXIT_ABANDONED
    if wait_outcome == "orphaned":
        print("KEYS_ORPHANED", ", ".join(session.status().get("owned_keys") or []))
        return EXIT_ORPHANED
    if metrics.f10_stop:
        print("STOPPED_BY_F10")
    if metrics.aborted:
        print("ABORTED", metrics.abort_reason)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
