"""GSB Observe-only: numeric observation of a live offline exhibition.

    python live/observe_only.py --duration 600

WHAT IT DOES
  Captures the BlueStacks game image (PrintWindow, RAM only), runs the YOLO
  detector and the tracker, and writes one numeric JSON line per frame:
  timestamps, stage durations, queue age, viewport, marker boxes and the
  genuine ref1->ref2 span, ball / player / opponent track state and pixel
  positions.  The operator presses F9 at each kickoff while playing (the key
  state is READ with GetAsyncKeyState, like the live F10 stop key; BlueStacks
  keeps the focus and nothing is sent), or types "k" + Enter in this console,
  and "q" + Enter (or Ctrl+C) to stop.  ``live/observe_analysis.py`` turns the
  file into the evidence for the S2 / S4 / S5 approvals.

WHAT IT CAN NEVER DO (by construction; tested in tests/test_final_observe_only.py)
  * It imports no input-capable module: not live.safe_control, not
    live.policy_runner, not bsc.controller, not bsc.winfocus, not the menu
    navigator, not the preflight input tests.  No key controller, no input
    backend, no ControlSession is ever constructed.
  * It loads no checkpoint and runs no policy: there is no action to send.
  * It never changes the foreground window and never navigates BlueStacks.
  * It never saves an image, frame, crop or video: only numbers and short
    diagnostic strings are written; the frame array never leaves RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BLUESTACKS = Path(__file__).resolve().parents[2] / "bluestacks-connection"
if str(BLUESTACKS) not in sys.path:
    sys.path.append(str(BLUESTACKS))

from live.bridge import SceneCalibration, hud_from_objects  # noqa: E402  (pure functions / constants)

#: modules that can send input or change focus; never imported here (checked
#: at start and by the tests)
FORBIDDEN_MODULES = (
    "live.safe_control", "live.policy_runner", "live.launcher", "live.run_live_match",
    "live.menu", "live.preflight.input_tests", "bsc.controller", "bsc.winfocus",
)
SCHEMA = "gsb.observe_only.v1"
REF_SPAN_CM = SceneCalibration.REF_SPAN_CM
MIN_SCALE, MAX_SCALE = SceneCalibration.MIN_SCALE_CM_PER_PX, SceneCalibration.MAX_SCALE_CM_PER_PX
MIN_REF_SPAN_PX = 20.0


@dataclass
class ObserveFactories:
    """Injection points (tests use fakes); ``None`` = the real component."""

    source: Optional[Callable[[], Any]] = None
    detector: Optional[Callable[[], Any]] = None
    tracker: Optional[Callable[[int, int], Any]] = None
    clock: Optional[Callable[[], float]] = None
    #: the kickoff hotkey state (default: F9 read with GetAsyncKeyState)
    hotkey: Optional[Callable[[], bool]] = None


VK_F9 = 0x78


def f9_down() -> bool:
    """Read the global F9 state (read-only, never sends anything); any
    failure reads as "not pressed"."""
    try:
        import ctypes

        return bool(ctypes.windll.user32.GetAsyncKeyState(VK_F9) & 0x8000)
    except Exception:  # noqa: BLE001
        return False


def _resolve(f: Optional[ObserveFactories]) -> ObserveFactories:
    f = f or ObserveFactories()
    source, detector, tracker = f.source, f.detector, f.tracker
    if source is None:
        from bsc.capture import PrintWindowSource as source  # noqa: N813 - capture only
    if detector is None:
        from bsc.vision import YoloDetector

        def detector() -> Any:
            return YoloDetector(device=0)
    if tracker is None:
        from bsc.config import TRACKER_CORE
        from bsc.tracking import ExistingTrackerAdapter

        def tracker(width: int, height: int) -> Any:
            return ExistingTrackerAdapter(width=width, height=height, tracker_core_path=TRACKER_CORE)
    return ObserveFactories(source=source, detector=detector, tracker=tracker, clock=f.clock or time.perf_counter,
                            hotkey=f.hotkey or f9_down)


def assert_no_input_modules() -> None:
    loaded = [m for m in FORBIDDEN_MODULES if m in sys.modules]
    if loaded:
        raise RuntimeError(f"observe-only refuses to run with input-capable modules loaded: {loaded}")


# ---------------------------------------------------------------------------
def _r(v: Any, n: int = 2) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, n) if math.isfinite(f) else None


def _box(b: Any) -> Optional[list]:
    return None if b is None else [_r(x, 1) for x in b]


def _centre(b: Any) -> tuple[float, float]:
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def _track(snap: Any) -> Optional[dict[str, Any]]:
    if snap is None:
        return None
    status = getattr(snap, "status", None)
    bbox = getattr(snap, "bbox", None)
    c = getattr(snap, "center_px", None) or (_centre(bbox) if bbox is not None else None)
    return {
        "present": bool(getattr(snap, "present", False)),
        "status": str(getattr(status, "value", status)) if status is not None else None,
        "age_frames": getattr(snap, "age_frames", None),
        "hits": getattr(snap, "hits", None),
        "track_id": getattr(snap, "track_id", None),
        "cx": _r(c[0], 1) if c else None,
        "cy": _r(c[1], 1) if c else None,
        "w": _r(float(bbox[2]) - float(bbox[0]), 1) if bbox is not None else None,
        "h": _r(float(bbox[3]) - float(bbox[1]), 1) if bbox is not None else None,
    }


def frame_record(*, index: int, frame_index: Any, ts: Any, now: float, read_ms: Any, vision_ms: float,
                 tracking_ms: float, viewport: tuple[int, int], objects: list, tracking: Any) -> dict[str, Any]:
    """One numeric record (no image data)."""
    counts: dict[str, int] = {}
    for o in objects:
        name = str(getattr(o, "class_name", ""))
        counts[name] = counts.get(name, 0) + 1
    hud = hud_from_objects(objects)
    rec: dict[str, Any] = {
        "type": "frame", "i": index, "frame_index": frame_index, "t": _r(now, 6), "ts": _r(ts, 6),
        "queue_age_ms": _r((now - float(ts)) * 1000.0) if _r(ts, 6) is not None else None,
        "read_ms": _r(read_ms), "vision_ms": _r(vision_ms), "tracking_ms": _r(tracking_ms),
        "vw": int(viewport[0]), "vh": int(viewport[1]), "counts": counts,
        "ref1": [_box(b) for b in hud.ref1_boxes], "ref2": [_box(b) for b in hud.ref2_boxes],
        "goals": [_box(b) for b in hud.goal_boxes],
        "boost_available": hud.boost_available, "jump_available": hud.jump_available,
    }
    if len(hud.ref1_boxes) == 1 and len(hud.ref2_boxes) == 1:
        (x1, y1), (x2, y2) = _centre(hud.ref1_boxes[0]), _centre(hud.ref2_boxes[0])
        span = math.hypot(x2 - x1, y2 - y1)
        scale = REF_SPAN_CM / span if span > 0 else None
        rec["pair"] = {"span_px": _r(span), "scale": _r(scale, 5),
                       "plausible": bool(span > MIN_REF_SPAN_PX and scale is not None and MIN_SCALE <= scale <= MAX_SCALE),
                       "ref1_cx": _r(x1, 1)}
    if tracking is not None:
        rec["ball"] = _track(getattr(tracking, "ball", None))
        rec["player"] = _track(getattr(tracking, "player", None))
        rec["opponent"] = _track(getattr(tracking, "opponent", None))
        rec["player_opponent_same"] = bool(getattr(tracking, "player_opponent_same", False))
    return rec


# ---------------------------------------------------------------------------
def run_observation(*, out_path: Path, max_seconds: float, commands: "queue.Queue[str]",
                    factories: Optional[ObserveFactories] = None, pipeline: bool = True,
                    stop_event: Optional[threading.Event] = None,
                    log: Callable[[str], None] = print) -> dict[str, Any]:
    """Observe until "q", stop_event, max_seconds or a capture error.  Writes
    JSON lines to ``out_path`` (must not exist).  Returns the summary."""
    assert_no_input_modules()
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = _resolve(factories)
    clock = f.clock
    stop_event = stop_event or threading.Event()
    summary: dict[str, Any] = {"type": "summary", "frames": 0, "kickoffs": 0, "stop_reason": None,
                               "capture_errors": 0, "viewport_changes": 0}
    source = None
    capture_thread = None
    capture_stop = threading.Event()

    with out_path.open("x", encoding="utf-8") as out:
        def write(rec: dict[str, Any]) -> None:
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()

        write({"type": "meta", "schema": SCHEMA, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "pipeline": bool(pipeline), "max_seconds": max_seconds, "media_saved": False,
               "input_possible": False, "policy_loaded": False})
        try:
            t0 = clock()
            source = f.source()
            source.open()
            vp = source.viewport
            viewport = (int(vp.width), int(vp.height))
            write({"type": "event", "event": "capture_open", "t": _r(clock(), 6), "vw": viewport[0], "vh": viewport[1],
                   "open_ms": _r((clock() - t0) * 1000.0)})
            t1 = clock()
            detector = f.detector()
            load_ms = (clock() - t1) * 1000.0
            write({"type": "event", "event": "detector_loaded", "t": _r(clock(), 6), "load_ms": _r(load_ms),
                   "model_load_ms": _r(getattr(detector, "model_load_ms", None))})
            # cold first inference (the runner's warm-up, measured)
            t2 = clock()
            warm = source.read()
            read_ms = (clock() - t2) * 1000.0
            if warm is None:
                raise RuntimeError("no frame for the cold inference")
            t3 = clock()
            detector.infer(warm)
            write({"type": "event", "event": "cold_inference", "t": _r(clock(), 6), "read_ms": _r(read_ms),
                   "cold_ms": _r((clock() - t3) * 1000.0), "frame_index": getattr(warm, "frame_index", None)})
            tracker = f.tracker(*viewport)

            frames: "queue.Queue[tuple[Any, float]]" = queue.Queue(maxsize=2)
            capture_failed: list[str] = []

            def capture_loop() -> None:
                try:
                    while not capture_stop.is_set() and not stop_event.is_set():
                        rs = clock()
                        pkt = source.read()
                        rms = (clock() - rs) * 1000.0
                        if pkt is None:
                            raise RuntimeError("the capture source returned no frame")
                        try:
                            frames.put_nowait((pkt, rms))
                        except queue.Full:
                            try:
                                frames.get_nowait()
                                frames.put_nowait((pkt, rms))
                            except (queue.Empty, queue.Full):
                                pass
                except BaseException as exc:  # noqa: BLE001 - reported, the loop stops
                    capture_failed.append(f"{type(exc).__name__}: {exc}")

            if pipeline:
                capture_thread = threading.Thread(target=capture_loop, name="gsb-observe-capture", daemon=True)
                capture_thread.start()
            started = clock()
            index = 0
            hotkey = f.hotkey
            hotkey_was_down = bool(hotkey())  # a key held at the start is not a press

            def mark(via: str) -> None:
                summary["kickoffs"] += 1
                write({"type": "kickoff", "t": _r(clock(), 6), "next_i": index + 1, "via": via})
                log(f"[OBSERVE] kickoff #{summary['kickoffs']} marked ({via})")

            while True:
                hotkey_now = bool(hotkey())
                if hotkey_now and not hotkey_was_down:
                    mark("f9")
                hotkey_was_down = hotkey_now
                while True:  # operator commands (console)
                    try:
                        cmd = commands.get_nowait().strip().lower()
                    except queue.Empty:
                        break
                    if cmd in ("k", "kickoff"):
                        mark("console")
                    elif cmd in ("q", "quit", "stop"):
                        stop_event.set()
                if stop_event.is_set():
                    summary["stop_reason"] = summary["stop_reason"] or "operator"
                    break
                if clock() - started >= max_seconds:
                    summary["stop_reason"] = "max_seconds"
                    break
                if pipeline:
                    if capture_failed:
                        summary["capture_errors"] += 1
                        summary["stop_reason"] = "capture_error:" + capture_failed[0]
                        break
                    try:
                        pkt, rms = frames.get(timeout=0.25)
                    except queue.Empty:
                        write({"type": "event", "event": "no_frame_0.25s", "t": _r(clock(), 6)})
                        continue
                else:
                    try:
                        rs = clock()
                        pkt = source.read()
                        rms = (clock() - rs) * 1000.0
                    except Exception as exc:  # noqa: BLE001
                        summary["capture_errors"] += 1
                        summary["stop_reason"] = f"capture_error:{type(exc).__name__}: {exc}"
                        break
                    if pkt is None:
                        summary["stop_reason"] = "capture_error:no frame"
                        break
                now = clock()
                vp = source.viewport
                current = (int(vp.width), int(vp.height))
                if current != viewport:
                    summary["viewport_changes"] += 1
                    write({"type": "event", "event": "viewport_change", "t": _r(now, 6), "from": list(viewport),
                           "to": list(current)})
                    viewport = current
                    tracker = f.tracker(*viewport)  # the runner's tracker is per viewport too
                v0 = clock()
                vision = detector.infer(pkt)
                v1 = clock()
                try:
                    tracking = tracker.update(vision)
                    tracking_error = None
                except Exception as exc:  # noqa: BLE001 - recorded, observation continues
                    tracking, tracking_error = None, f"{type(exc).__name__}: {exc}"
                v2 = clock()
                index += 1
                rec = frame_record(index=index, frame_index=getattr(pkt, "frame_index", None),
                                   ts=getattr(pkt, "timestamp_s", None), now=now, read_ms=rms,
                                   vision_ms=(v1 - v0) * 1000.0, tracking_ms=(v2 - v1) * 1000.0,
                                   viewport=viewport, objects=list(getattr(vision, "objects", ())), tracking=tracking)
                if tracking_error:
                    rec["tracking_error"] = tracking_error
                write(rec)
                summary["frames"] = index
        except KeyboardInterrupt:
            summary["stop_reason"] = "ctrl_c"
        except Exception as exc:  # noqa: BLE001 - observation ends, reported
            summary["stop_reason"] = summary["stop_reason"] or f"error:{type(exc).__name__}: {exc}"
        finally:
            capture_stop.set()
            if capture_thread is not None:
                capture_thread.join(timeout=2.0)
            if source is not None:
                try:
                    source.close()
                except Exception:  # noqa: BLE001
                    pass
            summary["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            write(summary)
    return summary


def default_out_path() -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return ROOT / "live_artifacts" / "observations" / f"observe_{stamp}.jsonl"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration", type=float, default=600.0, help="stop after this many seconds (default 600)")
    parser.add_argument("--out", type=Path, default=None, help="numeric JSONL output (never overwritten)")
    parser.add_argument("--no-pipeline", action="store_true", help="read and infer serially (no capture thread)")
    args = parser.parse_args(argv)
    out = args.out or default_out_path()
    if out.exists():
        print(f"REFUSED: {out} exists (never overwritten)", file=sys.stderr)
        return 3
    commands: "queue.Queue[str]" = queue.Queue()

    def console() -> None:
        for line in sys.stdin:
            commands.put(line)

    threading.Thread(target=console, name="gsb-observe-console", daemon=True).start()
    print("GSB OBSERVE-ONLY - no input is ever sent; no image is saved.")
    print("Press F9 at each kickoff (BlueStacks can stay in front); or type  k + Enter  here.")
    print("Type  q + Enter  here (or Ctrl+C) to stop.")
    print(f"Writing {out}")
    summary = run_observation(out_path=out, max_seconds=float(args.duration), commands=commands,
                              pipeline=not args.no_pipeline)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
