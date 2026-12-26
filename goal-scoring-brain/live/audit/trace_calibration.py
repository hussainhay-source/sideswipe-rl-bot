"""No-input, RAM-only live calibration/vision trace. Never sends keys or starts a match."""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BLUESTACKS = Path(str(Path(__file__).resolve().parents[3] / "bluestacks-connection"))
if str(BLUESTACKS) not in sys.path:
    sys.path.insert(0, str(BLUESTACKS))

from live.bridge import ObservationBridge, hud_from_objects  # noqa: E402

OUTPUT = ROOT / "live_artifacts" / "calibration_trace.json"


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "mean": round(sum(values) / len(values), 4),
        "p50": round(ordered[len(ordered) // 2], 4),
        "p95": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _span(ref1: list[float], ref2: list[float]) -> float | None:
    if len(ref1) != 1 or len(ref2) != 1:
        return None
    a = ref1[0]
    b = ref2[0]
    ax = (a[0] + a[2]) / 2.0
    ay = (a[1] + a[3]) / 2.0
    bx = (b[0] + b[2]) / 2.0
    by = (b[1] + b[3]) / 2.0
    return round(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5, 4)


def run(seconds: float) -> dict:
    from bsc.capture import PrintWindowSource
    from bsc.config import TRACKER_CORE
    from bsc.tracking import ExistingTrackerAdapter
    from bsc.vision import YoloDetector

    source = PrintWindowSource()
    source.open()
    detector = YoloDetector(device=0)
    tracker = ExistingTrackerAdapter(
        width=int(source.viewport.width),
        height=int(source.viewport.height),
        tracker_core_path=TRACKER_CORE,
    )
    bridge = ObservationBridge("blue")
    frames: queue.Queue = queue.Queue(maxsize=2)
    stop = threading.Event()
    capture_errors: list[str] = []
    dropped = 0
    order_errors = 0
    duplicates = 0
    capture_read_ms: list[float] = []
    capture_arrival_ms: list[float] = []
    last_index: int | None = None
    last_signature: tuple | None = None
    records: list[dict] = []
    started = time.perf_counter()
    lost_streak = 0

    def capture_loop() -> None:
        nonlocal dropped, order_errors, duplicates, last_index, last_signature
        while not stop.is_set():
            try:
                read_started = time.perf_counter()
                packet = source.read()
                read_ms = (time.perf_counter() - read_started) * 1000.0
            except Exception as exc:  # noqa: BLE001
                capture_errors.append(repr(exc))
                return
            if packet is None:
                return
            capture_read_ms.append(round(read_ms, 4))
            capture_arrival_ms.append(round((packet.timestamp_s - read_started) * 1000.0, 4))
            index = int(packet.frame_index)
            signature = (index, round(float(packet.timestamp_s), 6))
            if last_index is not None and index <= last_index:
                order_errors += 1
            if last_signature is not None and signature == last_signature:
                duplicates += 1
            last_index = index
            last_signature = signature
            try:
                frames.put_nowait((packet, read_ms))
            except queue.Full:
                dropped += 1
                try:
                    frames.get_nowait()
                    frames.put_nowait((packet, read_ms))
                except queue.Empty:
                    return

    thread = threading.Thread(target=capture_loop, daemon=True)
    thread.start()
    try:
        while time.perf_counter() - started < seconds:
            try:
                packet, read_ms = frames.get(timeout=0.25)
            except queue.Empty:
                continue
            capture_done = time.perf_counter()
            packet_ts = float(packet.timestamp_s)
            queue_age_ms = (capture_done - packet_ts) * 1000.0
            vision_started = time.perf_counter()
            vision = detector.infer(packet)
            vision_ms = (time.perf_counter() - vision_started) * 1000.0
            tracking = tracker.update(vision)
            hud = hud_from_objects(list(vision.objects))
            ball = tracking.ball
            player = tracking.player
            opponent = tracking.opponent
            ball_ok = bool(ball and ball.present)
            player_ok = bool(player and player.present)
            if not (ball_ok and player_ok):
                lost_streak += 1
            else:
                lost_streak = 0
            ball_px = ball.center_px if ball_ok and ball else None
            car_px = player.center_px if player_ok and player else None
            opp_px = opponent.center_px if opponent and opponent.present else None
            observation, diagnostics = bridge.build(
                ball_px=ball_px,
                car_px=car_px,
                opponent_px=opp_px,
                ball_bbox=ball.bbox if ball_ok and ball else None,
                car_bbox=player.bbox if player_ok and player else None,
                hud=hud,
                now_s=capture_done,
                frame_height=int(packet.height),
                elapsed_s=capture_done - started,
                max_steps=max(1, int(seconds * 30)),
            )
            cal = diagnostics["calibration"]
            ref1 = [list(map(float, b)) for b in hud.ref1_boxes]
            ref2 = [list(map(float, b)) for b in hud.ref2_boxes]
            scene = (
                "arena_candidate_unverified"
                if hud.ball_count >= 1 and hud.car_count >= 1
                else "unknown_or_menu"
            )
            calibration = bridge.calibration
            ball_cm = diagnostics.get("ball_cm")
            records.append(
                {
                    "seq": len(records),
                    "frame_index": int(packet.frame_index),
                    "packet_timestamp_s": packet_ts,
                    "capture_timestamp_s": round(capture_done, 4),
                    "frame_queue_age_ms": round(queue_age_ms, 4),
                    "capture_read_ms": round(read_ms, 4),
                    "capture_timestamp_note": "PrintWindow PC arrival; no compositor timestamp",
                    "vision_ms": round(vision_ms, 4),
                    "ref1_boxes_count": len(ref1),
                    "ref1_boxes": ref1,
                    "ref2_boxes_count": len(ref2),
                    "ref2_boxes": ref2,
                    "ref_identity_ok": bool(cal.get("ref_identity_ok", False)),
                    "ref_identity_error": cal.get("ref_identity_error", ""),
                    "span_px": _span(ref1, ref2),
                    "scale": cal.get("scale_cm_per_px", 0.0),
                    "scale_source": cal.get("scale_source", "none"),
                    "scale_samples_count": cal.get("scale_samples_count", 0),
                    "ref_scale_samples_count": cal.get("ref_scale_samples_count", 0),
                    "fallback_scale_samples_count": cal.get("fallback_scale_samples_count", 0),
                    "origin": cal.get("origin_x_px", 0.0),
                    "ground": cal.get("ground_y_px", 0.0),
                    "plausible": bool(calibration.valid and calibration.plausible(ball_cm)),
                    "calibration_valid": bool(diagnostics.get("calibration_valid", False)),
                    "invalid_reason": cal.get("invalid_reason", "") or ("" if diagnostics.get("calibration_valid") else "calibration_invalid"),
                    "ball_detection_count": int(hud.ball_count),
                    "car_detection_count": int(hud.car_count),
                    "player_present": player_ok,
                    "player_track_id": int(player.track_id) if player_ok and player else None,
                    "player_track_key": player.track_key if player_ok and player else None,
                    "player_tracking_status": str(player.status) if player_ok and player else "missing",
                    "opponent_present": bool(opponent and opponent.present),
                    "player_opponent_same": bool(tracking.player_opponent_same),
                    "all_car_ids": list(tracking.all_car_ids),
                    "tracking_ms": round(float(tracking.tracking_ms), 4),
                    "detection_count": int(tracking.detection_count),
                    "lost_streak": lost_streak,
                    "scene_classification": scene,
                }
            )
    finally:
        stop.set()
        thread.join(timeout=1.0)
        source.close()

    frame_indices = [r["frame_index"] for r in records]
    valid = [r["calibration_valid"] for r in records]
    spans = [r["span_px"] for r in records if isinstance(r["span_px"], (int, float))]
    scales = [float(r["scale"]) for r in records]
    ref1_stable = all(r["ref1_boxes_count"] == 1 for r in records) if records else False
    ref2_stable = all(r["ref2_boxes_count"] == 1 for r in records) if records else False
    payload = {
        "schema": "gsb.no_input_calibration_trace.v1",
        "no_input": True,
        "no_policy_runner": True,
        "no_send_input": True,
        "no_match": True,
        "no_media": True,
        "seconds": seconds,
        "records": records,
        "capture": {
            "capture_read_ms": _stats(capture_read_ms),
            "capture_arrival_ms": _stats(capture_arrival_ms),
            "queue_age_ms": _stats([r["frame_queue_age_ms"] for r in records]),
            "dropped": dropped,
            "order_errors": order_errors,
            "duplicates": duplicates,
            "capture_errors": capture_errors,
        },
        "frame_order": {
            "monotonic_observed": not order_errors,
            "order_errors": order_errors,
            "duplicates": duplicates,
            "frame_index_first": frame_indices[0] if frame_indices else None,
            "frame_index_last": frame_indices[-1] if frame_indices else None,
        },
        "calibration": {
            "frames": len(records),
            "calibration_valid_frames": sum(1 for v in valid if v),
            "calibration_valid_fraction": round(sum(1 for v in valid if v) / max(1, len(valid)), 4),
            "ref1_ref2_both_exactly_one_fraction": round(
                sum(1 for r in records if r["ref1_boxes_count"] == 1 and r["ref2_boxes_count"] == 1) / max(1, len(records)), 4
            ),
            "ref1_stable": ref1_stable,
            "ref2_stable": ref2_stable,
            "span_min": round(min(spans), 4) if spans else None,
            "span_max": round(max(spans), 4) if spans else None,
            "scale_min": round(min(scales), 4) if scales else None,
            "scale_max": round(max(scales), 4) if scales else None,
            "scale_sources": {name: sum(1 for r in records if r["scale_source"] == name) for name in sorted({r["scale_source"] for r in records})},
            "max_lost_streak": max((r["lost_streak"] for r in records), default=0),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    payload = run(float(args.seconds))
    print(json.dumps({k: payload[k] for k in ("capture", "frame_order", "calibration")}, indent=2, ensure_ascii=False))
    print("no_input", payload["no_input"], "no_send_input", payload["no_send_input"], "no_match", payload["no_match"])
    print("written", OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
