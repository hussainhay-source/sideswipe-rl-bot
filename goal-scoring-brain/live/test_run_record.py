"""TEST RUN (NO KEYS) calibration-input record, schema v2 (numbers and short
labels only; no image data ever leaves RAM).

v1 columns (unchanged, same positions, so every existing reader still works):
  0 frame_index      1 capture_ts_s     2 viewport_w      3 viewport_h
  4 ref1_box         5 ref2_box         6 ref_boxes_count 7 player_car_box
  8 ball_box         (the tracker's ball box AFTER the false-ball filter;
                      a Kalman estimate, never the raw detection)
v2 adds:
  9  ball_track_id            the tracker's track id (None without a track)
  10 ball_track_status        "measured" | "predicted" | "lost" | "unavailable"
  11 ball_track_age_frames    frames since the track was last measured
  12 ball_detection_confidence  confidence of the YOLO detection that updated
                              the track THIS frame (None unless measured)
  13 ball_box_source          "yolo_detection" (the track was updated by a
                              detection this frame) | "tracker_prediction" | "none"
  14 ball_detection_box       that YOLO detection's raw box (None unless measured)
  15 ball_filter              "kept" | "static" | "overlay_rejected" |
                              "suppressed_overlay_track" | "none"

Status - taken from the tracker, never inferred from box movement:
  measured     bsc.tracking: track.updated (a YOLO detection was associated)
  predicted    bsc.tracking: not updated this frame (Kalman prediction)
  lost         the tracker reports MISSING, or a ball track existed last frame
               and none exists now (the track ended)
  unavailable  no ball track
"""

from __future__ import annotations

from typing import Any, Optional

SCHEMA_V2 = "gsb.calibration_inputs.v2"
#: v3 = v2 + one column: every YOLO detection of the frame (see DETECTION_FIELDS)
SCHEMA_V3 = "gsb.calibration_inputs.v3"
COLUMNS_V1 = ["frame_index", "capture_ts_s", "viewport_w", "viewport_h", "ref1_box", "ref2_box",
              "ref_boxes_count", "player_car_box", "ball_box"]
COLUMNS_V2 = COLUMNS_V1 + ["ball_track_id", "ball_track_status", "ball_track_age_frames",
                           "ball_detection_confidence", "ball_box_source", "ball_detection_box", "ball_filter"]
STATUSES = ("measured", "predicted", "lost", "unavailable")
COLUMNS_V3 = COLUMNS_V2 + ["detections"]
#: one entry of the v3 "detections" column, per YOLO detection BEFORE the false-ball filter
DETECTION_FIELDS = ["class", "confidence", "x1", "y1", "x2", "y2", "ball_filter", "association"]
#   ball_filter:  balls only - "kept" | "static" | "overlay_rejected" (removed before the tracker)
#                 | "unclassified" (the filter did not classify it); None for other classes
#   association:  "ball_track" | "player" | "opponent" - the detection that updated that track
#                 THIS frame (the tracker sets the track's confidence to the associated
#                 detection's confidence exactly); None when unassociated or ambiguous


def _status_text(status: Any) -> str:
    return str(getattr(status, "value", status)).lower()


def _box(box: Any) -> Optional[list[float]]:
    return None if box is None else [round(float(v), 1) for v in box]


def ball_track_columns(*, raw_ball: Any, suppressed: bool, ball_objects: list, filter_status: dict,
                       had_track_before: bool) -> list:
    """The v2 columns 9..15 for one frame.

    raw_ball         the tracker's ball snapshot BEFORE filter_tracking (its real status)
    suppressed       filter_tracking dropped it this frame (a proven overlay track)
    ball_objects     the frame's ball detections AFTER filter_vision (what the tracker got)
    filter_status    {raw box tuple: "kept" | "static" | "overlay"} from the filter this frame
    had_track_before a ball track existed in the previous frame
    """
    any_rejected = "overlay" in filter_status.values()
    if raw_ball is None:
        status = "lost" if had_track_before else "unavailable"
        filt = "overlay_rejected" if any_rejected else "none"
        return [None, status, None, None, "none", None, filt]
    status = _status_text(getattr(raw_ball, "status", "unavailable"))
    if status == "missing":
        status = "lost"
    if status not in STATUSES:
        status = "unavailable"
    tid = getattr(raw_ball, "track_id", None)
    age = getattr(raw_ball, "age_frames", None)
    det_box = det_conf = None
    filt = "suppressed_overlay_track" if suppressed else ("overlay_rejected" if any_rejected else "none")
    if status == "measured":
        source = "yolo_detection"
        conf = getattr(raw_ball, "confidence", None)
        # the tracker sets last_conf to the associated detection's confidence
        # exactly: match on it (never on position)
        match = [o for o in ball_objects if conf is not None and float(getattr(o, "confidence", -1.0)) == float(conf)]
        if len(match) == 1:
            det_box = tuple(float(v) for v in match[0].bbox)
            det_conf = float(match[0].confidence)
            if not suppressed:
                filt = filter_status.get(det_box, filt)
    elif status == "predicted":
        source = "tracker_prediction"
    else:
        source = "none"
    return [None if tid is None else int(tid), status, None if age is None else int(age),
            None if det_conf is None else round(det_conf, 4), source, _box(det_box), filt]


_FILTER_LABEL = {"kept": "kept", "static": "static", "overlay": "overlay_rejected"}


def _measured_conf(track: Any) -> Optional[float]:
    if track is None or _status_text(getattr(track, "status", "")) != "measured":
        return None
    conf = getattr(track, "confidence", None)
    return None if conf is None else float(conf)


def detection_records(*, objects: list, filter_status: dict, ball: Any = None, player: Any = None,
                      opponent: Any = None) -> list:
    """Every YOLO detection of the frame (``objects`` = the detector's output
    BEFORE the false-ball filter), as numbers and short labels - never pixels.

    The association is exact: a measured track's confidence equals the
    confidence of the detection that updated it; if two detections of that
    class share it, nothing is associated (no guessing)."""
    wanted = {"ball_track": ("ball", _measured_conf(ball)),
              "player": ("car", _measured_conf(player)),
              "opponent": ("car", _measured_conf(opponent))}
    out = []
    for o in objects:
        box = getattr(o, "bbox", None)
        if box is None:
            continue
        name = str(getattr(o, "class_name", ""))
        conf = getattr(o, "confidence", None)
        conf = None if conf is None else float(conf)
        key = tuple(float(v) for v in box)
        filt = None
        if name == "ball":
            filt = _FILTER_LABEL.get(filter_status.get(key), "unclassified")
        assoc = None
        for label, (cls, tconf) in wanted.items():
            if cls == name and tconf is not None and conf == tconf:
                same = [x for x in objects if str(getattr(x, "class_name", "")) == cls
                        and getattr(x, "confidence", None) is not None and float(x.confidence) == tconf]
                if len(same) == 1:
                    assoc = label
                break
        out.append([name, None if conf is None else round(conf, 4)] + [round(v, 1) for v in key] + [filt, assoc])
    return out


def detections_of(row: list) -> list[dict]:
    """The v3 detections of a row as dicts ([] for v1/v2 rows)."""
    if len(row) < len(COLUMNS_V3) or row[len(COLUMNS_V2)] is None:
        return []
    return [dict(zip(DETECTION_FIELDS, d)) for d in row[len(COLUMNS_V2)]]


def is_measured_wall_evidence(row: list, viewport_margin_px: float = 3.0) -> bool:
    """May this row serve as wall-contact (position) evidence?  Only a ball
    that the tracker MEASURED this frame from a YOLO detection, with that raw
    detection box present, fully inside the viewport, not an overlay, not a
    suppressed overlay track and not static.  Predicted / stale / lost /
    unavailable rows - and every v1 row (no status) - never are."""
    if len(row) < len(COLUMNS_V2):
        return False
    (_i, ts, vw, vh, _r1, _r2, _n, _car, ball_box, _tid, status, age, _conf, source, det_box, filt) = row[:16]
    if ts is None or ball_box is None or det_box is None:
        return False
    if status != "measured" or source != "yolo_detection" or age != 0 or filt != "kept":
        return False
    m = viewport_margin_px
    x1, y1, x2, y2 = det_box
    return x1 > m and y1 > m and x2 < vw - m and y2 < vh - m
