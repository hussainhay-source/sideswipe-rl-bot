"""Independent multi-object tracking core for Sideswipe YOLO detections.

No YOLO inference, training, image I/O, or media writing occurs here. The
module consumes numeric detections and produces numeric track states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Geometry / assignment helpers
# ---------------------------------------------------------------------------


def bbox_center_size(bbox: Iterable[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, x2 - x1), max(1.0, y2 - y1))


def bbox_from_center_size(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    w = max(1.0, float(w))
    h = max(1.0, float(h))
    return (float(cx - w / 2.0), float(cy - h / 2.0), float(cx + w / 2.0), float(cy + h / 2.0))


def center_of(bbox: Iterable[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def hungarian(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Hungarian minimum-cost assignment for a rectangular matrix.

    Returns (row, col) pairs. Unassigned rows/cols are omitted. This is the
    standard O(n^2 m) potential implementation (e-maxx), not a greedy fallback.
    """
    n = len(cost)
    if n == 0:
        return []
    m = len(cost[0]) if cost else 0
    if m == 0:
        return []

    transposed = False
    if n > m:
        cost = [[float(cost[i][j]) for i in range(n)] for j in range(m)]
        n, m = m, n
        transposed = True

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = float(cost[i0 - 1][j - 1]) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] != 0:
            row = p[j] - 1
            col = j - 1
            pairs.append((col, row) if transposed else (row, col))
    return pairs


# ---------------------------------------------------------------------------
# Kalman filter and track
# ---------------------------------------------------------------------------


class KalmanBoxFilter:
    """Constant-velocity Kalman filter over [cx, cy, w, h, vx, vy]."""

    def __init__(self, bbox: Iterable[float], conf: float):
        cx, cy, w, h = bbox_center_size(bbox)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0], dtype=float)
        self.F = np.eye(6, dtype=float)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.H = np.zeros((4, 6), dtype=float)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 100.0, 100.0])
        # Position and size noise per frame; velocity noise is intentionally
        # modest so a few missed frames do not cause an explosive prediction.
        self.Q = np.diag([2.0, 2.0, 2.0, 2.0, 1.0, 1.0])
        self.last_conf = float(conf)

    @staticmethod
    def measurement_cov(bbox: Iterable[float], conf: float) -> np.ndarray:
        _, _, w, h = bbox_center_size(bbox)
        conf = max(0.25, min(1.0, float(conf)))
        # Pixels; larger boxes and lower confidence get more measurement noise.
        sigma_xy = (2.0 + 0.025 * max(w, h)) / math.sqrt(conf)
        sigma_wh = (2.5 + 0.035 * max(w, h)) / math.sqrt(conf)
        return np.diag([sigma_xy**2, sigma_xy**2, sigma_wh**2, sigma_wh**2])

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])

    def bbox(self) -> tuple[float, float, float, float]:
        return bbox_from_center_size(self.x[0], self.x[1], self.x[2], self.x[3])

    def measurement_z(self, bbox: Iterable[float]) -> np.ndarray:
        return np.array(bbox_center_size(bbox), dtype=float)

    def mahalanobis(self, bbox: Iterable[float], conf: float) -> tuple[float, float]:
        z = self.measurement_z(bbox)
        r = self.measurement_cov(bbox, conf)
        s = self.H @ self.P @ self.H.T + r
        s = s + np.eye(4) * 1e-6
        d = z - self.H @ self.x
        try:
            d2 = float(d.T @ np.linalg.solve(s, d))
        except np.linalg.LinAlgError:
            d2 = float("inf")
        return d2, iou(self.bbox(), bbox)

    def update(self, bbox: Iterable[float], conf: float) -> None:
        z = self.measurement_z(bbox)
        r = self.measurement_cov(bbox, conf)
        s = self.H @ self.P @ self.H.T + r
        try:
            k = self.P @ self.H.T @ np.linalg.inv(s)
        except np.linalg.LinAlgError:
            k = self.P @ self.H.T @ np.linalg.pinv(s)
        self.x = self.x + k @ (z - self.H @ self.x)
        self.P = (np.eye(6) - k @ self.H) @ self.P
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        self.last_conf = float(conf)


@dataclass
class Detection:
    cls: int
    conf: float
    bbox: tuple[float, float, float, float]


def deduplicate_detections(
    detections: list[Detection],
    width: float,
    iou_threshold: float = 0.50,
    center_threshold: float = 0.02,
    size_ratio_max: float = 1.70,
) -> tuple[list[Detection], list[Detection]]:
    """Suppress near-identical boxes before association.

    The raw detector occasionally emits duplicate car boxes at one frame. Those
    boxes are not independent objects and would otherwise steal a track from the
    real car and create a phantom track. The suppression is deliberately
    conservative: strong IoU, or a very small normalized center distance with a
    similar box size. Ball duplicates are usually spatially separated and are
    therefore kept unless they overlap strongly.
    """
    if not detections:
        return [], []

    ordered = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    dropped: list[Detection] = []
    for det in ordered:
        duplicate = False
        for other in kept:
            if det.cls == 4:
                if iou(det.bbox, other.bbox) >= iou_threshold:
                    duplicate = True
                    break
                dcx, dcy = center_of(det.bbox)
                ocx, ocy = center_of(other.bbox)
                center_dist = math.hypot(dcx - ocx, dcy - ocy) / float(width)
                dw, dh = det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1]
                ow, oh = other.bbox[2] - other.bbox[0], other.bbox[3] - other.bbox[1]
                if min(dw, dh, ow, oh) > 0:
                    size_ratio = max(dw / ow, ow / dw, dh / oh, oh / dh)
                    if center_dist <= center_threshold and size_ratio <= size_ratio_max:
                        duplicate = True
                        break
                    # A low-confidence near box is a detector duplicate even when
                    # its height differs enough to fail the size-ratio check.
                    if center_dist <= 0.03 and det.conf < 0.50 and other.conf >= 0.60:
                        duplicate = True
                        break
            elif det.cls == 0:
                if iou(det.bbox, other.bbox) >= 0.70:
                    duplicate = True
                    break
        if duplicate:
            dropped.append(det)
        else:
            kept.append(det)
    return kept, dropped


@dataclass
class TrackerConfig:
    gate_base: float
    gate_cap: float
    max_age: int
    min_hits: int = 2
    size_ratio_max: float = 2.5
    chi2_gate: float = 16.0
    gate_growth_per_miss: float = 0.02


class Track:
    def __init__(self, track_id: int, cls: int, det: Detection, frame: int, cfg: TrackerConfig):
        self.id = track_id
        self.cls = cls
        self.kf = KalmanBoxFilter(det.bbox, det.conf)
        self.cfg = cfg
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.first_frame = frame
        self.last_frame = frame
        self.last_conf = float(det.conf)
        self.updated = True
        self.confirmed = False
        self.deleted_frame: int | None = None
        self.roles: set[str] = set()
        self.history: list[dict] = []

    def predict(self) -> None:
        self.age += 1
        self.time_since_update += 1
        self.updated = False
        self.kf.predict()

    def update(self, det: Detection, frame: int) -> None:
        self.kf.update(det.bbox, det.conf)
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame
        self.last_conf = float(det.conf)
        self.updated = True
        if self.hits >= self.cfg.min_hits:
            self.confirmed = True

    def bbox(self) -> tuple[float, float, float, float]:
        return self.kf.bbox()

    def active(self) -> bool:
        return self.time_since_update <= self.cfg.max_age and self.deleted_frame is None

    def phantom(self) -> bool:
        return not self.confirmed


class MultiObjectTracker:
    def __init__(self, cls: int, config: TrackerConfig, width: int):
        self.cls = cls
        self.config = config
        self.width = float(width)
        self.next_id = 1
        self.active_tracks: list[Track] = []
        self.all_tracks: list[Track] = []
        self.stats = {
            "detections": 0,
            "matched": 0,
            "unmatched": 0,
            "created": 0,
            "deleted": 0,
        }

    def _new_track(self, det: Detection, frame: int) -> Track:
        track = Track(self.next_id, self.cls, det, frame, self.config)
        self.next_id += 1
        self.active_tracks.append(track)
        self.all_tracks.append(track)
        self.stats["created"] += 1
        return track

    def _cost(self, track: Track, det: Detection) -> float:
        gate = min(
            self.config.gate_cap,
            self.config.gate_base + self.config.gate_growth_per_miss * max(0, track.time_since_update),
        )
        pcx, pcy = center_of(track.bbox())
        dcx, dcy = center_of(det.bbox)
        center_dist = math.hypot(dcx - pcx, dcy - pcy) / self.width
        if center_dist > gate:
            return 1e6

        pw, ph = track.bbox()[2] - track.bbox()[0], track.bbox()[3] - track.bbox()[1]
        dw, dh = det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1]
        if min(pw, ph, dw, dh) <= 0:
            return 1e6
        size_ratio = max(dw / pw, pw / dw, dh / ph, ph / dh)
        if size_ratio > self.config.size_ratio_max:
            return 1e6

        d2, overlap = track.kf.mahalanobis(det.bbox, det.conf)
        if not math.isfinite(d2) or d2 > self.config.chi2_gate:
            return 1e6

        return (
            0.55 * (center_dist / max(gate, 1e-6))
            + 0.35 * (1.0 - overlap)
            + 0.10 * min(1.0, abs(math.log(size_ratio)))
            + 0.05 * (1.0 - max(0.0, min(1.0, det.conf)))
        )

    def step(self, detections: list[Detection], frame: int) -> dict:
        for track in self.active_tracks:
            track.predict()

        # Association matrix: tracks x detections.
        cost_matrix: list[list[float]] = []
        for track in self.active_tracks:
            cost_matrix.append([self._cost(track, det) for det in detections])

        assignments: list[tuple[int, int]] = []
        if self.active_tracks and detections:
            raw_pairs = hungarian(cost_matrix)
            for row, col in raw_pairs:
                if cost_matrix[row][col] < 1e5:
                    assignments.append((row, col))

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for row, col in assignments:
            track = self.active_tracks[row]
            det = detections[col]
            track.update(det, frame)
            matched_tracks.add(row)
            matched_dets.add(col)

        for col, det in enumerate(detections):
            if col not in matched_dets:
                self._new_track(det, frame)

        # Remove stale tracks but keep their records in all_tracks for metrics.
        survivors: list[Track] = []
        for track in self.active_tracks:
            if track.time_since_update > self.config.max_age:
                track.deleted_frame = frame
                self.stats["deleted"] += 1
            else:
                survivors.append(track)
        self.active_tracks = survivors

        self.stats["detections"] += len(detections)
        self.stats["matched"] += len(matched_dets)
        self.stats["unmatched"] += len(detections) - len(matched_dets)

        return {
            "matched": len(matched_dets),
            "unmatched": len(detections) - len(matched_dets),
            "new": len(detections) - len(matched_dets),
            "deleted": self.stats["deleted"],
            "active_tracks": len(self.active_tracks),
        }


# ---------------------------------------------------------------------------
# Identity association and hysteresis
# ---------------------------------------------------------------------------


def build_identity_evidence(
    car_tracks: list[Track],
    detections: list[Detection],
    width: int,
    height: int,
    gate: float = 0.06,
) -> dict[int, dict]:
    """Associate indicators by horizontal alignment plus a plausible vertical band.

    Boost/full_tank/nametag are drawn above the car. Raw center distance is
    misleading when two cars are vertically separated: the indicator can be
    closer to the car below it while belonging to the car above it. Horizontal
    alignment is much more discriminative, so the hard gate is on |dx| and the
    vertical offset is constrained to the plausible "indicator above car" band.
    """
    eligible = [t for t in car_tracks if t.confirmed and t.updated and t.active()]
    evidence: dict[int, dict] = {
        t.id: {
            "boost": False,
            "full_tank": False,
            "nametag": False,
            "player_strength": 0.0,
            "opponent_strength": 0.0,
            "boost_distance": None,
            "full_tank_distance": None,
            "nametag_distance": None,
        }
        for t in eligible
    }
    if not eligible:
        return evidence

    indicator_specs = ((1, "boost", "player_strength", 1.0), (5, "full_tank", "player_strength", 0.5), (10, "nametag", "opponent_strength", 1.0))
    for cls, key, strength_key, strength in indicator_specs:
        for det in detections:
            if det.cls != cls:
                continue
            best = None
            dcx, dcy = center_of(det.bbox)
            for track in eligible:
                tcx, tcy = center_of(track.bbox())
                tx1, ty1, tx2, ty2 = track.bbox()
                car_h = max(1.0, ty2 - ty1)
                dx = abs(dcx - tcx) / float(width)
                dy = tcy - dcy
                if dx > gate:
                    continue
                # The indicator is above the car, but may overlap its top edge.
                if dy < -0.75 * car_h or dy > max(0.25 * height, 3.0 * car_h):
                    continue
                # Horizontal error dominates; a small vertical penalty breaks ties.
                vertical_penalty = 0.02 * abs(dy / car_h - 1.25)
                score = dx + vertical_penalty
                if best is None or score < best[0]:
                    best = (score, track, dx)
            if best is None:
                continue
            _, track, dist = best
            item = evidence.setdefault(
                track.id,
                {
                    "boost": False,
                    "full_tank": False,
                    "nametag": False,
                    "player_strength": 0.0,
                    "opponent_strength": 0.0,
                    "boost_distance": None,
                    "full_tank_distance": None,
                    "nametag_distance": None,
                },
            )
            item[key] = True
            item[f"{key}_distance"] = round(float(dist), 5)
            item[strength_key] = max(float(item[strength_key]), strength)
    return evidence


class IdentityManager:
    """Stable player/opponent role assignment with hysteresis.

    Player: boost primary, full_tank assistant.
    Opponent: nametag, and never the same track as the player.
    """

    def __init__(self, switch_streak: int = 3, switch_hold: int = 2):
        self.player_id: int | None = None
        self.opponent_id: int | None = None
        self.player_missing = 0
        self.opponent_missing = 0
        self.player_candidate: int | None = None
        self.opponent_candidate: int | None = None
        self.player_candidate_streak = 0
        self.opponent_candidate_streak = 0
        self.switch_streak = switch_streak
        self.switch_hold = switch_hold
        self.hysteresis_prevented = 0
        self.role_conflict_clears = 0
        self.switch_events: list[dict] = []

    @staticmethod
    def _best(
        evidence: dict[int, dict],
        active: dict[int, Track],
        strength_key: str,
        exclude: int | None = None,
    ) -> Track | None:
        candidates: list[tuple[float, int, Track]] = []
        for tid, item in evidence.items():
            if tid == exclude or tid not in active:
                continue
            strength = float(item.get(strength_key, 0.0))
            if strength <= 0:
                continue
            candidates.append((strength, active[tid].hits, active[tid]))
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return candidates[0][2]

    def _record_switch(self, role: str, old: int | None, new: int | None, frame: int, reason: str) -> None:
        if old == new:
            return
        self.switch_events.append(
            {
                "frame": frame,
                "role": role,
                "old_track_id": old,
                "new_track_id": new,
                "reason": reason,
            }
        )

    def _step_role(self, role: str, active: dict[int, Track], evidence: dict[int, dict], frame: int) -> None:
        if role == "player":
            current_id = self.player_id
            strength_key = "player_strength"
            exclude = None
            missing_attr = "player_missing"
            candidate_attr = "player_candidate"
            streak_attr = "player_candidate_streak"
        else:
            current_id = self.opponent_id
            strength_key = "opponent_strength"
            exclude = self.player_id
            missing_attr = "opponent_missing"
            candidate_attr = "opponent_candidate"
            streak_attr = "opponent_candidate_streak"

        current = active.get(current_id) if current_id is not None else None
        best = self._best(evidence, active, strength_key, exclude=exclude)
        setattr(self, missing_attr, getattr(self, missing_attr) if current is not None else 0)

        if current is None:
            if best is not None and best.id != current_id:
                self._record_switch(role, current_id, best.id, frame, "track_missing_or_deleted")
                setattr(self, "player_id" if role == "player" else "opponent_id", best.id)
            elif current_id is not None and current_id not in active:
                setattr(self, "player_id" if role == "player" else "opponent_id", None)
            setattr(self, candidate_attr, None)
            setattr(self, streak_attr, 0)
            return

        current_strength = float(evidence.get(current.id, {}).get(strength_key, 0.0))
        if current_strength > 0:
            setattr(self, missing_attr, 0)
            setattr(self, candidate_attr, None)
            setattr(self, streak_attr, 0)
            return

        # Current car is alive but lacks its indicator this frame. Keep it
        # through short gaps; only a sustained alternative can force a switch.
        setattr(self, missing_attr, getattr(self, missing_attr) + 1)
        if best is None or best.id == current.id:
            setattr(self, candidate_attr, None)
            setattr(self, streak_attr, 0)
            return

        if getattr(self, candidate_attr) == best.id:
            setattr(self, streak_attr, getattr(self, streak_attr) + 1)
        else:
            setattr(self, candidate_attr, best.id)
            setattr(self, streak_attr, 1)

        if getattr(self, missing_attr) >= self.switch_hold and getattr(self, streak_attr) >= self.switch_streak:
            self._record_switch(role, current.id, best.id, frame, "sustained_alternative_evidence")
            setattr(self, "player_id" if role == "player" else "opponent_id", best.id)
            setattr(self, candidate_attr, None)
            setattr(self, streak_attr, 0)
            setattr(self, missing_attr, 0)
        else:
            self.hysteresis_prevented += 1

    def update(self, car_tracks: list[Track], evidence: dict[int, dict], frame: int) -> dict:
        active = {
            t.id: t
            for t in car_tracks
            if t.confirmed and t.active() and t.time_since_update <= t.cfg.max_age
        }

        # Player first: boost/full_tank authority.
        self._step_role("player", active, evidence, frame)
        if self.player_id is not None:
            player = active.get(self.player_id)
            if player is not None:
                player.roles.add("player")

        # The opponent must be a distinct car. If the player role moved onto
        # the old opponent track, clear it before opponent assignment.
        if self.opponent_id is not None and self.opponent_id == self.player_id:
            self.role_conflict_clears += 1
            self.opponent_id = None
            self.opponent_candidate = None
            self.opponent_candidate_streak = 0
            self.opponent_missing = 0

        self._step_role("opponent", active, evidence, frame)
        if self.opponent_id is not None:
            opp = active.get(self.opponent_id)
            if opp is not None:
                opp.roles.add("opponent")

        return {
            "player_track_id": self.player_id,
            "opponent_track_id": self.opponent_id,
            "player_evidence": evidence.get(self.player_id, {}) if self.player_id is not None else {},
            "opponent_evidence": evidence.get(self.opponent_id, {}) if self.opponent_id is not None else {},
        }

    def snapshot(self, car_tracks: list[Track]) -> dict:
        by_id = {t.id: t for t in car_tracks}
        player = by_id.get(self.player_id) if self.player_id is not None else None
        opp = by_id.get(self.opponent_id) if self.opponent_id is not None else None

        def state(track: Track | None) -> dict:
            if track is None:
                return {
                    "track_id": None,
                    "active": False,
                    "updated": False,
                    "confident": False,
                    "bbox": None,
                    "time_since_update": None,
                    "hits": None,
                }
            return {
                "track_id": track.id,
                "active": track.active(),
                "updated": bool(track.updated),
                "confident": track.active() and track.time_since_update <= 2,
                "bbox": [round(float(v), 2) for v in track.bbox()],
                "time_since_update": track.time_since_update,
                "hits": track.hits,
            }

        return {
            "player": state(player),
            "opponent": state(opp),
            "player_id": self.player_id,
            "opponent_id": self.opponent_id,
            "player_opponent_same": bool(
                self.player_id is not None and self.opponent_id is not None and self.player_id == self.opponent_id
            ),
        }
