"""S.C. Field runtime calibration: the dolly camera model (replaces the ref1->ref2 span).

Design and evidence: docs/handoff/GSB-RUNTIME-CALIBRATION-DESIGN.md,
GSB-SCFIELD-GEOMETRY-ORIGIN-SCALE.md and GSB-FIRST-SUPERVISED-RUN.md.  The
offline prototype it was ported from is evaluation/runtime_calibration_prototype.py.

Model (all lengths in ball diameters until the final conversion)
---------------------------------------------------------------
* zoom d: the ball's diameter in px (camera moves closer / farther).  Without a
  usable ball, gated proxies: goal-box height / ``goal_h_over_d`` and ref1's
  width via w = A d / (1 + beta d).
* horizontal, ref1 route:  X = (u - u_r1 (1 + beta d)) / d + K
* horizontal, goal route:  X = X_goal_inner + (u - u_goal_inner) / d
  (both routes must agree within ``max_route_disagreement_diam``)
* vertical: ground_y = bottom of a complete (elevated) goal box + z_goal * d;
  between goal sightings the ground line may be carried for at most
  ``vertical_hold_s`` by following ref1 (measured: p90 error 0.21 diameters
  for holds under 0.5 s).  Otherwise there is NO vertical reference.
* world frame (the training contract): X = 0 is the midpoint of the two goal
  landmarks and the landmarks map to +-half_width of the S.C. Field spec, so
  the cm scale is half_width / half the landmark spacing (no free scale value).
* per-axis scale (GSB-LIVE-CALIBRATION-SCALE.md, only when ``x_cm_per_diam`` /
  ``z_cm_per_diam`` are approved): x = (X - mid) * x_cm_per_diam and
  z = (ground - v) / d * z_cm_per_diam.  The wall / floor / ceiling contacts
  show that the detected goal inner edge is NOT the goal line (the wall lies
  about 0.7 diameters beyond it) and that the screen's vertical is compressed
  against its horizontal (about 0.86), so one landmark-derived scale reads
  x about 9 % wide and z about 6-9 % short.  Without the two values the old
  landmark scale is used on both axes (bit-identical to before).

Fail closed
-----------
Every number comes from ``ScFieldCalibrationParams``; none has a default.
``valid`` (coordinates for the bridge and the policy) is true only in state
VERIFIED, only for the frame named by ``begin_frame``.  HORIZONTAL_ONLY (no
vertical reference) is never valid for control; its horizontal positions are
used only as kickoff orientation evidence.  The calibration is reassessed
every frame and never outlives its frame.  The viewport must have the aspect
ratio of the calibration recording (pixel parameters are rescaled with the
width); a viewport change forgets everything.

The detections are the TEST RUN record v3 detection rows
(``live.test_run_record.detection_records``): [class, conf, x1, y1, x2, y2,
ball_filter, association] - the same format the evidence was measured on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Optional

Box = tuple[float, float, float, float]

#: detection hygiene used by the evidence analysis (evaluation/screen_world_calibration.py)
EDGE_PX = 3.0                 # a box closer than this to the viewport edge is clipped
ROUND_TOL = 0.15              # a ball box must be round within 15 %
MIN_GOAL_CONF = 0.7           # goal boxes below this confidence are ignored
TWO_GOALS_MIN_GAP_PX = 300.0  # at the recorded 974 px width; two boxes closer than this are one goal
ASPECT_TOL = 0.01             # the viewport aspect must match the recording within 1 %


class ScState:
    VERIFIED = "VERIFIED"                 # horizontal + vertical: the only valid state
    HORIZONTAL_ONLY = "HORIZONTAL_ONLY"   # no vertical reference this frame
    MISSING = "MISSING"                   # no zoom or no horizontal reference
    INVALID = "INVALID"                   # inconsistent / ambiguous / wrong viewport / not usable
    NOT_APPROVED = "NOT_APPROVED"         # no usable parameters at all


@dataclass(frozen=True)
class ScFieldCalibrationParams:
    """The S.C. Field calibration values.  ``None`` = not set (fail closed)."""

    viewport_w: Optional[int] = None              # the recording's viewport (px)
    viewport_h: Optional[int] = None
    beta_per_px: Optional[float] = None           # ref1 parallax per px of zoom
    origin_K_diam: Optional[float] = None         # ref1-route constant (diameters)
    goal_left_x_diam: Optional[float] = None      # world X of the left goal's inner edge
    goal_right_x_diam: Optional[float] = None     # world X of the right goal's inner edge
    goal_bottom_z_diam: Optional[float] = None    # elevated goal box bottom above the ground
    goal_h_over_d: Optional[float] = None         # goal box height / ball diameter (zoom proxy)
    ref1_width_A: Optional[float] = None          # ref1 width = A d / (1 + beta d) (zoom proxy)
    sigma_zoom_ball: Optional[float] = None       # relative zoom errors (fusion weights)
    sigma_zoom_goal: Optional[float] = None
    sigma_zoom_ref1: Optional[float] = None
    max_proxy_disagreement: Optional[float] = None    # two proxies must agree within this fraction
    max_zoom_jump: Optional[float] = None             # a proxy zoom may move this fraction from ...
    max_zoom_age_s: Optional[float] = None            # ... the last ball zoom, at most this old
    max_route_disagreement_diam: Optional[float] = None
    vertical_hold_s: Optional[float] = None           # 0 = only a goal gives the ground line
    # GSB-VERTICAL-REFERENCE.md: with no goal (and no hold), the ground line
    # from the far edge of the pitch floor: ground = edge + a * d + b (px at
    # the calibration width).  Both None = off (fail closed, as before).
    floor_edge_a_per_d: Optional[float] = None
    floor_edge_b_px: Optional[float] = None
    # GSB-LIVE-CALIBRATION-SCALE.md: cm per ball diameter, horizontal (x) and
    # vertical (z), measured on wall / floor / ceiling contacts.  Both None =
    # the old model (both axes use half_width / half the goal-landmark
    # spacing, i.e. the detected goal inner edge is taken as the goal line).
    x_cm_per_diam: Optional[float] = None
    z_cm_per_diam: Optional[float] = None
    # reporting only (uncertainty estimate); may stay None
    K_anchor_u_r1_px: Optional[float] = None
    sigma_beta: Optional[float] = None
    sigma_K_diam: Optional[float] = None

    REPORTING_ONLY = ("K_anchor_u_r1_px", "sigma_beta", "sigma_K_diam")
    #: may stay None (the floor-edge vertical source is then off; without the
    #: axis scales the old landmark scale is used on both axes)
    OPTIONAL = ("floor_edge_a_per_d", "floor_edge_b_px", "x_cm_per_diam", "z_cm_per_diam")

    def problems(self) -> list[str]:
        out: list[str] = []
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None:
                if f.name not in self.REPORTING_ONLY and f.name not in self.OPTIONAL:
                    out.append(f"{f.name}:not_set")
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                out.append(f"{f.name}:not_a_finite_number")
        if out:
            return out
        if int(self.viewport_w) != self.viewport_w or int(self.viewport_h) != self.viewport_h \
                or self.viewport_w <= 0 or self.viewport_h <= 0:
            out.append("viewport:must_be_positive_integers")
        for name in ("beta_per_px", "goal_bottom_z_diam", "goal_h_over_d", "ref1_width_A", "sigma_zoom_ball",
                     "sigma_zoom_goal", "sigma_zoom_ref1", "max_proxy_disagreement", "max_zoom_jump",
                     "max_zoom_age_s", "max_route_disagreement_diam"):
            if getattr(self, name) <= 0:
                out.append(f"{name}:must_be_positive")
        if self.vertical_hold_s < 0:
            out.append("vertical_hold_s:must_not_be_negative")
        if (self.floor_edge_a_per_d is None) != (self.floor_edge_b_px is None):
            out.append("floor_edge:set_both_or_neither")
        if (self.x_cm_per_diam is None) != (self.z_cm_per_diam is None):
            out.append("axis_scale:set_both_or_neither")
        for name in ("x_cm_per_diam", "z_cm_per_diam"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                out.append(f"{name}:must_be_positive")
        if not self.goal_left_x_diam < 0 < self.goal_right_x_diam:
            out.append("goal_landmarks:left_must_be_negative_and_right_positive")
        return out

    def to_dict(self) -> dict[str, Any]:
        # an unset optional source is left out, so records written before it
        # existed and records written without it stay identical
        return {f.name: getattr(self, f.name) for f in fields(self)
                if not (f.name in self.OPTIONAL and getattr(self, f.name) is None)}

    @classmethod
    def from_dict(cls, data: Any) -> tuple[Optional["ScFieldCalibrationParams"], list[str]]:
        if not isinstance(data, dict):
            return None, ["missing_or_not_an_object"]
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            return None, [f"unknown_keys:{','.join(unknown)}"]
        obj = cls(**data)
        return obj, obj.problems()


@dataclass(frozen=True)
class Assessment:
    frame_index: Optional[int]
    timestamp_s: Optional[float]
    state: str
    reason: str

    @property
    def valid(self) -> bool:
        return self.state == ScState.VERIFIED


def _box(det: list) -> Box:
    return float(det[2]), float(det[3]), float(det[4]), float(det[5])


class ScFieldCalibration:
    """Live drop-in for the bridge calibration (``update``, ``valid``, ``to_cm``,
    ``plausible``, ``summary``, ``reset``, ``scale_cm_per_px``, ``origin_x_px``,
    ``ground_y_px``, ``ref_identity_ok``, ``ref_identity_error``)."""

    MAX_FIELD_MARGIN_CM = 150.0

    def __init__(self, params: Optional[ScFieldCalibrationParams], *, approved: bool,
                 field_spec: Any = None) -> None:
        if field_spec is None:
            from envs.scfield_arena import scfield_spec

            field_spec = scfield_spec()
        self.spec = field_spec
        self.params = params
        self.config_problems = ["no_parameters"] if params is None else params.problems()
        self.approved = bool(approved) and not self.config_problems
        self.failed = False                     # the strict-calibration interface (never terminal here)
        self.failure_reason = ""
        self.resets = 0
        self.state_counts: dict[str, int] = {}
        self.reason_counts: dict[str, int] = {}
        self._clear()

    # -- state ------------------------------------------------------------
    def _clear(self) -> None:
        self._viewport: Optional[tuple[int, int]] = None
        self._frame: Optional[tuple[int, float]] = None
        self._assessed_frame: Optional[int] = None
        self._last_ts: Optional[float] = None
        self._last_ball_zoom: Optional[tuple[float, float]] = None   # (t, d)
        self._hold: Optional[tuple[float, float]] = None             # (t, (ground - r1_cy) / d)
        self.assessment = Assessment(None, None, ScState.NOT_APPROVED if self.config_problems else ScState.MISSING,
                                     "no_frame_yet")
        self._t: dict[str, Any] = {}
        self.scale_cm_per_px = 0.0
        self.origin_x_px = 0.0
        self.ground_y_px = 0.0
        self.ref_identity_ok = False
        self.ref_identity_error = "no calibration frame has been seen yet"
        self.reset_this_frame = False
        self.last = {}

    def reset(self) -> None:
        self.resets += 1
        self._clear()

    @property
    def state(self) -> str:
        return self.assessment.state

    @property
    def status(self) -> str:
        return self.state.lower()

    @property
    def source(self) -> str:
        return "scfield dolly model" if self.state == ScState.VERIFIED else "none"

    # -- per frame ------------------------------------------------------------
    def begin_frame(self, *, frame_index: int, timestamp_s: float, viewport: tuple[int, int]) -> None:
        viewport = (int(viewport[0]), int(viewport[1]))
        self.reset_this_frame = False
        if self._viewport is not None and viewport != self._viewport:
            self.reset()
            self.reset_this_frame = True
        self._viewport = viewport
        self._frame = (int(frame_index), float(timestamp_s))

    def _valid_for(self, frame_index: int, states: tuple[str, ...]) -> bool:
        a = self.assessment
        i = int(frame_index)
        return (a.state in states and a.frame_index == i and self._assessed_frame == i
                and self._frame is not None and self._frame[0] == i)

    def valid_for(self, frame_index: int) -> bool:
        return self._valid_for(frame_index, (ScState.VERIFIED,))

    def horizontal_valid_for(self, frame_index: int) -> bool:
        return self._valid_for(frame_index, (ScState.VERIFIED, ScState.HORIZONTAL_ONLY))

    @property
    def valid(self) -> bool:
        return self._frame is not None and self.valid_for(self._frame[0])

    def update(self, *, ball_bbox: Any = None, car_bbox: Any = None, ref1_box: Any = None, ref2_box: Any = None,
               ref_boxes: Any = (), goal_boxes: Any = (), detections: Optional[list] = None,
               floor_edge_px: Optional[float] = None) -> None:
        """Assess the frame named by ``begin_frame`` once (the runner's call, with
        the detection records).  Later calls for the same frame are ignored."""
        if self._frame is None:
            self._set(None, None, ScState.INVALID, "update_without_begin_frame")
            return
        index, ts = self._frame
        if self._assessed_frame == index:
            return
        self._assessed_frame = index
        self._floor_edge = None if floor_edge_px is None else float(floor_edge_px)
        self._assess(index, ts, detections)

    def _set(self, index: Optional[int], ts: Optional[float], state: str, reason: str) -> None:
        self.assessment = Assessment(index, ts, state, reason)
        self.state_counts[state] = self.state_counts.get(state, 0) + 1
        key = reason.split(":")[0]
        if state != ScState.VERIFIED:
            self.reason_counts[key] = self.reason_counts.get(key, 0) + 1
        if state != ScState.VERIFIED:
            self.scale_cm_per_px = 0.0

    # -- inputs -----------------------------------------------------------------
    def _inputs(self, dets: list, W: int, H: int, s: float) -> dict[str, Any]:
        out: dict[str, Any] = {}
        balls = [d for d in dets if d[0] == "ball" and d[7] == "ball_track" and d[6] == "kept"]
        if balls:
            x1, y1, x2, y2 = _box(balls[0])
            if (x1 > EDGE_PX and y1 > EDGE_PX and x2 < W - EDGE_PX and y2 < H - EDGE_PX and y2 > y1
                    and abs((x2 - x1) / (y2 - y1) - 1) <= ROUND_TOL):
                out["ball"] = ((x1 + x2) / 2, (y1 + y2) / 2, 0.5 * ((x2 - x1) + (y2 - y1)))
        cars = [d for d in dets if d[0] == "car" and d[7] == "player"]
        if cars:
            x1, _y1, x2, y2 = _box(cars[0])
            out["car_u"] = (x1 + x2) / 2
        r1 = [d for d in dets if d[0] == "ref1"]
        out["ref1_count"] = len(r1)
        if len(r1) == 1 and r1[0][2] > EDGE_PX and r1[0][4] < W - EDGE_PX:
            x1, y1, x2, y2 = _box(r1[0])
            out["u_r1"] = (x1 + x2) / 2
            out["v_r1"] = (y1 + y2) / 2
            out["w_r1"] = x2 - x1
        goals = sorted((d for d in dets if d[0] == "goal" and (d[1] or 0) >= MIN_GOAL_CONF), key=lambda d: d[2])
        if len(goals) == 2 and goals[1][2] - goals[0][4] >= TWO_GOALS_MIN_GAP_PX * s:
            out["goals"] = [("left", _box(goals[0])), ("right", _box(goals[1]))]
        elif len(goals) == 1:
            g = _box(goals[0])
            if "u_r1" in out:
                side = "left" if (g[0] + g[2]) / 2 < out["u_r1"] else "right"
            else:   # evidence: agreed with the ref1 rule in 1,900 / 1,900 frames
                side = "left" if (g[0] + g[2]) / 2 < W / 2 else "right"
                out["goal_side_by_screen_half"] = True
            out["goals"] = [(side, g)]
        elif len(goals) >= 2:
            out["goals_ambiguous"] = True
        return out

    def _zoom(self, ts: float, inp: dict, beta: float, H: int) -> tuple[Optional[float], str]:
        p = self.params
        if "ball" in inp:
            return inp["ball"][2], "ball"
        cands = []
        for _side, g in inp.get("goals", []):
            if g[1] > EDGE_PX and g[3] < H - EDGE_PX:
                cands.append(((g[3] - g[1]) / p.goal_h_over_d, p.sigma_zoom_goal, "goal_height"))
        if "w_r1" in inp:
            denom = p.ref1_width_A - beta * inp["w_r1"]
            if denom > 0:
                cands.append((inp["w_r1"] / denom, p.sigma_zoom_ref1, "ref1_width"))
        if not cands:
            return None, "no_zoom_source"
        if len(cands) >= 2:
            a, b = cands[0][0], cands[1][0]
            if abs(a - b) / ((a + b) / 2) > p.max_proxy_disagreement:
                return None, "zoom_proxies_disagree"
        d = sum(c[0] / c[1] ** 2 for c in cands) / sum(1 / c[1] ** 2 for c in cands)
        last = self._last_ball_zoom
        if last is not None and ts - last[0] <= p.max_zoom_age_s:
            if abs(d - last[1]) / last[1] > p.max_zoom_jump:
                return None, "proxy_zoom_jumps"
        elif len(cands) < 2:
            return None, "single_proxy_without_recent_ball"
        return d, "+".join(c[2] for c in cands)

    # -- assessment ---------------------------------------------------------------
    def _assess(self, index: int, ts: float, dets: Optional[list]) -> None:
        self._t = {}
        self.ref_identity_ok = False
        if self.config_problems:
            self.ref_identity_error = "calibration parameters not usable"
            self._set(index, ts, ScState.NOT_APPROVED, "parameters:" + ",".join(self.config_problems))
            return
        if not math.isfinite(ts) or (self._last_ts is not None and ts <= self._last_ts):
            self._set(index, ts, ScState.INVALID, "frame_timestamp_not_increasing")
            return
        self._last_ts = ts
        if dets is None:
            self._set(index, ts, ScState.INVALID, "no_detection_records")
            return
        p = self.params
        W, H = self._viewport
        aspect, aspect0 = W / H, p.viewport_w / p.viewport_h
        if abs(aspect - aspect0) / aspect0 > ASPECT_TOL:
            self.ref_identity_error = f"viewport {W}x{H} does not match the calibration ({p.viewport_w}x{p.viewport_h})"
            self._set(index, ts, ScState.INVALID, "viewport_aspect_differs_from_calibration")
            return
        s = W / float(p.viewport_w)
        beta = p.beta_per_px / s                 # d scales with the width; beta * d is invariant
        inp = self._inputs(dets, W, H, s)
        if inp.get("ref1_count", 0) > 1:
            self.ref_identity_error = f"{inp['ref1_count']} ref1 boxes"
        d, zoom_source = self._zoom(ts, inp, beta, H)
        if d is None:
            self._set(index, ts, ScState.MISSING, zoom_source)
            return
        if zoom_source == "ball":
            self._last_ball_zoom = (ts, d)
        has_ref1 = "u_r1" in inp
        goals = inp.get("goals", [])
        if not has_ref1 and not goals:
            self.ref_identity_error = "no horizontal reference (ref1 or a goal)"
            self._set(index, ts, ScState.MISSING, "no_horizontal_reference")
            return
        self.ref_identity_ok = True
        self.ref_identity_error = ""
        self._t = {"d": d, "beta": beta, "zoom_source": zoom_source, "u_r1": inp.get("u_r1"), "goals": goals,
                   "W": W, "H": H, "screen_half_side": bool(inp.get("goal_side_by_screen_half"))}
        # route consistency on the ball and the player's car (both measured this frame)
        for name, u in (("ball", inp["ball"][0] if "ball" in inp else None), ("car", inp.get("car_u"))):
            if u is None:
                continue
            xa, xb = self._x_ref1(u), self._x_goal(u)
            if xa is not None and xb is not None and abs(xa - xb) > p.max_route_disagreement_diam:
                self._t = {}
                self._set(index, ts, ScState.INVALID, f"{name}_routes_disagree:{abs(xa - xb):.2f}")
                return
        # the vertical reference
        ground, ground_source = None, "none"
        for _side, g in goals:
            if g[1] > EDGE_PX and g[3] < H - EDGE_PX:
                ground, ground_source = g[3] + p.goal_bottom_z_diam * d, "goal"
                break
        if ground is not None and has_ref1:
            self._hold = (ts, (ground - inp["v_r1"]) / d)
        elif ground is None and has_ref1 and self._hold is not None and p.vertical_hold_s > 0:
            age = ts - self._hold[0]
            if age <= p.vertical_hold_s:
                ground, ground_source = inp["v_r1"] + self._hold[1] * d, f"ref1_hold:{age:.2f}s"
        edge = getattr(self, "_floor_edge", None)
        if (ground is None and edge is not None and p.floor_edge_a_per_d is not None
                and p.floor_edge_b_px is not None):
            ground = edge + p.floor_edge_a_per_d * d + p.floor_edge_b_px * s
            ground_source = "floor_edge"
        if p.x_cm_per_diam is not None and p.z_cm_per_diam is not None:
            # measured per-axis scales (GSB-LIVE-CALIBRATION-SCALE.md)
            d_x, d_z = float(p.x_cm_per_diam), float(p.z_cm_per_diam)
        else:
            # old model: the goal landmarks are the goal line (+-half_width), both axes
            a = self.spec.half_width_cm
            half = 0.5 * (p.goal_right_x_diam - p.goal_left_x_diam)
            d_x = d_z = a / half
        self._t.update(ground=ground, ground_source=ground_source, D_cm=d_x, D_z_cm=d_z,
                       mid=0.5 * (p.goal_right_x_diam + p.goal_left_x_diam))
        self.origin_x_px = self._u_of_world_zero()
        if ground is None:
            self._set(index, ts, ScState.HORIZONTAL_ONLY, "vertical_reference_unavailable")
            return
        self.ground_y_px = ground
        self._set(index, ts, ScState.VERIFIED, "dolly_model:" + zoom_source + "/" + ground_source)
        # vertical cm per px (the bridge's grounded test); = the horizontal one in the old model
        self.scale_cm_per_px = self._t["D_z_cm"] / d

    # -- the transform ----------------------------------------------------------------
    def _x_ref1(self, u: float) -> Optional[float]:
        t = self._t
        if t.get("u_r1") is None:
            return None
        return (u - t["u_r1"] * (1 + t["beta"] * t["d"])) / t["d"] + self.params.origin_K_diam

    def _x_goal(self, u: float) -> Optional[float]:
        t, p = self._t, self.params
        for side, g in t.get("goals", []):
            if side == "left" and g[2] < t["W"] - EDGE_PX:
                return p.goal_left_x_diam + (u - g[2]) / t["d"]
            if side == "right" and g[0] > EDGE_PX:
                return p.goal_right_x_diam + (u - g[0]) / t["d"]
        return None

    def _x_diam(self, u: float) -> Optional[float]:
        x = self._x_ref1(u)
        return x if x is not None else self._x_goal(u)

    def _u_of_world_zero(self) -> float:
        t = self._t
        if t.get("u_r1") is not None:
            return t["u_r1"] * (1 + t["beta"] * t["d"]) + (t["mid"] - self.params.origin_K_diam) * t["d"]
        for side, g in t.get("goals", []):
            edge, x = (g[2], self.params.goal_left_x_diam) if side == "left" else (g[0], self.params.goal_right_x_diam)
            return edge + (t["mid"] - x) * t["d"]
        return 0.0

    @property
    def cm_per_diameter(self) -> Optional[float]:
        """cm per ball diameter of the current frame (horizontal calibration only)."""
        if self._frame is None or not self.horizontal_valid_for(self._frame[0]):
            return None
        return self._t.get("D_cm")

    def world_x_cm(self, u: float) -> float:
        """Horizontal world position (cm) of screen x ``u`` (VERIFIED or HORIZONTAL_ONLY)."""
        if self._frame is None or not self.horizontal_valid_for(self._frame[0]):
            raise RuntimeError(f"no horizontal calibration for this frame ({self.state})")
        x = self._x_diam(u)
        if x is None:
            raise RuntimeError("no horizontal route for this point")
        return (x - self._t["mid"]) * self._t["D_cm"]

    def to_cm(self, px: float, py: float) -> tuple[float, float]:
        if not self.valid:
            raise RuntimeError(f"calibration is not verified for this frame ({self.state})")
        t = self._t
        return self.world_x_cm(px), (t["ground"] - py) / t["d"] * t["D_z_cm"]

    def plausible(self, ball_cm: Optional[tuple[float, float]]) -> bool:
        if not self.valid:
            return False
        if ball_cm is None:
            return True
        if abs(ball_cm[0]) > self.spec.goal_back_cm + self.MAX_FIELD_MARGIN_CM:
            return False
        return -60.0 <= ball_cm[1] <= self.spec.ceiling_cm + self.MAX_FIELD_MARGIN_CM

    def sigma_x_diam(self, u: float) -> Optional[float]:
        """Reporting only: the horizontal uncertainty from beta / K (None if not set)."""
        p, t = self.params, self._t
        if p is None or p.sigma_beta is None or p.sigma_K_diam is None or p.K_anchor_u_r1_px is None:
            return None
        if t.get("u_r1") is None:
            return p.sigma_K_diam
        s = t["W"] / float(p.viewport_w)
        return math.hypot(abs(t["u_r1"] - p.K_anchor_u_r1_px * s) * p.sigma_beta / s, p.sigma_K_diam)

    # -- reporting (numbers only) ------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        a = self.assessment
        t = self._t
        return {
            "model": "scfield_dolly",
            "params": "APPROVED" if self.approved else ("PROPOSED (not approved)" if not self.config_problems
                                                        else "NOT USABLE"),
            "config_problems": list(self.config_problems),
            "state": a.state,
            "reason": a.reason,
            "frame_index": a.frame_index,
            "frame_timestamp_s": a.timestamp_s,
            "status": self.status,
            "source": self.source,
            "scale_source": "scfield_dolly" if a.valid else "none",
            "scale_cm_per_px": round(self.scale_cm_per_px, 5),
            "axis_scale": ("per_axis" if self.params is not None and self.params.x_cm_per_diam is not None
                           else "goal_landmarks"),
            "zoom_px": None if not t else round(t["d"], 2),
            "zoom_source": t.get("zoom_source"),
            "ground_source": t.get("ground_source"),
            "ground_y_px": round(self.ground_y_px, 1) if a.valid else None,
            "goal_side_by_screen_half": t.get("screen_half_side"),
            "viewport": list(self._viewport) if self._viewport else None,
            "resets": self.resets,
            "failed": False,
            "ref_identity_ok": self.ref_identity_ok,
            "ref_identity_error": self.ref_identity_error,
            "state_counts": dict(self.state_counts),
            "reason_counts": dict(sorted(self.reason_counts.items(), key=lambda kv: -kv[1])[:8]),
        }
