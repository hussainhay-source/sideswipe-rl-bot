"""PROTOTYPE (offline only) of the replacement runtime calibration.

Not imported by the runtime; the live calibration (live/calibration_state.py,
ref1->ref2 span) is unchanged.  Design: docs/handoff/GSB-RUNTIME-CALIBRATION-DESIGN.md.

Per frame, from the YOLO detections (v3 record format) it estimates world
positions of in-plane objects (ball, player car) in BALL DIAMETERS and in cm,
each with an uncertainty and an explicit state; it fails closed.

Model (supported by evaluation/screen_world_calibration.py on the S.C. Field record):
  zoom d (ball diameter in px; a camera that moves closer / farther)
  horizontal, ref1 route:  X/D = (u - u_r1 (1 + beta d)) / d + K
  horizontal, goal route:  X/D = X_goal + (u - u_goal_inner) / d       (goal = measured landmark)
  vertical, goal route:    Z/D = (ground_y - v) / d,  ground_y = v_goal_bottom + z_goal_bottom_diam * d
No parameter has a default: every value must be passed in (and, for live use, approved).

States: OK_XZ (horizontal + vertical), OK_X (horizontal only), INCONSISTENT
(the two horizontal routes disagree), UNAVAILABLE (no zoom or no horizontal reference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

EDGE = 3.0
ROUND_TOL = 0.15
MIN_GOAL_CONF = 0.7
TWO_GOALS_MIN_GAP_PX = 300.0


@dataclass(frozen=True)
class CalibrationParams:
    beta: float                      # 1/k1 = 1 + beta * d   (per px)
    K: float                         # origin term (ball diameters)
    D_cm: float                      # drawn ball diameter
    ref1_width_A: float              # w_ref1 = A d / (1 + beta d)   (zoom proxy)
    goal_h_over_d: float             # elevated goal box height / ball diameter (zoom proxy)
    goal_left_x_diam: float          # measured world X of the left goal's inner edge
    goal_right_x_diam: float         # measured world X of the right goal's inner edge
    goal_bottom_z_diam: float        # height of the elevated goal box bottom above the ground
    sigma_beta: float                # parameter uncertainties (ball diameters / per px)
    sigma_K: float
    K_anchor_u_r1: float             # ref1 screen x where K was measured (kickoff): a beta error cancels there
    sigma_zoom_ball: float = 0.02    # relative zoom uncertainty per source (analysis values)
    sigma_zoom_goal: float = 0.05
    sigma_zoom_ref1: float = 0.04
    max_zoom_jump: float = 0.10      # proxy zoom accepted only within this of the last zoom ...
    max_zoom_age_s: float = 0.5      # ... measured no longer ago than this
    max_route_disagreement_diam: float = 0.6

    def problems(self) -> list[str]:
        out = []
        for k, v in self.__dict__.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                out.append(f"{k}:not_a_finite_number")
        if self.D_cm <= 0 or self.goal_h_over_d <= 0 or self.ref1_width_A <= 0:
            out.append("scale_parameters_must_be_positive")
        return out


def _box(d: list) -> tuple[float, float, float, float]:
    return float(d[2]), float(d[3]), float(d[4]), float(d[5])


class RuntimeCalibrationPrototype:
    def __init__(self, params: CalibrationParams) -> None:
        problems = params.problems()
        if problems:
            raise ValueError("invalid calibration parameters: " + ", ".join(problems))
        self.p = params
        self.last_zoom: Optional[tuple[float, float]] = None     # (t, d)
        self.viewport: Optional[tuple[int, int]] = None

    # -- inputs ---------------------------------------------------------------
    def _inputs(self, dets: list, W: int, H: int) -> dict:
        out: dict[str, Any] = {}
        ball = [d for d in dets if d[0] == "ball" and d[7] == "ball_track" and d[6] == "kept"]  # static/overlay never
        if ball:
            x1, y1, x2, y2 = _box(ball[0])
            if x1 > EDGE and y1 > EDGE and x2 < W - EDGE and y2 < H - EDGE and y2 > y1 and abs((x2 - x1) / (y2 - y1) - 1) <= ROUND_TOL:
                out["ball"] = ((x1 + x2) / 2, (y1 + y2) / 2, 0.5 * ((x2 - x1) + (y2 - y1)))
            else:
                out["ball_partial"] = ((x1 + x2) / 2, (y1 + y2) / 2)
        car = [d for d in dets if d[0] == "car" and d[7] == "player"]
        if car:
            x1, y1, x2, y2 = _box(car[0])
            out["car"] = ((x1 + x2) / 2, y2)
        r1 = [d for d in dets if d[0] == "ref1"]
        if len(r1) == 1 and r1[0][2] > EDGE and r1[0][4] < W - EDGE:
            out["u_r1"] = (r1[0][2] + r1[0][4]) / 2
            out["w_r1"] = r1[0][4] - r1[0][2]
        goals = sorted((d for d in dets if d[0] == "goal" and (d[1] or 0) >= MIN_GOAL_CONF), key=lambda d: d[2])
        if len(goals) == 2 and goals[1][2] - goals[0][4] >= TWO_GOALS_MIN_GAP_PX:
            out["goals"] = [("left", _box(goals[0])), ("right", _box(goals[1]))]
        elif len(goals) == 1:
            g = _box(goals[0])
            if "u_r1" in out:
                side = "left" if (g[0] + g[2]) / 2 < out["u_r1"] else "right"
            else:
                # ref1 missing: the screen half decides.  Evidence: it agreed with the ref1 rule in
                # 1,900 of 1,900 frames of the S.C. Field record (0 disagreements).
                side = "left" if (g[0] + g[2]) / 2 < W / 2 else "right"
                out["goal_side_by_screen_half"] = True
            out["goals"] = [(side, g)]
        elif len(goals) > 2 or len(goals) == 2:
            out["goals_ambiguous"] = True
        return out

    # -- zoom -----------------------------------------------------------------
    def _zoom(self, t: float, inp: dict) -> tuple[Optional[float], str, float]:
        p = self.p
        if "ball" in inp:
            return inp["ball"][2], "ball", p.sigma_zoom_ball
        cands = []
        for side, g in inp.get("goals", []):
            if g[1] > EDGE and g[3] < (self.viewport[1] - EDGE):
                cands.append(((g[3] - g[1]) / p.goal_h_over_d, p.sigma_zoom_goal, "goal_height"))
        if "w_r1" in inp:
            w = inp["w_r1"]
            denom = p.ref1_width_A - p.beta * w
            if denom > 0:
                cands.append((w / denom, p.sigma_zoom_ref1, "ref1_width"))
        if not cands:
            return None, "no_zoom_source", float("nan")
        if len(cands) >= 2:
            a, b = cands[0][0], cands[1][0]
            if abs(a - b) / ((a + b) / 2) > 0.10:
                return None, "zoom_proxies_disagree", float("nan")
        d = sum(c[0] / c[1] ** 2 for c in cands) / sum(1 / c[1] ** 2 for c in cands)
        sig = (1 / sum(1 / c[1] ** 2 for c in cands)) ** 0.5
        # a proxy-only zoom must agree with the recent measured zoom (continuity)
        if self.last_zoom is not None and t - self.last_zoom[0] <= p.max_zoom_age_s:
            if abs(d - self.last_zoom[1]) / self.last_zoom[1] > p.max_zoom_jump:
                return None, "proxy_zoom_jumps", float("nan")
        elif len(cands) < 2:
            return None, "single_proxy_without_recent_ball", float("nan")
        return d, "+".join(c[2] for c in cands), sig

    # -- horizontal -------------------------------------------------------------
    def _x_ref1(self, u: float, d: float, inp: dict) -> Optional[float]:
        if "u_r1" not in inp:
            return None
        return (u - inp["u_r1"] * (1 + self.p.beta * d)) / d + self.p.K

    def _x_goal(self, u: float, d: float, inp: dict) -> Optional[float]:
        W = self.viewport[0]
        for side, g in inp.get("goals", []):
            if side == "left" and g[2] < W - EDGE:
                return self.p.goal_left_x_diam + (u - g[2]) / d
            if side == "right" and g[0] > EDGE:
                return self.p.goal_right_x_diam + (u - g[0]) / d
        return None

    def _sigma_x_ref1(self, u: float, d: float, d_sig: float, inp: dict) -> float:
        p = self.p
        x = lambda dd: (u - inp["u_r1"] * (1 + p.beta * dd)) / dd
        s_zoom = abs(x(d * (1 + d_sig)) - x(d * (1 - d_sig))) / 2
        s_beta = abs(inp["u_r1"] - p.K_anchor_u_r1) * p.sigma_beta   # K and beta are correlated through the anchor
        return (s_zoom ** 2 + s_beta ** 2 + p.sigma_K ** 2) ** 0.5

    def _ground_y(self, d: float, inp: dict) -> Optional[float]:
        H = self.viewport[1]
        for _side, g in inp.get("goals", []):
            if g[1] > EDGE and g[3] < H - EDGE:
                return g[3] + self.p.goal_bottom_z_diam * d
        return None

    # -- per frame ----------------------------------------------------------------
    def update(self, t: float, viewport: tuple[int, int], dets: list) -> dict:
        viewport = (int(viewport[0]), int(viewport[1]))
        if self.viewport is not None and viewport != self.viewport:
            self.last_zoom = None                         # a resize forgets the zoom
        self.viewport = viewport
        inp = self._inputs(dets or [], *viewport)
        res: dict[str, Any] = {"t": t, "state": "UNAVAILABLE", "reasons": []}
        if inp.get("goal_side_by_screen_half"):
            res["reasons"].append("goal_side_by_screen_half")
        if inp.get("goals_ambiguous"):
            res["reasons"].append("goal_boxes_ambiguous")
        d, src, d_sig = self._zoom(t, inp)
        if d is None:
            res["reasons"].append(src)
            return res
        if src == "ball":
            self.last_zoom = (t, d)
        res.update(zoom_px=round(d, 2), zoom_source=src, zoom_rel_sigma=round(d_sig, 4))
        if "u_r1" not in inp and not inp.get("goals"):
            res["reasons"].append("no_horizontal_reference")
            return res
        ground = self._ground_y(d, inp)
        objects = {}
        for name, pos in (("ball", inp.get("ball")), ("car", inp.get("car"))):
            if pos is None:
                continue
            u, v = pos[0], pos[1]
            xa, xb = self._x_ref1(u, d, inp), self._x_goal(u, d, inp)
            if xa is not None and xb is not None and abs(xa - xb) > self.p.max_route_disagreement_diam:
                res["state"] = "INCONSISTENT"
                res["reasons"].append(f"{name}_routes_disagree_{abs(xa - xb):.2f}")
                return res
            x = xa if xa is not None else xb
            sig = self._sigma_x_ref1(u, d, d_sig, inp) if xa is not None else (self.p.sigma_K ** 2 + (d_sig * abs(u - (inp["goals"][0][1][0])) / d) ** 2) ** 0.5
            o = {"x_diam": round(x, 3), "x_cm": round(x * self.p.D_cm, 1), "sigma_x_diam": round(sig, 3),
                 "route": "ref1" if xa is not None else "goal", "route_check": None if xb is None or xa is None else round(xa - xb, 3)}
            if ground is not None:
                z = (ground - v) / d
                o.update(z_diam=round(z, 3), z_cm=round(z * self.p.D_cm, 1))
            objects[name] = o
        if not objects:
            res["reasons"].append("no_object_to_place")
            return res
        res["objects"] = objects
        res["state"] = "OK_XZ" if ground is not None else "OK_X"
        if ground is None:
            res["reasons"].append("vertical_reference_unavailable")
        return res
