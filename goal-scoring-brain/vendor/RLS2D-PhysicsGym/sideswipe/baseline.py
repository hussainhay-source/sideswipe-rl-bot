"""A small hand-written baseline bot.

It is not meant to be strong — it is a *teacher*: it gives the bundled
behaviour-cloning script something to imitate, it drives the optional orange
opponent, and it is a sanity check that the physics allow real play.

The idea is the same one every Sideswipe player uses: stand on the line
between the ball and your own goal, then drive through the ball towards the
opponent's goal.
"""

from __future__ import annotations

import math

import numpy as np

from .data import CFG

BALL_R = float(CFG["ball"]["radius_cm"])
CAR_CLEARANCE = 70.0          # how far behind the ball the car aims to sit


def _clamp(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


class ScriptedBot:
    """Deterministic heuristic policy, returns the ``box`` action layout."""

    def __init__(self, team: str = "blue"):
        self.team = team

    def act(self, env, vehicle=None) -> np.ndarray:
        vehicle = vehicle or env.car
        bx, by = env.ball_cm()
        cx, cy, ang = vehicle.to_cm()

        team = getattr(vehicle, "team", self.team)
        goal_team = "orange" if team == "blue" else "blue"
        gx, gy = env.arena.goal_centres[goal_team]

        # unit vector from the ball towards the goal we attack
        dx, dy = gx - bx, gy - by
        norm = math.hypot(dx, dy) or 1.0
        ux, uy = dx / norm, dy / norm

        # the spot behind the ball on that line
        tx = bx - ux * (BALL_R + CAR_CLEARANCE)
        ty = by - uy * (BALL_R + CAR_CLEARANCE)

        ca, sa = math.cos(ang), math.sin(ang)
        # local frame: x forward, y up (relative to the car's normal)
        rx, ry = tx - cx, ty - cy
        local_x = rx * ca + ry * sa
        local_y = -rx * sa + ry * ca

        # velocity control: aim for a speed proportional to the distance left,
        # so the bot brakes *before* it reaches the ball instead of overshooting
        vx, vy = vehicle.velocity_cm()
        v_local = vx * ca + vy * sa
        desired = _clamp(local_x * 6.0, -1400.0, 1400.0)
        move = _clamp((desired - v_local) / 600.0, -1.0, 1.0)

        ball_dx = bx - cx
        ball_dy = by - cy
        ball_local_x = ball_dx * ca + ball_dy * sa
        ball_local_y = -ball_dx * sa + ball_dy * ca
        distance = math.hypot(ball_dx, ball_dy)

        jump = 0
        roll = 0.0
        boost = 0

        if vehicle.grounded:
            # jump when the ball is close and clearly above the bonnet
            if distance < 380.0 and ball_local_y > 220.0 and abs(ball_local_x) < 300.0:
                jump = 1
            if abs(local_x) > 900.0 and abs(ball_local_x) > 700.0 and v_local < 1200.0:
                boost = 1
        else:
            # in the air: point the nose at the ball and boost towards it
            roll = _clamp(-ball_local_y / 260.0, -1.0, 1.0)
            if ball_local_x > 260.0 and abs(ball_local_y) < 260.0:
                boost = 1

        return np.array([move, roll, jump, boost], dtype=np.float32)

    def act_dict(self, env, vehicle=None) -> dict:
        a = self.act(env, vehicle)
        return {
            "move": float(a[0]),
            "roll": float(a[1]),
            "jump": bool(a[2] > 0.0),
            "boost": bool(a[3] > 0.0),
        }
