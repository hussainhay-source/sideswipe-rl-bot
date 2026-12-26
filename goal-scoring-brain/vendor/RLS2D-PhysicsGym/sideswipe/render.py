"""Matplotlib renderer (optional; ASCII rendering lives in ``env.render``)."""

from __future__ import annotations

import math


class MatplotlibRenderer:
    def __init__(self, env, figsize=(11.0, 6.0)):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Polygon, Rectangle

        self.plt = plt
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.ax.set_aspect("equal")
        self.ax.set_facecolor("#10141c")
        self.fig.patch.set_facecolor("#10141c")

        # Frame the *selected* arena, whatever size it is.
        spec = env.spec
        pad = 260.0
        x_max = spec.goal_back_cm + pad
        y_max = spec.ceiling_cm + pad
        self.ax.set_xlim(-x_max, x_max)
        self.ax.set_ylim(-pad, y_max)
        self.ax.axis("off")

        # arena outline (the spec is available before the first reset)
        outline = env.arena.chains if env.arena is not None else env.spec.outline()
        for chain in outline:
            xs = [p[0] for p in chain]
            ys = [p[1] for p in chain]
            self.ax.plot(xs, ys, color="#4a5568", linewidth=2.0)

        # goals
        for team in ("blue", "orange"):
            x0, x1, y0, y1 = env.spec.goal_zone(team)
            colour = "#3b82f6" if team == "blue" else "#f97316"
            self.ax.add_patch(
                Rectangle((x0, y0), x1 - x0, y1 - y0, color=colour, alpha=0.35)
            )

        self.ball = Circle((0, 0), env.ball_radius if hasattr(env, "ball_radius") else 150.0,
                           color="#e2e8f0", zorder=5)
        self.ax.add_patch(self.ball)

        self.car = Polygon(
            [(0, 0), (0, 0), (0, 0), (0, 0)], closed=True, color="#3b82f6", zorder=6
        )
        self.ax.add_patch(self.car)

        self.opp = Polygon(
            [(0, 0), (0, 0), (0, 0), (0, 0)], closed=True, color="#f97316", zorder=6
        )
        self.ax.add_patch(self.opp)

        self.hud = self.ax.text(
            -x_max + 50.0,
            y_max - 60.0,
            "",
            color="#e2e8f0",
            fontsize=11,
            family="monospace",
        )

    def update(self, env):
        bx, by = env.ball_cm()
        self.ball.center = (bx, by)

        for patch, veh, visible in (
            (self.car, env.car, True),
            (self.opp, env.opponent, env.opponent is not None),
        ):
            if not visible:
                patch.set_alpha(0.0)
                continue
            patch.set_alpha(1.0)
            cx, cy, ca = veh.to_cm()
            poly = veh_polygon(cx, cy, ca)
            patch.set_xy(poly)

        self.hud.set_text(
            f"blue {env.score['blue']} : {env.score['orange']} orange"
            f"   ball {env._ball_speed():6.0f} cm/s"
            f"   boost {env.car.boost:5.1f}"
        )
        self.fig.canvas.draw_idle()
        self.plt.pause(0.001)

    def close(self):
        self.plt.close(self.fig)


def veh_polygon(cx, cy, angle, poly=None):
    if poly is None:
        from .vehicle import PHYS

        poly = PHYS["body_polygon_cm"]
    ca, sa = math.cos(angle), math.sin(angle)
    out = []
    for x, y in poly:
        out.append((cx + x * ca - y * sa, cy + x * sa + y * ca))
    return out
