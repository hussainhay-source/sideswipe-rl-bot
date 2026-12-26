"""The screen projector: a simulator state rendered as a *screen* frame.

The Training V2 goal is a policy that sees what the Vision Bridge delivers.
The bridge only ever sees **pixels**, so the training environment must not
hand the policy exact simulator numbers - it must hand it the numbers the
bridge produces from pixels.

This module therefore does the opposite of what a normal simulator interface
does: it takes the *exact* simulator state and renders it into the synthetic
screen inputs the live bridge consumes:

* the pixel position of the ball, the agent car and the opponent car,
* their bounding boxes (the sprite's size changes with the rotation),
* the HUD signals that the YOLO model detects (``jump_avail``/``jump_unavail``,
  ``boost_avail``/``boost_unavail``) and the two field reference markers.

Everything after that - the calibration, the velocity estimation, the
grounding test, the heading estimate and the shadow mechanics - is done by the
**live bridge itself**, so the training observation is produced by exactly the
same code as the live observation.

The camera model is not invented: every parameter was measured on the
project's own 299 recorded frames of a real match (paired pixel and centimetre
positions), see ``live_artifacts/audit_screen_camera.json`` and
``live/audit/fit_screen_camera.py``.

Measured facts that the model reproduces
----------------------------------------
* the lateral scale is nearly constant (a p05-p95 spread of 10 %, i.e. the
  camera breathes by about +-5 %),
* the camera pans with the ball: the effective screen motion of a world point
  is ``s * (1 - follow_gain)`` while the distance between two objects keeps
  the full lateral scale,
* the ground line drifts with the ball's height (the camera tilts up),
* the ball's apparent size varies with its position by a few percent,
* the detection jitters by about half a pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# --- the live BlueStacks game viewport -------------------------------------
LIVE_VIEWPORT_W = 923
LIVE_VIEWPORT_H = 519

# --- the world-fixed field markers -----------------------------------------
# The compatibility audit established that the ref1/ref2 markers are world
# fixed and that their distance is 10 units of the audited profile, i.e.
# 1047.765 cm.  ref1 is assumed to sit at world x = 0 (a provisional
# assumption that is documented in CALIBRATION-VALIDATION.json).
REF_SPAN_CM = 1047.7653252308917
REF_MARKER_SIZE_CM = 40.0

# --- the car sprite --------------------------------------------------------
CAR_LENGTH_CM = 170.0
CAR_HEIGHT_CM = 60.0
BALL_DIAMETER_CM = 300.0


@dataclass
class ScreenCamera:
    """The fitted camera model, in the live viewport's pixel space."""

    viewport_w: int = LIVE_VIEWPORT_W
    viewport_h: int = LIVE_VIEWPORT_H
    #: the lateral scale of the live viewport (cm per pixel)
    cm_per_px: float = 6.4
    #: how much of the ball's motion the camera follows (0 = fixed camera)
    follow_gain: float = 0.1447
    #: the camera's horizontal wobble (px, one sigma)
    origin_jitter_px: float = 28.0
    #: the camera's vertical pan (px per cm of the ball's height)
    vertical_gain_px_per_cm: float = -0.0064
    #: the ground line in the live viewport (px)
    ground_y_px: float = 384.0
    #: the ball's apparent size relative to the lateral scale (a bias)
    ball_size_bias: float = 0.955
    #: the ball's apparent size sensitivity to the world position
    ball_size_x_gain: float = -0.0011
    ball_size_y_gain: float = 0.0046
    #: the detection jitter (px, one sigma)
    jitter_px: float = 0.5
    #: the slow multiplicative drift of the scale (a +-5 % swing)
    scale_drift_pct: float = 5.0
    #: how long the scale takes to drift (frames)
    scale_drift_frames: float = 60.0

    # ------------------------------------------------------------------
    @property
    def px_per_cm(self) -> float:
        return 1.0 / self.cm_per_px

    def summary(self) -> dict[str, Any]:
        return {
            "viewport": [self.viewport_w, self.viewport_h],
            "cm_per_px": self.cm_per_px,
            "follow_gain": self.follow_gain,
            "origin_jitter_px": self.origin_jitter_px,
            "vertical_gain_px_per_cm": self.vertical_gain_px_per_cm,
            "ground_y_px": self.ground_y_px,
            "ball_size_bias": self.ball_size_bias,
            "jitter_px": self.jitter_px,
            "scale_drift_pct": self.scale_drift_pct,
        }


@dataclass
class ScreenFrame:
    """Exactly the inputs the live bridge consumes."""

    ball_px: Optional[tuple[float, float]] = None
    car_px: Optional[tuple[float, float]] = None
    opponent_px: Optional[tuple[float, float]] = None
    ball_bbox: Optional[tuple[float, float, float, float]] = None
    car_bbox: Optional[tuple[float, float, float, float]] = None
    opponent_bbox: Optional[tuple[float, float, float, float]] = None
    jump_available: Optional[bool] = None
    boost_available: Optional[bool] = None
    full_tank: Optional[bool] = None
    ref_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    #: the calibration markers, kept apart by their world identity
    ref1_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    ref2_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    goal_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    #: GSB-GROUND-LINE.md: the ground line (px) the live S.C. Field calibration
    #: reads from fixed world objects (goal box / pitch edge).  Set only when
    #: the projector's ``absolute_ground`` is on; None = before.
    ground_y_px: Optional[float] = None

    def as_bridge_kwargs(self) -> dict[str, Any]:
        """The keyword arguments the live bridge's ``build()`` expects."""
        from live.bridge import HudSignals

        return {
            "ball_px": self.ball_px,
            "car_px": self.car_px,
            "opponent_px": self.opponent_px,
            "ball_bbox": self.ball_bbox,
            "car_bbox": self.car_bbox,
            "hud": HudSignals(
                boost_available=self.boost_available,
                full_tank=self.full_tank,
                jump_available=self.jump_available,
                goal_boxes=list(self.goal_boxes),
                ref_boxes=list(self.ref_boxes),
                ref1_boxes=list(self.ref1_boxes),
                ref2_boxes=list(self.ref2_boxes),
            ),
        }


class ScreenProjector:
    """Render a simulator snapshot into the bridge's screen inputs."""

    def __init__(
        self,
        camera: ScreenCamera | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.camera = camera or ScreenCamera()
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._scale_phase = 0.0
        self._scale_drift = 0.0
        self._frame = 0
        #: tracker position noise (cm, one sigma, x / y) added before the
        #: bridge, so its velocity estimate sees it (R4; envs/sim_robustness.py).
        #: (0, 0) = off and no random draw (the default stream is unchanged).
        self.position_noise_cm = (0.0, 0.0)
        #: GSB-GROUND-LINE.md: also report the ground line, as the live S.C.
        #: Field calibration measures it (a per-episode offset + frame jitter,
        #: px).  Off = no ground line and no random draw (stream unchanged).
        self.absolute_ground = False
        self.ground_offset_sigma_px = 2.0
        self.ground_jitter_px = 0.5
        self._ground_offset_px = 0.0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._scale_phase = 0.0
        self._scale_drift = 0.0
        self._frame = 0
        self._ground_offset_px = 0.0
        if self.absolute_ground:
            self._ground_offset_px = float(self.rng.normal(0.0, self.ground_offset_sigma_px))

    # ------------------------------------------------------------------
    def _drifting_scale(self) -> float:
        """A slow multiplicative drift of the lateral scale (the camera breathes)."""
        cam = self.camera
        if cam.scale_drift_pct <= 0.0:
            return 1.0
        step = cam.scale_drift_pct / 100.0 / max(1.0, cam.scale_drift_frames)
        self._scale_drift += self.rng.normal(0.0, step)
        self._scale_drift = float(
            np.clip(self._scale_drift, -cam.scale_drift_pct / 100.0,
                    cam.scale_drift_pct / 100.0)
        )
        return 1.0 + self._scale_drift

    # ------------------------------------------------------------------
    def _visible(self, px: float, py: float) -> bool:
        cam = self.camera
        return 0 <= px < cam.viewport_w and 0 <= py < cam.viewport_h

    # ------------------------------------------------------------------
    def _sprite_box(
        self,
        x_px: float,
        y_px: float,
        length_cm: float,
        height_cm: float,
        angle_rad: float,
        scale: float,
        turn: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """The axis aligned box of a rotated sprite.

        ``turn`` (0..1) is the progress of a turnaround: the game shows the
        car nose-on halfway through it, so the box narrows and grows (probe:
        30 x 28 px against 39 x 19 px flat; GSB-SIM-MATCH-GAME.md).
        """
        c, s = abs(math.cos(angle_rad)), abs(math.sin(angle_rad))
        w_cm = length_cm * c + height_cm * s
        h_cm = length_cm * s + height_cm * c
        if turn > 0.0:
            k = math.sin(math.pi * min(1.0, turn))
            w_cm *= 1.0 - 0.23 * k
            h_cm *= 1.0 + 0.47 * k
        w_px = w_cm / scale
        h_px = h_cm / scale
        return (
            x_px - w_px / 2.0,
            y_px - h_px / 2.0,
            x_px + w_px / 2.0,
            y_px + h_px / 2.0,
        )

    # ------------------------------------------------------------------
    def project(self, snapshot: Any) -> ScreenFrame:
        """Render one snapshot into the screen inputs of the live bridge."""
        cam = self.camera
        self._frame += 1
        scale = cam.cm_per_px * self._drifting_scale()
        px_per_cm = 1.0 / scale

        base = snapshot.base
        agent_team = base.agent_team
        opponent_team = base.opponent_team
        agent = base.cars[agent_team]
        opponent = base.cars[opponent_team]
        ball = base.ball
        mechanics = snapshot.mechanics[agent_team]

        ball_x = float(ball.x_cm)
        ball_y = float(ball.y_cm)

        # -- the camera ------------------------------------------------
        origin_x = cam.viewport_w / 2.0 + float(self.rng.normal(0.0, cam.origin_jitter_px))
        origin_x += cam.vertical_gain_px_per_cm * 0.0  # keep the layout explicit
        ground_y = cam.ground_y_px + cam.vertical_gain_px_per_cm * (ball_y - 600.0)

        def to_px(x_cm: float, y_cm: float) -> tuple[float, float]:
            offset = x_cm - cam.follow_gain * ball_x
            px = origin_x + px_per_cm * offset
            py = ground_y - y_cm * px_per_cm
            return (px, py)

        def detect(
            x_cm: float, y_cm: float
        ) -> Optional[tuple[float, float]]:
            nx, ny = self.position_noise_cm
            if nx > 0.0 or ny > 0.0:
                x_cm = x_cm + float(self.rng.normal(0.0, nx))
                y_cm = y_cm + float(self.rng.normal(0.0, ny))
            px, py = to_px(x_cm, y_cm)
            if not self._visible(px, py):
                return None
            px += float(self.rng.normal(0.0, cam.jitter_px))
            py += float(self.rng.normal(0.0, cam.jitter_px))
            return (round(px), round(py))

        frame = ScreenFrame()
        frame.ball_px = detect(ball_x, ball_y)
        frame.car_px = detect(float(agent.x_cm), float(agent.y_cm))
        frame.opponent_px = detect(float(opponent.x_cm), float(opponent.y_cm))

        # -- the ball's box ---------------------------------------------
        if frame.ball_px is not None:
            bias = (
                cam.ball_size_bias
                + cam.ball_size_x_gain * ball_x
                + cam.ball_size_y_gain * ball_y
            )
            diameter_px = max(4.0, BALL_DIAMETER_CM * px_per_cm * bias)
            half = diameter_px / 2.0
            frame.ball_bbox = (
                frame.ball_px[0] - half,
                frame.ball_px[1] - half,
                frame.ball_px[0] + half,
                frame.ball_px[1] + half,
            )

        # -- the car's box ----------------------------------------------
        if frame.car_px is not None:
            frame.car_bbox = self._sprite_box(
                frame.car_px[0],
                frame.car_px[1],
                CAR_LENGTH_CM,
                CAR_HEIGHT_CM,
                float(agent.angle_rad),
                scale,
                float(getattr(agent, "turn_progress", 0.0)),
            )
        if frame.opponent_px is not None:
            frame.opponent_bbox = self._sprite_box(
                frame.opponent_px[0],
                frame.opponent_px[1],
                CAR_LENGTH_CM,
                CAR_HEIGHT_CM,
                float(opponent.angle_rad),
                scale,
                float(getattr(opponent, "turn_progress", 0.0)),
            )

        if self.absolute_ground:
            frame.ground_y_px = (ground_y + self._ground_offset_px
                                 + float(self.rng.normal(0.0, self.ground_jitter_px)))

        # -- the HUD ------------------------------------------------------
        frame.jump_available = bool(mechanics.flip_available)
        frame.boost_available = bool(mechanics.boost_fuel > 0.0)
        # the game shows a separate 'full_tank' icon only while the tank is full
        frame.full_tank = True if mechanics.boost_fuel >= 99.999 else None

        # -- the world fixed field markers --------------------------------
        for marker_x in (0.0, REF_SPAN_CM):
            px, py = to_px(marker_x, 0.0)
            if not self._visible(px, py):
                continue
            half = (REF_MARKER_SIZE_CM / 2.0) * px_per_cm
            box = (px - half, py - half, px + half, py + half)
            frame.ref_boxes.append(box)
            # the identity follows the world, not the screen: the mirror
            # exchanges the two markers' left/right order
            if marker_x == 0.0:
                frame.ref1_boxes.append(box)
            else:
                frame.ref2_boxes.append(box)

        return frame
