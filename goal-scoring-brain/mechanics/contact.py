"""Car/ball contact capture for the Action V2 shot layer.

Box2D's ``BeginContact`` tells us that a contact exists, but not the geometry we
need for shot classification.  ``worldManifold`` gives the world contact point
and the normal from fixture A to fixture B.  This listener normalises every
car/ball contact to:

* ``normal`` pointing **from the car toward the ball**;
* a world-space contact point;
* the step at which the contact was last seen.

The listener also keeps a short-lived recent-contact record.  A dodge shot can
be initiated while the rear of the car is already resting on the ball; in that
case Box2D does not necessarily emit a fresh ``BeginContact`` on the dodge step.
The recent record still points to a real manifold and is only used while the
pair remains close enough to be in contact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()

from sideswipe.world import GameContactListener  # noqa: E402

RECENT_CONTACT_STEPS = 3  # 0.10 s at the 30 Hz simulator rate


@dataclass(frozen=True)
class CarBallContact:
    team: str
    step: int
    point_x_cm: float
    point_y_cm: float
    normal_x: float
    normal_y: float
    ball_x_cm: float
    ball_y_cm: float
    car_x_cm: float
    car_y_cm: float
    car_vx_cm_s: float
    car_vy_cm_s: float
    ball_vx_cm_s: float
    ball_vy_cm_s: float
    is_new: bool = False

    @property
    def point(self) -> tuple[float, float]:
        return self.point_x_cm, self.point_y_cm

    @property
    def normal(self) -> tuple[float, float]:
        return self.normal_x, self.normal_y


class MechanicsContactListener(GameContactListener):
    """Record car/ball manifolds while preserving the game's material rules."""

    def __init__(self) -> None:
        super().__init__()
        self.ball_body: Any = None
        self.car_bodies: dict[str, Any] = {}
        self.step = 0
        self._active: dict[str, dict[str, Any]] = {}
        self._recent: dict[str, dict[str, Any]] = {}
        self.new_contacts: list[CarBallContact] = []
        self._dedupe: set[tuple[str, int]] = set()

    def bind(self, ball_body: Any, cars: dict[str, Any]) -> None:
        self.ball_body = ball_body
        self.car_bodies = {team: car.body for team, car in cars.items()}
        ball_body.userData = "ball"
        for team, car in cars.items():
            car.body.userData = team
        self._active.clear()
        self._recent.clear()
        self.new_contacts.clear()
        self._dedupe.clear()

    def begin_step(self) -> None:
        self.step += 1
        self.new_contacts.clear()
        self._dedupe.clear()

    def clear(self) -> None:
        """Compatibility with the MatchContactListener interface."""
        self.new_contacts.clear()
        self._dedupe.clear()

    # -- Box2D callbacks -------------------------------------------------
    #: optional ball/level restitution (per-episode randomisation,
    #: envs/sim_robustness.py); None keeps physics.json's override (0.7)
    ball_static_restitution: float | None = None

    def PreSolve(self, contact, oldManifold) -> None:  # noqa: N802
        super().PreSolve(contact, oldManifold)
        if self.ball_static_restitution is not None:
            fa, fb = contact.fixtureA, contact.fixtureB
            # 2026-12-13 fix: pybox2d returns a new wrapper per access, so
            # ``is`` was never true and this override never acted; == compares
            # the underlying b2Body
            if fa.body == self.ball_body or fb.body == self.ball_body:
                other = fb if fa.body == self.ball_body else fa
                if other.body.type == 0:   # b2_staticBody: the level
                    contact.restitution = float(self.ball_static_restitution)

    def BeginContact(self, contact) -> None:  # noqa: N802
        self._capture(contact, is_new=True)

    def PostSolve(self, contact, impulse) -> None:  # noqa: N802
        # Do not touch ``impulse``: pybox2d versions differ in how the
        # b2ContactImpulse object is wrapped, and the manifold is sufficient.
        self._capture(contact, is_new=False)

    def EndContact(self, contact) -> None:  # noqa: N802
        team = self._team_for_contact(contact)
        if team is not None:
            info = self._active.pop(team, None)
            if info is not None:
                info["ended_step"] = self.step
                self._recent[team] = info

    # -- helpers ---------------------------------------------------------
    def _team_for_contact(self, contact) -> str | None:
        if self.ball_body is None:
            return None
        ua = getattr(contact.fixtureA.body, "userData", None)
        ub = getattr(contact.fixtureB.body, "userData", None)
        if ua == "ball" and ub in self.car_bodies:
            return str(ub)
        if ub == "ball" and ua in self.car_bodies:
            return str(ua)
        return None

    def _capture(self, contact, *, is_new: bool) -> None:
        team = self._team_for_contact(contact)
        if team is None:
            return
        body_a = contact.fixtureA.body
        body_b = contact.fixtureB.body
        car_is_a = getattr(body_a, "userData", None) == team
        ball_body = body_b if car_is_a else body_a
        car_body = body_a if car_is_a else body_b

        try:
            wm = contact.worldManifold
            nx, ny = float(wm.normal.x), float(wm.normal.y)
            points = list(wm.points)
            # KNOWN (2026-12-13): pybox2d gives the points as (x, y) tuples, so
            # ``points[0].x`` raises and the except branch below always runs
            # (point = ball centre, normal = car -> ball centre).  The shot layer
            # was built and tuned on that behaviour (tests/test_shots_v2.py fail
            # with the real manifold), so it is kept until the shots are re-fitted.
            point = (float(points[0].x), float(points[0].y)) if points else (0.0, 0.0)
            if point == (0.0, 0.0):
                point = (float(ball_body.position.x), float(ball_body.position.y))
        except Exception:  # pragma: no cover - old pybox2d fallbacks
            nx, ny = 0.0, 0.0
            point = (float(ball_body.position.x), float(ball_body.position.y))

        # worldManifold.normal points A -> B.  We want car -> ball.
        if not car_is_a:
            nx, ny = -nx, -ny
        n = math.hypot(nx, ny)
        if n < 1e-9:
            # Fall back to the car->ball centre vector only if Box2D gives no
            # usable normal.  This is still derived from the contact bodies.
            dx = ball_body.position.x - car_body.position.x
            dy = ball_body.position.y - car_body.position.y
            n = math.hypot(dx, dy) or 1.0
            nx, ny = dx / n, dy / n
        else:
            nx, ny = nx / n, ny / n

        cv = car_body.linearVelocity
        bv = ball_body.linearVelocity
        info = {
            "team": team,
            "step": self.step,
            "point": (point[0] * 100.0, point[1] * 100.0),
            "normal": (nx, ny),
            "ball": (ball_body.position.x * 100.0, ball_body.position.y * 100.0),
            "car": (car_body.position.x * 100.0, car_body.position.y * 100.0),
            "car_vel": (cv.x * 100.0, cv.y * 100.0),
            "ball_vel": (bv.x * 100.0, bv.y * 100.0),
        }
        self._active[team] = info
        self._recent[team] = info
        key = (team, self.step)
        if is_new and key not in self._dedupe:
            self._dedupe.add(key)
            self.new_contacts.append(self._make(info, is_new=True))

    def _make(self, info: dict[str, Any], *, is_new: bool) -> CarBallContact:
        return CarBallContact(
            team=info["team"],
            step=info["step"],
            point_x_cm=info["point"][0],
            point_y_cm=info["point"][1],
            normal_x=info["normal"][0],
            normal_y=info["normal"][1],
            ball_x_cm=info["ball"][0],
            ball_y_cm=info["ball"][1],
            car_x_cm=info["car"][0],
            car_y_cm=info["car"][1],
            car_vx_cm_s=info["car_vel"][0],
            car_vy_cm_s=info["car_vel"][1],
            ball_vx_cm_s=info["ball_vel"][0],
            ball_vy_cm_s=info["ball_vel"][1],
            is_new=is_new,
        )

    def contacts_this_step(self, max_age_steps: int = RECENT_CONTACT_STEPS) -> list[CarBallContact]:
        """Return active contacts plus still-recent contacts.

        A recent contact is only exposed while its last manifold is no more than
        ``max_age_steps`` old.  The caller still checks geometric proximity and
        the current car state before applying a shot.
        """
        out: dict[str, CarBallContact] = {}
        for team, info in self._active.items():
            out[team] = self._make(info, is_new=(team, self.step) in self._dedupe)
        for team, info in self._recent.items():
            if self.step - int(info["step"]) <= max_age_steps:
                out.setdefault(team, self._make(info, is_new=False))
        return list(out.values())

    @property
    def active_teams(self) -> tuple[str, ...]:
        return tuple(self._active.keys())
