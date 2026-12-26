"""The C++ car's constants and state, taken from the Python car (never retyped)."""

from __future__ import annotations

import math
from typing import Any

import mechanics.vehicle as MV
from sideswipe.data import CFG
from sideswipe import vehicle as SV
from sideswipe.curves import BRAKE_FORCE, NORMALIZED_DRIVE_FORCE

EVENT_BITS = {
    "boost_refill": 0, "ground_jump": 1, "boost_rejected": 2, "jump_released": 3, "jump_thrust": 4,
    "coyote_jump": 5, "dodge": 6, "air_dodge_no_jump": 7, "air_jump": 8, "double_jump": 9,
    "jump_rejected": 10, "turnaround": 11, "air_control": 12, "air_roll": 13, "tip_over": 14,
}
PARAMS = ("gravity", "jump_impulse", "jump_force", "double_jump_scale", "drive_accel_scale", "max_drive_speed",
          "coast_decel", "boost_accel", "boost_cap", "boost_consumption", "boost_regen", "dodge_speed",
          "dodge_free_fall", "air_control_rate", "air_control_accel", "turn_time", "sticky_accel")


def constants(car: Any) -> dict:
    ar = car.arena
    floor = float(getattr(ar, "goal_floor_cm", 0.0))
    arcs_fn = getattr(ar, "corner_arcs", None)
    arcs = [float(v) for arc in (arcs_fn() if arcs_fn is not None else []) for v in arc]
    return {
        "accel_unit": MV.ACCEL_UNIT, "air_torque_accel": MV.AIR_TORQUE_ACCEL, "align_rate": MV.ALIGN_RATE,
        "ride_height": MV.RIDE_HEIGHT, "roll_resist": MV.ROLL_RESIST, "susp_len": MV.SUSPENSION_LENGTH,
        "susp_x": float(MV.SUSP_X), "ground_mask": float(MV.GROUND_MASK),
        "brake_force_scaler": float(MV.D["brake_force_scaler"]), "move_force_scaler": float(MV.D["move_force_scaler"]),
        "jump_cancel": float(MV.J["jump_velocity_cancel_scaler"]), "jump_force_time": float(MV.J["jump_force_time_s"]),
        "max_fuel": float(MV.BOOST["max_fuel"]), "air_damping": float(CFG["vehicle"]["air"]["air_damping"]),
        "bottom": float(car.bottom), "half_len": float(car.half_len),
        "brake": list(BRAKE_FORCE.keys), "drive": list(NORMALIZED_DRIVE_FORCE.keys),
        "has_coast_fraction": 0.0 if MV.COAST_BRAKE_FRACTION is None else 1.0,
        "coast_fraction": float(MV.COAST_BRAKE_FRACTION or 0.0),
        "moving_away": MV.MOVING_AWAY_CM_S, "throttle_min_align": MV.THROTTLE_MIN_ALIGNMENT,
        "turn_drive_delay": MV.TURN_DRIVE_DELAY_S, "air_control_gain": MV.AIR_CONTROL_GAIN_PER_S,
        "air_roll_speed": MV.AIR_ROLL_SPEED_RAD_S, "max_angvel": MV.MAX_ANGVEL, "hard_speed": MV.HARD_CAR_SPEED,
        "dodge_spin": MV.DODGE_SPIN, "coyote": MV.COYOTE_TIME, "tip_rest": MV.TIP_OVER_REST_S,
        "tip_rate": MV.TIP_OVER_RATE_RAD_S, "flip_margin": MV.FLIP_RESET_MARGIN_CM,
        "flip_cooldown": MV.FLIP_RESET_COOLDOWN_S, "flip_roll_window": MV.FLIP_RESET_AIR_ROLL_WINDOW_S,
        "hold_uses_brake": 1.0 if MV.HOLD_USES_BRAKE else 0.0,
        "prehold": [float(v) for v in MV.DODGE_PREHOLD_PROBABILITY],
        "poly": [float(v) for p in car._poly_local for v in p],
        "a": float(ar.half_width_cm), "d": float(ar.goal_depth_cm), "g": float(ar.goal_height_cm),
        "c": float(ar.ceiling_cm), "floor": floor,
        "goal_top": float(getattr(ar, "goal_top_cm", 0.0)), "arcs": arcs,
    }


def state(car: Any) -> dict:
    """Every field the C++ car keeps, from a Python MechanicsVehicle."""
    tip = getattr(car, "_tip_prev_pos", None)
    ev = 0
    for k in car.last_action_events:
        ev |= 1 << EVENT_BITS[k]
    d = {
        "pos": tuple(car.pos), "vel": tuple(car.vel), "angle": car.angle, "angvel": car.angvel,
        "grounded": car.grounded, "normal": tuple(car.normal), "jumps_used": int(car.jumps_used),
        "jump_thrust": car.jump_thrust, "jump_axis": tuple(car.jump_axis), "air_time": car.air_time,
        "boost": car.boost, "goal_timer": car.goal_timer, "air_lock": car.air_lock,
        "team_facing": car._team_facing, "facing": car.facing, "turn_timer": car.turn_timer,
        "turn_count": int(car.turn_count), "stick": tuple(car._stick), "stick_frames": int(car._stick_frames),
        "detach_v": car._detach_v, "mech_seed": int(car.mech_seed), "draws": int(car._draws),
        "jump_prev": car._jump_prev, "flip_available": car.flip_available, "dodge_timer": car.dodge_timer,
        "dodge_elapsed": car.dodge_elapsed, "jump_hold_active": car.jump_hold_active,
        "last_dodge_local": tuple(car.last_dodge_local_dir), "last_dodge_world": tuple(car.last_dodge_world_dir),
        "flip_reset_count": int(car.flip_reset_count), "stall_count": int(car.stall_count),
        "recovery_landings": int(car.recovery_landings), "rejected_jump_count": int(car.rejected_jump_count),
        "rejected_boost_count": int(car.rejected_boost_count), "air_roll_time": car.air_roll_time,
        "air_control_time": car.air_control_time, "sim_time": car.sim_time,
        "air_roll_last_time": car._air_roll_last_time, "flip_reset_cooldown": car._flip_reset_cooldown,
        "was_airborne_for": car._was_airborne_for, "landing_count": int(car._landing_count),
        "grounded_at_pre": car._grounded_at_pre, "coyote_time": car._coyote_time,
        "tip_rest_s": float(getattr(car, "_tip_rest_s", 0.0)), "has_tip_prev": tip is not None,
        "tip_prev": tuple(tip) if tip is not None else (0.0, 0.0), "events": ev,
    }
    for k in PARAMS:
        d["p_" + k] = float(getattr(car.params, k))
    return {k: (float(v) if isinstance(v, float) else v) for k, v in d.items()}


def comparable(d: dict) -> dict:
    """The fields of a dump, as plain Python numbers (for an exact comparison)."""
    return {k: v for k, v in d.items() if not k.startswith("p_")}


def action_args(control: dict) -> tuple:
    """A control dict (env.raw_control / ActionV2) -> Car.pre_step arguments after dt."""
    fl = control.get("flip_dir", (0.0, 0.0))
    stick = control.get("stick")
    return (float(control.get("move", 0.0)), bool(control.get("jump", False)), bool(control.get("boost", False)),
            float(fl[0]), float(fl[1]), float(control.get("air_roll", 0.0)), float(control.get("air_control", 0.0)),
            stick is not None, float(stick[0]) if stick is not None else 0.0,
            float(stick[1]) if stick is not None else 0.0)
