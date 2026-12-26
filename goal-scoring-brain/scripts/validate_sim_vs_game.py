"""Replay every in-game physics probe in the simulator and compare (numbers only).

    python scripts/validate_sim_vs_game.py [--latency 0.25] [--json out.json]

For each probe in ``live_artifacts/physics_probe/`` the simulator (ScreenEnv,
S.C. Field, the agent in the orange seat = own goal on the right, exactly like
the live probes) is driven by the SAME keys the live runtime sent, frame by
frame (the trace ``keys`` column), delayed by the measured key-to-motion
latency.  The simulated car is sampled at the trace's frame times, Gaussian
tracking noise of the size measured on the resting car is added, and the SAME
estimators are applied to the game trace and to the simulated one.  The table
prints game | sim | physics.json (where the file predicts the number).

Nothing here talks to the game: it reads the recorded JSON only.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROBE_DIR = ROOT / "live_artifacts" / "physics_probe"
PROBES = {
    "full": "probe_20261210-102650.json",
    "dodge": "probe_dodge_20261210-105906.json",
    "air": "probe_air_20261210-112602.json",
    "drive": "probe_drive_20261210-112846.json",
}
#: key-to-motion latency of the live pipeline (GSB-PHYSICS-PROBE.md: 0.2-0.35 s);
#: fitted on jump onsets by ``fit_latency`` (see the report).
DEFAULT_LATENCY_S = 0.19
#: The live tracker's cm are not the simulator's cm.  The car centre on the
#: right wall reads x = 2270 +- 15 (drive probe 4.7-5.5 s, full probe 47-48 s)
#: where the geometry puts it at a - 30 = 2099 cm; the car centre on the
#: ceiling reads 2425 above a floor of 25 where the geometry says 2653 above 30.
#: Game numbers are divided by these factors before they are compared
#: (GSB-SIM-MATCH-GAME.md, "calibration of the comparison").
GAME_KX = 2270.0 / 2099.4575
GAME_KY = (2425.0 - 25.0) / (2683.4106 - 30.0 - 30.0)
#: tracker noise on the resting car (settle windows of the four probes, cm)
NOISE_X_CM = 5.0
NOISE_Y_CM = 13.0
#: in-game sprite proportion (flat car box ~39 x 18 px): used to turn the
#: simulated body angle into the box aspect the detector reports
SPRITE_L, SPRITE_H = 2.2, 1.0
SPRITE_TURN_W, SPRITE_TURN_H = 0.77, 1.47   # box during a yaw turnaround (30x28 vs 39x19 px)


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
@dataclass
class Probe:
    name: str
    path: Path
    schedule: list
    t: np.ndarray            # trace time (s)
    keys: list               # keys sent at each trace row
    car_x: np.ndarray
    car_y: np.ndarray
    ball_x: np.ndarray
    ball_y: np.ndarray
    t0: float                # trace time of schedule time 0
    frame_el: np.ndarray     # schedule time of each instrumented frame
    frame_aspect: np.ndarray
    trials: dict = field(default_factory=dict)   # trial name -> schedule start (s)


def _col(rows, cols, name):
    i = cols.index(name)
    return np.array([np.nan if r[i] is None else r[i] for r in rows], dtype=float)


def load_probe(name: str, path: Path) -> Probe:
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    lt = p["metrics"]["extra"]["live_trace"]
    cols, rows = lt["columns"], lt["rows"]
    first = next(r for r in rows if r[cols.index("new_decision")])
    frames = p.get("frames", []) or []
    fe = np.array([np.nan if f[0] is None else f[0] for f in frames], dtype=float)
    asp = np.array([np.nan if not f[1] else (f[1][2] - f[1][0]) / max(1e-6, f[1][3] - f[1][1])
                    for f in frames], dtype=float)
    trials: dict[str, float] = {}
    acc = 0.0
    for nm, dur, _a in p["schedule"]:
        trials.setdefault(nm.split(":")[0], acc)
        acc += dur
    return Probe(name=name, path=Path(path), schedule=p["schedule"], t=_col(rows, cols, "t_s"),
                 keys=[(r[cols.index("keys")] or "") for r in rows],
                 car_x=_col(rows, cols, "car_x_cm") / GAME_KX,
                 car_y=_col(rows, cols, "car_y_cm") / GAME_KY,
                 ball_x=_col(rows, cols, "ball_x_cm"), ball_y=_col(rows, cols, "ball_y_cm"),
                 t0=float(first[0]), frame_el=fe, frame_aspect=asp, trials=trials)


def keys_to_raw(keys: str) -> tuple[float, float, bool, bool]:
    ks = set(keys.split("+")) if keys else set()
    sx = (1.0 if "D" in ks else 0.0) - (1.0 if "A" in ks else 0.0)
    sy = (1.0 if "W" in ks else 0.0) - (1.0 if "S" in ks else 0.0)
    return sx, sy, "SPACE" in ks, "SHIFT" in ks


# ----------------------------------------------------------------------------
# the simulator replay
# ----------------------------------------------------------------------------
@dataclass
class SimTrace:
    t: np.ndarray
    car_x: np.ndarray
    car_y: np.ndarray
    aspect_t: np.ndarray     # schedule time of the aspect samples
    aspect: np.ndarray
    boost: np.ndarray
    grounded: np.ndarray


def sprite_aspect(angle: float, turn: float = 0.0) -> float:
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    w = SPRITE_L * c + SPRITE_H * s
    h = SPRITE_L * s + SPRITE_H * c
    if turn > 0.0:   # yaw turnaround: the box narrows and grows (measured)
        k = math.sin(math.pi * min(1.0, turn))
        w *= 1.0 + (SPRITE_TURN_W - 1.0) * k
        h *= 1.0 + (SPRITE_TURN_H - 1.0) * k
    return w / h


def make_env(seed: int = 0):
    from envs.screen_env import ScreenEnv

    env = ScreenEnv(arena="scfield", agent_team="orange", opponent="none",
                    episode_seconds=600.0, kickoff_jitter=0.0)
    env.reset(seed=seed)
    return env


def replay(probe: Probe, latency_s: float = DEFAULT_LATENCY_S, seed: int = 0,
           noise: bool = True, resync: bool = True) -> SimTrace:
    """Drive the simulated car with the probe's recorded keys."""
    from Box2D import b2Vec2

    env = make_env(seed)
    car = env.cars[env.agent_team]
    # the ball and the idle opponent never touch the car in this replay
    for fx in env.ball.fixtures:
        flt = fx.filterData
        flt.maskBits = 0
        fx.filterData = flt
    env.ball.transform = ((0.0, 50.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.gravityScale = 0.0
    i0 = int(np.searchsorted(probe.t, probe.t0 - 0.5))
    x0 = float(np.nanmedian(probe.car_x[i0:i0 + 20]))
    car.set_pose(x0, 30.0, math.pi, 0.0, 0.0, 0.0, jumps_used=0, grounded=True)
    for _ in range(10):   # settle on the floor
        env._control_for = lambda _a: env.raw_control(0.0, 0.0, False, False)
        env.step(np.array([1, 0, 0, 0]))

    # per-trial re-sync: where the game car rests flat on the floor just before
    # a trial, the simulated car is put on the same spot (no cascade of one
    # trial's ending into the next one)
    resets = []
    if resync:
        for trial, s in probe.trials.items():
            ta = probe.t0 + s
            w = (probe.t > ta - 0.45) & (probe.t <= ta - 0.05)
            if w.sum() < 3:
                continue
            xs_, ys_ = probe.car_x[w], probe.car_y[w]
            fw = (probe.frame_el > s - 0.45) & (probe.frame_el <= s - 0.05)
            asp_ok = (not fw.any()) or (np.nanmedian(probe.frame_aspect[fw]) > 1.7)
            resting = (np.nanmax(xs_) - np.nanmin(xs_) < 120.0) and np.nanmedian(ys_) < 140.0
            if resting and asp_ok:
                resets.append((ta - 0.05, float(np.nanmedian(xs_))))
    resets.sort()

    t_start = probe.t[0]
    t_end = probe.t[-1]
    dt = float(env.dt_s)
    n = int((t_end - t_start) / dt) + 1
    sim_t = t_start + dt * np.arange(n)
    xs, ys, ang, turn, boost, grounded = (np.zeros(n) for _ in range(6))
    k = 0
    ri = 0
    for i, ts in enumerate(sim_t):
        while ri < len(resets) and resets[ri][0] <= ts:
            facing = car.facing
            car.set_pose(resets[ri][1], 30.0, math.pi, 0.0, 0.0, 0.0, jumps_used=0, grounded=True,
                         boost=car.boost)
            car.facing = facing
            car.angle = 0.0
            car.body.transform = (car.body.position, 0.0)
            ri += 1
        while k + 1 < len(probe.t) and probe.t[k + 1] <= ts - latency_s:
            k += 1
        keys = probe.keys[k] if probe.t[k] <= ts - latency_s else ""
        sx, sy, j, b = keys_to_raw(keys)
        env._control_for = lambda _a, _c=(sx, sy, j, b): env.raw_control(*_c)
        env.step(np.array([1, 0, 0, 0]))
        x, y, a = car.to_cm()
        xs[i], ys[i], ang[i] = x, y, a
        turn[i] = float(getattr(car, "turn_progress", 0.0))
        boost[i] = car.boost
        grounded[i] = car.grounded
        env.ball.transform = ((0.0, 50.0), 0.0)
        env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    rng = np.random.default_rng(seed)
    # sample at the trace's frame times
    cx = np.interp(probe.t, sim_t, xs)
    cy = np.interp(probe.t, sim_t, ys)
    if noise:
        cx = cx + rng.normal(0.0, NOISE_X_CM, cx.shape)
        cy = cy + rng.normal(0.0, NOISE_Y_CM, cy.shape)
    # aspect at the instrumented frame times (schedule time)
    el = sim_t - probe.t0
    fa_t = probe.frame_el[np.isfinite(probe.frame_el)] if len(probe.frame_el) else el[::1]
    idx = np.clip(np.searchsorted(el, fa_t), 0, n - 1)
    aspect = np.array([sprite_aspect(ang[j], turn[j]) for j in idx])
    return SimTrace(t=probe.t.copy(), car_x=cx, car_y=cy, aspect_t=fa_t, aspect=aspect,
                    boost=np.interp(probe.t, sim_t, boost), grounded=np.interp(probe.t, sim_t, grounded))


# ----------------------------------------------------------------------------
# estimators (applied identically to game and sim)
# ----------------------------------------------------------------------------
def vmax(tt, xx, win=0.1):
    out = []
    for i in range(len(tt)):
        j = int(np.searchsorted(tt, tt[i] + win))
        if j < len(tt) and np.isfinite(xx[i]) and np.isfinite(xx[j]) and tt[j] > tt[i]:
            out.append(abs(xx[j] - xx[i]) / (tt[j] - tt[i]))
    return float(max(out)) if out else float("nan")


def trial_metrics(t, x, y, t_abs_start, window=2.4):
    w = (t >= t_abs_start) & (t < t_abs_start + window)
    pre = (t > t_abs_start - 0.4) & (t <= t_abs_start)
    if not w.any():
        return None
    y0 = float(np.nanmedian(y[pre])) if pre.any() else float(np.nanmin(y[w]))
    return {
        "rise": float(np.nanmax(y[w]) - y0),
        "vx": vmax(t[w], x[w]),
        "dx": float(np.nanmax(x[w]) - np.nanmin(x[w])),
    }


def speed_curve(t, x, t_abs_start, at=(0.4, 0.8, 1.2, 2.0), win=0.2):
    """|dx/dt| over ``win`` seconds ending at ``start + a`` for each a."""
    out = []
    for a in at:
        t1 = t_abs_start + a
        i1 = int(np.searchsorted(t, t1))
        i0 = int(np.searchsorted(t, t1 - win))
        if i1 >= len(t) or i0 >= i1:
            out.append(float("nan"))
            continue
        out.append(abs(x[i1] - x[i0]) / max(1e-6, t[i1] - t[i0]))
    return out


def aspect_metrics(el, asp, onset):
    """Air control: time from the stick onset to the first box with w/h < 0.9
    (nose vertical), the minimum w/h within 0.7 s, and the median w/h in
    [onset + 0.6, onset + 1.1]."""
    w = (el >= onset) & (el < onset + 0.7)
    if not np.isfinite(asp[w]).any():
        return None
    first_v = np.nan
    for e, a in zip(el[w], asp[w]):
        if np.isfinite(a) and a < 0.9:
            first_v = e - onset
            break
    late = (el >= onset + 0.6) & (el < onset + 1.1)
    return {
        "t_vertical": float(first_v),
        "min_aspect": float(np.nanmin(asp[w])),
        "late_aspect": float(np.nanmedian(asp[late])) if np.isfinite(asp[late]).any() else float("nan"),
        "t_min": float(el[w][int(np.nanargmin(asp[w]))] - onset),
    }


def wall_climb(probe: Probe, sim: SimTrace) -> dict[str, float]:
    """The full probe's long boost drives the car up the right wall and onto
    the ceiling (schedule 45.5-52 s).  Max height, the climb speed (median
    vertical speed while the car is above 300 cm and rising), and the time
    spent within 120 cm of the highest point (on the ceiling)."""
    s = probe.trials.get("drive_boost")
    if s is None:
        return {}
    ta = probe.t0 + s
    w = (probe.t >= ta) & (probe.t < ta + 6.5)

    def one(t, y):
        tt, yy = t[w], y[w]
        top = float(np.nanmax(yy))
        vy = np.gradient(yy, tt)
        climb = (yy > 300) & (vy > 300) & (yy < top - 250)
        sm = np.convolve(vy, np.ones(5) / 5, mode="same")
        held = tt[yy > top - 120]
        return top, float(np.nanmedian(sm[climb])) if climb.any() else float("nan"),             float(held.max() - held.min()) if len(held) else 0.0

    g = one(probe.t, probe.car_y)
    m = one(sim.t, sim.car_y)
    return {"game_max_y": g[0], "sim_max_y": m[0], "game_climb_v": g[1], "sim_climb_v": m[1],
            "game_ceiling_s": g[2], "sim_ceiling_s": m[2], "ceiling_centre": 2683.4106 - 30.0}


# ----------------------------------------------------------------------------
# D. the ball: the same estimators on the real matches and on simulated ones
# ----------------------------------------------------------------------------
def gravity_fits(t, bx, by, cars, win=0.4, min_n=8):
    """Parabola fits on free-flight windows: ball >= 300 cm, |x| < 1700, y < 2200,
    no car within 450 cm, residual rms < 12 cm. Returns fitted accelerations."""
    out=[]
    i=0; n=len(t)
    while i < n:
        j=int(np.searchsorted(t, t[i]+win))
        if j-i>=min_n and j<=n:
            tt=t[i:j]; yy=by[i:j]; xx=bx[i:j]
            ok=np.isfinite(yy).all() and np.isfinite(xx).all() and (yy>300).all() and (yy<2200).all() and (np.abs(xx)<1700).all()
            if ok:
                for cx,cy in cars:
                    d=np.hypot(cx[i:j]-xx, cy[i:j]-yy)
                    if not np.isfinite(d).all() or (d<450).any(): ok=False; break
            if ok:
                c=np.polyfit(tt-tt[0], yy, 2); r=yy-np.polyval(c,tt-tt[0])
                if np.sqrt(np.mean(r**2))<12.0:
                    out.append(2*c[0]); i=j; continue
        i+=1
    return out

def bounce_fits(t, bx, by, cars, h=0.25):
    """Floor bounces: local minima of y below 260 cm with free flight 0.25 s on
    both sides; vy before/after from linear-in-time fits of the parabola."""
    out=[]
    for k in range(3,len(t)-3):
        if not (by[k]<260 and by[k]<=by[k-1] and by[k]<=by[k+1]): continue
        a=(t>=t[k]-h)&(t<t[k]-0.03); b=(t>t[k]+0.03)&(t<=t[k]+h)
        if a.sum()<5 or b.sum()<5: continue
        sel=a|b
        if (np.abs(bx[sel])>1700).any(): continue
        near=False
        for cx,cy in cars:
            if (np.hypot(cx[sel]-bx[sel], cy[sel]-by[sel])<450).any(): near=True
        if near: continue
        g=-882.0
        ca=np.polyfit(t[a]-t[k], by[a]-0.5*g*(t[a]-t[k])**2, 1)  # y = y0 + v t + g t^2/2
        cb=np.polyfit(t[b]-t[k], by[b]-0.5*g*(t[b]-t[k])**2, 1)
        vin, vout = ca[0], cb[0]
        if vin < -250 and vout > 0:
            out.append(vout/-vin)
    return out

def ball_game():
    G=[];B=[]
    for f in sorted(glob.glob(str(ROOT / "live_artifacts" / "launcher_runs" / "run_2026121*_live.json"))):
        p=json.load(open(f)); lt=p["metrics"]["extra"]["live_trace"] if "metrics" in p else p["extra"]["live_trace"]
        C=lt["columns"]; R=lt["rows"]
        col=lambda k: np.array([np.nan if r[C.index(k)] is None else r[C.index(k)] for r in R],float)
        t=col("t_s"); bx=col("ball_x_cm")/GAME_KX; by=col("ball_y_cm")/GAME_KY
        cars=[(col("car_x_cm")/GAME_KX,col("car_y_cm")/GAME_KY),(col("opp_x_cm")/GAME_KX,col("opp_y_cm")/GAME_KY)]
        G+=gravity_fits(t,bx,by,cars); B+=bounce_fits(t,bx,by,cars)
    return G,B

def ball_sim(n_eps=6, seconds=60, noise=(NOISE_X_CM, NOISE_Y_CM)):
    from envs.action_v2_env import ActionV2Env
    from training.opponents import make_opponent
    G=[];B=[]
    rng=np.random.default_rng(5)
    for ep in range(n_eps):
        env=ActionV2Env(arena="scfield", opponent="chaser", episode_seconds=seconds, max_goals=99)
        env.reset(seed=ep)
        bot=make_opponent("chaser", env.agent_team, env.attack_dir)
        T=[];BX=[];BY=[];C1=[];C2=[]
        t=0.0
        for k in range(int(seconds*30)):
            a=bot.act(env)
            env.step(a)
            t+=env.dt_s
            bx,by=env.ball_cm(); T.append(t+rng.normal(0,0.004)); BX.append(bx); BY.append(by)
            C1.append(env.cars["blue"].to_cm()[:2]); C2.append(env.cars["orange"].to_cm()[:2])
        T=np.array(T); BX=np.array(BX)+rng.normal(0,noise[0],len(T)); BY=np.array(BY)+rng.normal(0,noise[1],len(T))
        C1=np.array(C1); C2=np.array(C2)
        cars=[(C1[:,0],C1[:,1]),(C2[:,0],C2[:,1])]
        G+=gravity_fits(T,BX,BY,cars); B+=bounce_fits(T,BX,BY,cars)
    return G,B



def ball_compare() -> dict[str, Any]:
    gg, gb = ball_game()
    sg, sb = ball_sim()
    q = lambda v: {"n": len(v), "median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                   "p75": float(np.percentile(v, 75))} if v else {"n": 0}
    return {"game_gravity": q(gg), "sim_gravity": q(sg), "game_bounce": q(gb), "sim_bounce": q(sb)}


def boost_cycle(probe: Probe, sim: SimTrace) -> dict[str, float]:
    """Simulated drain (boost held from full to empty) and refill (empty to full)."""
    b, t = sim.boost, sim.t
    out = {}
    full = np.where(b >= 99.9)[0]
    empty = np.where(b <= 0.1)[0]
    if len(empty):
        e0 = empty[0]
        f0 = full[full < e0]
        if len(f0):
            out["sim_drain_s"] = float(t[e0] - t[f0[-1]])
        f1 = full[full > e0]
        e1 = empty[empty < (f1[0] if len(f1) else len(t))]
        if len(f1) and len(e1):
            out["sim_refill_s"] = float(t[f1[0]] - t[e1[-1]])
    return out


# ----------------------------------------------------------------------------
def compare(latency_s: float = DEFAULT_LATENCY_S, seed: int = 0) -> dict[str, Any]:
    from project_paths import ensure_vendor_on_path

    ensure_vendor_on_path()
    from sideswipe.data import CFG

    res: dict[str, Any] = {"latency_s": latency_s, "probes": {}}
    for name, fn in PROBES.items():
        path = PROBE_DIR / fn
        if not path.exists():
            continue
        probe = load_probe(name, path)
        sim = replay(probe, latency_s=latency_s, seed=seed)
        rows = {}
        for trial, s in probe.trials.items():
            if trial in ("settle", "end", "finished"):
                continue
            ta = probe.t0 + s
            g = trial_metrics(probe.t, probe.car_x, probe.car_y, ta)
            m = trial_metrics(sim.t, sim.car_x, sim.car_y, ta)
            row = {"game": g, "sim": m}
            if trial.startswith(("drive", "boost", "drain")):
                row["game_speed"] = speed_curve(probe.t, probe.car_x, ta)
                row["sim_speed"] = speed_curve(sim.t, sim.car_x, ta)
            if trial.startswith("air_") and len(probe.frame_el):
                onset = s + 0.4
                row["game_aspect"] = aspect_metrics(probe.frame_el, probe.frame_aspect, onset)
                row["sim_aspect"] = aspect_metrics(sim.aspect_t, sim.aspect, onset)
            rows[trial] = row
        res["probes"][name] = rows
        if name == "full":
            res["wall_climb"] = wall_climb(probe, sim)
        if name == "drive":
            res["boost_cycle"] = boost_cycle(probe, sim)
    res["physics_json"] = {
        "gravity": 980.0,
        "max_drive_speed": CFG["vehicle"]["drive"]["max_drive_speed_cm_s"],
        "boost_cap": CFG["boost"]["speed_cap_cm_s"],
        "boost_accel": CFG["boost"]["acceleration_cm_s2"],
        "dodge_speed": CFG["calibration"]["dodge_speed_cm_s"],
        "air_roll_speed_deg_s": CFG["vehicle"]["air"]["air_roll_speed"],
    }
    return res


def _agg(rows, prefix, key, side):
    vals = []
    for trial, r in rows.items():
        if trial.startswith(prefix) and r.get(side):
            v = r[side].get(key)
            if v is not None and np.isfinite(v):
                vals.append(v)
    return vals


def _fmt(vals):
    if not vals:
        return "-"
    a = np.array(vals)
    if len(a) == 1:
        return f"{a[0]:.0f}"
    return f"{np.median(a):.0f} [{a.min():.0f}-{a.max():.0f}] n{len(a)}"


def summary_table(res: dict[str, Any]) -> list[str]:
    P = res["probes"]
    allrows: dict[str, Any] = {}
    for name, rows in P.items():
        for k, v in rows.items():
            allrows[f"{name}:{k}"] = v

    def pick(pfx_list, key, side, filt=None):
        out = []
        for tk, r in allrows.items():
            trial = tk.split(":", 1)[1]
            if any(trial.startswith(p) for p in pfx_list) and r.get(side):
                if filt and not filt(r):
                    continue
                v = r[side].get(key)
                if v is not None and np.isfinite(v):
                    out.append(v)
        return out

    pj = res["physics_json"]
    lines = [f"latency {res['latency_s']:.2f} s; game | sim (median [min-max] n) | physics.json",
             "-" * 100]

    def line(label, game, sim, ref="-"):
        lines.append(f"{label:<34} {game:<26} {sim:<26} {ref}")

    line("metric", "game", "sim", "physics.json")
    line("tap jump rise (cm)", _fmt(pick(["tap_jump"], "rise", "game")), _fmt(pick(["tap_jump"], "rise", "sim")), "240")
    line("full jump rise (cm)", _fmt(pick(["hold_jump"], "rise", "game")), _fmt(pick(["hold_jump"], "rise", "sim")), "435")
    line("air-control trials rise (cm)", _fmt(pick(["air_"], "rise", "game")), _fmt(pick(["air_"], "rise", "sim")), "435")
    line("double jump rise (cm)", _fmt(pick(["double_jump"], "rise", "game")), _fmt(pick(["double_jump"], "rise", "sim")), "-")
    dodge_ok = lambda r: r["game"] is not None and r["game"]["dx"] > 400   # the dodges that went sideways in the game
    line("dodge dx, sideways ones (cm)", _fmt(pick(["dodge"], "dx", "game", dodge_ok)), _fmt(pick(["dodge"], "dx", "sim", dodge_ok)), "-")
    line("dodge peak vx, sideways (cm/s)", _fmt(pick(["dodge"], "vx", "game", dodge_ok)), _fmt(pick(["dodge"], "vx", "sim", dodge_ok)), f"{pj['dodge_speed']:.0f}")
    line("dodge rise, sideways (cm)", _fmt(pick(["dodge"], "rise", "game", dodge_ok)), _fmt(pick(["dodge"], "rise", "sim", dodge_ok)), "-")
    line("dodge dx, all (cm)", _fmt(pick(["dodge"], "dx", "game")), _fmt(pick(["dodge"], "dx", "sim")), "-")
    for side in ("game", "sim"):
        pass
    # air control
    for lab in ("up", "down", "right", "left", "none"):
        g = [r["game_aspect"] for k, r in allrows.items() if f"air_{lab}_" in k and r.get("game_aspect")]
        s = [r["sim_aspect"] for k, r in allrows.items() if f"air_{lab}_" in k and r.get("sim_aspect")]
        for key in ("t_vertical", "min_aspect", "late_aspect"):
            gv = [d[key] for d in g if np.isfinite(d[key])]
            sv = [d[key] for d in s if np.isfinite(d[key])]
            fmt2 = lambda v: "-" if not v else " ".join(f"{x:.2f}" for x in v)
            line(f"air {lab}: {key}", fmt2(gv), fmt2(sv), "525 deg/s" if key == "t_vertical" else "-")
    # drive / boost speed curves
    for pfx in ("drive_right", "drive_left", "boost_right", "boost_left", "boost_after_refill"):
        for k, r in allrows.items():
            if k.split(":", 1)[1] == pfx and r.get("game_speed"):
                f3 = lambda v: "/".join("-" if not np.isfinite(x) else f"{x:.0f}" for x in v)
                ref = f"cap {pj['max_drive_speed']:.0f}" if pfx.startswith("drive") else f"cap {pj['boost_cap']:.0f}"
                line(f"{pfx} v@0.4/0.8/1.2/2.0s", f3(r["game_speed"]), f3(r["sim_speed"]), ref)
    line("drive peak vx (cm/s)", _fmt(pick(["drive_r", "drive_l"], "vx", "game")), _fmt(pick(["drive_r", "drive_l"], "vx", "sim")), f"{pj['max_drive_speed']:.0f}")
    line("boost peak vx (cm/s)", _fmt(pick(["boost_r", "boost_l", "boost_after"], "vx", "game")), _fmt(pick(["boost_r", "boost_l", "boost_after"], "vx", "sim")), f"{pj['boost_cap']:.0f}")
    wc = res.get("wall_climb") or {}
    if wc:
        line("wall climb: max height (cm)", f"{wc['game_max_y']:.0f}", f"{wc['sim_max_y']:.0f}", f"ceiling {wc['ceiling_centre']:.0f}")
        line("wall climb: climb speed (cm/s)", f"{wc['game_climb_v']:.0f}", f"{wc['sim_climb_v']:.0f}", "-")
        line("ceiling: time held (s)", f"{wc['game_ceiling_s']:.2f}", f"{wc['sim_ceiling_s']:.2f}", "-")
    bc = res.get("boost_cycle") or {}
    if bc:
        line("boost drain full->empty (s)", "2.6-3.0 (HUD)", f"{bc.get('sim_drain_s', float('nan')):.2f}", "3.0")
        line("boost refill empty->full (s)", "~2.9 (HUD)", f"{bc.get('sim_refill_s', float('nan')):.2f}", "none")
    bl = res.get("ball")
    if bl:
        f = lambda d: f"{d['median']:.0f} [{d['p25']:.0f}..{d['p75']:.0f}] n{d['n']}" if d.get("n") else "-"
        g = lambda d: f"{d['median']:.2f} [{d['p25']:.2f}..{d['p75']:.2f}] n{d['n']}" if d.get("n") else "-"
        line("ball vertical accel (cm/s2, fit)", f(bl["game_gravity"]), f(bl["sim_gravity"]), "-882")
        line("ball floor bounce vy ratio", g(bl["game_bounce"]), g(bl["sim_bounce"]), "0.7")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--latency", type=float, default=DEFAULT_LATENCY_S)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=str, default="")
    ap.add_argument("--trials", action="store_true", help="also print every trial")
    ap.add_argument("--ball", action="store_true", help="also compare the ball (real matches vs simulated chaser matches, ~1 min)")
    args = ap.parse_args()
    res = compare(args.latency, args.seed)
    if args.ball:
        res["ball"] = ball_compare()
    if args.trials:
        for name, rows in res["probes"].items():
            print(f"== {name}")
            for trial, r in rows.items():
                g, s = r["game"], r["sim"]
                f = lambda d: "-" if not d else f"rise {d['rise']:5.0f} vx {d['vx']:5.0f} dx {d['dx']:5.0f}"
                extra = ""
                if r.get("game_aspect") or r.get("sim_aspect"):
                    ga, sa = r.get("game_aspect") or {}, r.get("sim_aspect") or {}
                    extra = (f" | asp game min {ga.get('min_aspect', float('nan')):.2f} late {ga.get('late_aspect', float('nan')):.2f}"
                             f" sim min {sa.get('min_aspect', float('nan')):.2f} late {sa.get('late_aspect', float('nan')):.2f}")
                print(f"  {trial:<24} game {f(g)} | sim {f(s)}{extra}")
    for ln in summary_table(res):
        print(ln)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
