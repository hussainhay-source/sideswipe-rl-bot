"""Extract dangerous defensive moments from the live match logs as drill start
states (GSB V9f "school_real").

Reads live_artifacts/launcher_runs/run_*_live.json (gsb.live_trace.v1 rows;
numbers only, no media) and writes training/drills/real_states.json.

Live frame: the bot's own goal is at +x (screen right).  The simulator agent
frame used by envs/skills_school.py has u growing toward the goal the agent
attacks, so u = -x and vu = -vx.

Two kinds of moment (at most one of each kind per 3 s):
* ``high``    - the ball is high (> 500 cm) near our goal (x > 1100) and our
  car is well below it;
* ``counter`` - the ball moves toward our goal (vx > 700 cm/s) from x > -300
  and our car is behind it (further from our goal).

Skipped: runs whose kickoff does not show our car on the right, the time
between a goal and the next kickoff, tracking jumps, positions outside the
field, implausible speeds.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "live_artifacts" / "launcher_runs"
OUT = ROOT / "training" / "drills" / "real_states.json"

FIELD_X = 2638.0 - 150.0
TOP_Y = 2433.0
GOAL_X = 2250.0           # the ball beyond this = in a goal
LAG = 6                   # rows (~0.3 s) for the velocity estimate
GAP_S = 3.0


def kickoff_ok(rows) -> bool:
    first = [r for r in rows[:40] if r[4] is not None and r[6] is not None]
    if len(first) < 5:
        return False
    cx = sorted(r[4] for r in first)[len(first) // 2]
    ox = sorted(r[6] for r in first)[len(first) // 2]
    return cx > 300.0 and ox < -300.0


def is_kickoff_ball(r) -> bool:
    return r[2] is not None and abs(r[2] + 30.0) < 90.0 and abs(r[3] - 142.0) < 60.0


def extract(path: Path) -> tuple[list, dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    ex = d.get("metrics", {}).get("extra", {})
    rows = (ex.get("live_trace") or {}).get("rows") or []
    model = Path(str(ex.get("checkpoint", "?"))).parents[1].name if ex.get("checkpoint") else "?"
    stat = {"run": path.name, "model": model, "rows": len(rows), "used": False}
    if len(rows) < 200 or not kickoff_ok(rows):
        return [], stat
    stat["used"] = True
    out, last = [], {"high": -99.0, "counter": -99.0, "user_attack": -99.0, "bot_chance": -99.0}
    attacks: list = []
    goal_pending = False
    for i in range(LAG, len(rows)):
        r, p = rows[i], rows[i - LAG]
        if is_kickoff_ball(r):
            goal_pending = False
        if r[2] is not None and abs(r[2]) > GOAL_X and r[3] > 600.0:
            goal_pending = True
        if goal_pending:
            continue
        seg = rows[i - LAG:i + 1]
        if any(None in (s[2], s[3], s[4], s[5], s[6], s[7]) for s in seg):
            continue
        if any(math.hypot(b[2] - a[2], b[3] - a[3]) > 400.0 for a, b in zip(seg, seg[1:])):
            continue  # a tracking jump
        dt = r[0] - p[0]
        if not 0.15 < dt < 0.6:
            continue
        bx, by, cx, cy, ox, oy = r[2], r[3], r[4], r[5], r[6], r[7]
        if not (abs(bx) < FIELD_X and 150.0 <= by <= TOP_Y and abs(cx) < FIELD_X and abs(ox) < FIELD_X):
            continue
        bvx, bvy = (bx - p[2]) / dt, (by - p[3]) / dt
        cvx, cvy = (cx - p[4]) / dt, (cy - p[5]) / dt
        ovx = (ox - p[6]) / dt
        ovy = (oy - p[7]) / dt
        if math.hypot(bvx, bvy) > 4000.0 or math.hypot(cvx, cvy) > 3000.0 or math.hypot(ovx, ovy) > 3000.0:
            continue
        # -- attacks (V9i): the user's attacks toward our goal (+x), mirrored so
        # the agent plays the user's car; and the bot's own chances toward -x
        d_opp = math.hypot(bx - ox, by - oy)
        d_car = math.hypot(bx - cx, by - cy)
        akind = None
        if d_opp < 700.0 and bx > -500.0 and (bvx > 300.0 or bx > 800.0):
            akind = "user_attack"
        elif d_car < 700.0 and bx < 500.0 and (bvx < -300.0 or bx < -800.0):
            akind = "bot_chance"
        if akind is not None and r[0] - last[akind] >= GAP_S:
            last[akind] = r[0]
            ahead = [s for s in rows[i:i + 130] if s[0] - r[0] < 6.0 and s[2] is not None]
            if akind == "user_attack":   # the agent = the user's car, attacking +x: u = +x
                scored = any(s[2] > GOAL_X and s[3] > 600.0 for s in ahead)
                attacks.append({"kind": akind,
                                "ball": [round(bx, 1), round(by, 1), round(bvx, 1), round(bvy, 1)],
                                "car": [round(ox, 1), round(oy, 1), round(ovx, 1), round(ovy, 1)],
                                "opp": [round(cx, 1), round(cy, 1), round(cvx, 1)],
                                "scored": bool(scored), "src": f"{path.name}@{r[0]:.1f}"})
            else:                        # the agent = our bot, attacking -x: u = -x
                scored = any(s[2] < -GOAL_X and s[3] > 600.0 for s in ahead)
                attacks.append({"kind": akind,
                                "ball": [round(-bx, 1), round(by, 1), round(-bvx, 1), round(bvy, 1)],
                                "car": [round(-cx, 1), round(cy, 1), round(-cvx, 1), round(cvy, 1)],
                                "opp": [round(-ox, 1), round(oy, 1), round(-ovx, 1)],
                                "scored": bool(scored), "src": f"{path.name}@{r[0]:.1f}"})
        kind = None
        if bx > 1100.0 and by > 500.0 and cy < by - 350.0:
            kind = "high"
        elif bx > -300.0 and bvx > 700.0 and cx < bx - 300.0:
            kind = "counter"
        if kind is None or r[0] - last[kind] < GAP_S:
            continue
        last[kind] = r[0]
        # a goal against within 6 s of this moment?
        conceded = any(s[2] is not None and s[2] > GOAL_X and s[3] > 600.0
                       for s in rows[i:i + 130] if s[0] - r[0] < 6.0)
        # agent frame: u = -x
        out.append({
            "kind": kind,
            "ball": [round(-bx, 1), round(by, 1), round(-bvx, 1), round(bvy, 1)],
            "car": [round(-cx, 1), round(cy, 1), round(-cvx, 1), round(cvy, 1)],
            "opp": [round(-ox, 1), round(oy, 1), round(-ovx, 1)],
            "conceded": bool(conceded),
            "src": f"{path.name}@{r[0]:.1f}",
        })
    stat["attacks"] = attacks
    return out, stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--exclude", action="append", default=["run_20261212-200821_live.json"],
                    help="run files to leave out (the user asked to skip 200821)")
    args = ap.parse_args()
    states, stats, attacks = [], [], []
    for f in sorted(glob.glob(str(RUNS / "run_*_live.json"))):
        if Path(f).name in args.exclude:
            continue
        try:
            s, st = extract(Path(f))
        except (ValueError, KeyError, OSError) as e:
            print("skip", f, e)
            continue
        states += s
        attacks += st.pop("attacks", [])
        stats.append(st)
        if st["used"]:
            print(f"{st['run']}  {st['model']:<32} high {sum(x['kind'] == 'high' for x in s):3d}  "
                  f"counter {sum(x['kind'] == 'counter' for x in s):3d}  conceded {sum(x['conceded'] for x in s)}")
    used = [s for s in stats if s["used"]]
    print(f"runs used {len(used)} / {len(stats)};  states {len(states)}: "
          f"high {sum(s['kind'] == 'high' for s in states)}, counter {sum(s['kind'] == 'counter' for s in states)}, "
          f"followed by a goal against {sum(s['conceded'] for s in states)}")
    ua = [a for a in attacks if a["kind"] == "user_attack"]
    bc = [a for a in attacks if a["kind"] == "bot_chance"]
    print(f"attack states {len(attacks)}: the user's attacks {len(ua)} (scored {sum(a['scored'] for a in ua)}, "
          f"in the air {sum(a['car'][1] > 250 for a in ua)}), the bot's chances {len(bc)} "
          f"(scored {sum(a['scored'] for a in bc)}, missed {sum(not a['scored'] for a in bc)})")
    if args.dry_run:
        return
    table = {"schema": "gsb.real_states.v1", "frame": "agent (u toward the attacked goal; own goal at u = -a)",
             "source": "live_artifacts/launcher_runs (numbers only)", "runs": [s["run"] for s in used],
             "states": states, "attack_states": attacks}
    args.out.write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
