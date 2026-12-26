# Calibrating the last few constants

Everything in `physics.json` is exact except the hand-full of values that live
in native C++ (`libUE4.so`) or that only exist in the level data.  This page
turns those into five measurements you can make in **Free Play / Practice** and
match.

## 1. Measure the simulator

```powershell
python tools/measure.py
```

Current output (v1.12.5 defaults shipped in `physics.json`):

```
drive        top_speed_cm_s        1449.878     time_to_90pct_s  0.633
jump         apex_cm               461.666     airtime_s        1.967
ball bounce  restitution             0.714     rebound_cm     583.819
boost        boost_duration_s       3.033     top_speed_cm_s  2300.000   (cap)
ball soft cap  time_2800_to_1450_s  0.167
```

## 2. Measure the game

Record the same five experiments at 60 fps (ADB `screenrecord` or the phone's
built-in recorder), then step through the video frame by frame.  A 60 fps video
has a 16.7 ms frame interval, which is plenty for all of these.

| Experiment | What to do | Measure | Constant to tune |
|---|---|---|---|
| Drive | from standstill, hold full stick on flat ground | time to reach top speed, top speed | `calibration.drive_accel_unit_cm_s2` |
| Jump | single jump, no stick | apex height (car centre above rest), airtime | `calibration.jump_impulse_unit_cm_s` |
| Boost | full boost from standstill on flat ground | top speed, time until the tank empties | `boost.acceleration_cm_s2`, `boost.speed_cap_cm_s`, `boost.consumption_per_second` |
| Ball drag | hit the ball hard (`HardVelocityCap` 2800) | how fast it decays back under 1380 | `calibration.ball_soft_cap_drag_rate_per_s` |
| Arena | one screenshot of the field | pixels per centimetre (use the 300 cm ball) | `arena.profiles.<name>.*` / `arena_chains` |

Useful in-game numbers to compute pixels per centimetre:

* ball diameter **300 cm**
* car length **170 cm**, height **60 cm**
* goal opening height **748 cm** (Basic) / **747.6 cm** (LongField)

## 3. Apply the results

Edit `physics.json` — never the code:

```jsonc
"calibration": {
  "drive_accel_unit_cm_s2": 100.0,
  "jump_impulse_unit_cm_s": 100.0,
  "air_torque_accel_rad_s2": 10.0,
  "ball_soft_cap_drag_rate_per_s": 22.0,
  "ball_angular_drag_rate_per_s": 2.0,
  "dodge_speed_cm_s": 1850.0,
  "double_jump_scale": 1.0
},
"boost": {
  "max_fuel": 100.0,
  "consumption_per_second": 33.3,
  "acceleration_cm_s2": 3500.0,
  "speed_cap_cm_s": 2300.0,
  "calibrated": true
}
```

Then re-run `python tools/measure.py` until the numbers line up, and
`python -m pytest tests -q` to make sure nothing regressed.

Estimating the jump constant from the apex:

```
apex = (100·JumpImpulseScale·u + 100·JumpForceScale·u·0.25)² / (2·0.9·980)
```

where `u` is `jump_impulse_unit_cm_s`.

## 4. Rebuilding the arena from a screenshot

```python
from sideswipe import SideswipeEnv
from sideswipe.data import arena_spec

spec = arena_spec("longfield")
chains = spec.outline()          # start from the derived layout (centimetres)
# chains[0] is a closed polyline; edit the points you measured
env = SideswipeEnv(arena="longfield", arena_chains=chains)
```

`physics.json → arena.profiles.<name>.meshes` lists the exact static-mesh bounds
used for each derived layout, so you only have to fix the shapes, not the scale.
The selected `ArenaSpec` still defines the goal zones, scoring and car clamp;
`arena_chains` only overrides the collision outline.

## 5. If you want the real chains

The chains are authored in the cooked map packages (`Stadium_Basic_P`,
`Field_*`, `Map_*`), whose export data is the only obfuscated data in the build.
Options, in order of effort:

1. **Screenshot reconstruction** (above) — a few hours, ±2 cm accuracy.
2. **Runtime dump** — hook `BP_World::MakeSplineCompsFromChains` in a rooted
   emulator build of the game, log the vertices to a file, then remove the hook.
   The shipped bot never needs root or Frida; this is a one-time offline step.
3. **Reverse the obfuscation** — the level exports start with a bit-shifted
   FName stream; if you crack it, `tools/ue4x.py` already has the export table
   and the pak walker needed to extract it.
