# Physics of Rocket League Sideswipe 1.12.5

Everything in this document was read out of the installed game, not from memory
or from Rocket League (the 3D game).  The simulator in `sideswipe/` is built
directly from these numbers.

| | |
|---|---|
| Package | `com.Psyonix.RL2D` |
| Version | `1.12.5` (versionCode `504379`) |
| Engine | Unreal Engine 4.27, cooked, unversioned, Android ASTC |
| Source | `assets/main.obb.png` → ZIP → single UE4 pak v11, 24 240 entries, 2.55 GB |

Every value below carries the pak entry that contains it.  Entry numbers are the
`pak_data/NNNNN.bin` files produced by the extractor.

---

## 1. Simulation loop

`DefaultEngine.ini` (`pak_data/04458.bin`):

```ini
bUseFixedTimestep=True
FixedTimeStep=0.033333          ; 30 Hz
MaxNumFixedSteps=10
bSubstepping=False
MaxSubstepDeltaTime=0.016667
MaxSubsteps=6
DefaultGravityZ=-980.0          ; cm/s^2
DefaultTerminalVelocity=4000.0
DefaultMaxAngularVelocity=3600.0
BounceThresholdVelocity=200.0
FrictionCombineMode=Average
RestitutionCombineMode=Average
bDisablePhysx=True
```

`bDisablePhysx=True` plus the `Box2DIntegration` plugin confirms the game runs
**Box2D**, not PhysX.  The simulator therefore steps Box2D at exactly
`dt = 1/30 s` with 8 velocity / 3 position iterations (Box2D defaults).

Units: the game works in centimetres.  Box2D's internal tolerances are tuned for
metres, and `b2_maxTranslation = 2.0` would clamp a 2800 cm/s ball to 2 cm per
step, so the simulator converts everything to metres (`1 m = 100 cm`).  All
public APIs (observations, actions, configuration) stay in centimetres.

Physical surfaces (`EPhysicalSurface`), same file:

```
Ground_Default, Ground_BBall, ForceField, Rim_Default,
Rim_BBall, Ground_DropShot, Panel_Dropshot, Backboard_BBall
```

The corresponding `PhysicalMaterial` assets (`pak_data/00198`, `04539`, `04541`,
`04543`, `04545`) only carry a `SurfaceType` — they do **not** set friction or
restitution.  Contact coefficients live on the Box2D fixtures (below).

---

## 2. The ball

`BP_Ball` CDO (`pak_data/06054.bin` + `06055.bin`) and its
`Ball2DBodyComponent_RL`:

| Property | Value | Meaning |
|---|---|---|
| Radius | **150 cm** | circle shape |
| Friction | **0.5** | fixture |
| Restitution | **0.5** | fixture |
| Density | **0.005** | fixture |
| MassScale | **0.25** | body mass multiplier |
| GravityScale | **0.9** | 0.9 × 980 = 882 cm/s² |
| bBullet | **true** | CCD |
| StaticLevelRestitutionOverride | **0.7** | used instead of the mixed value vs. level |
| VehicleFrictionOverride | **0.5** | used instead of the mixed value vs. car |
| HardVelocityCap | **2800 cm/s** | absolute speed clamp |
| SoftVelocityCap | **1380 cm/s** | above this, extra drag |
| SoftVelocityCapDragScaler | **220** | drag strength |
| ShouldDragOpposeGravity | true | |
| HardAngularVelocityCap | **8 rad/s** | |
| SoftAngularVelocityCapDragScaler | **20** | |
| GroundHitAngleLimit | 10° | audio/FX only |
| HitSoundNormalImpulseMin | 0.015 | audio only |

Because the car is **kinematic** (infinite mass), the ball's mass and density do
not influence car↔ball collisions — only the ballistic arc (gravity scale) and
the wall bounces (restitution 0.7) matter.  The simulator keeps the exact values
anyway.

Implementation notes (`sideswipe/env.py::_apply_ball_limits`):

* hard cap: clamp `|v| ≤ 2800`, quadratic drag above 1380 with
  `v_excess *= exp(-k·dt)`, `k = 22 s⁻¹` (calibrated, see §6);
* angular: soft drag above 4 rad/s, hard clamp at 8 rad/s.

Verified by `tests/test_physics.py::test_ball_bounce_uses_static_level_override`:
a ball dropped from 400 cm rebounds to ≈ 275 cm, i.e. `h'/h ≈ e² = 0.49`.

---

## 3. The car

`BP_DefaultVehiclePhysicsData` (`pak_data/06397.bin` + `06398.bin`):

| Property | Value |
|---|---|
| Body polygon | `(-85,-25) (85,-25) (85,35) (-85,35)` cm — 170 × 60 |
| Body type | *Dynamic* in the data asset, **Kinematic** at runtime (`BP_Vehicle.PhysicsBody` is a `VehicleBodyComponent_RL`) |
| Friction | 0.65 |
| Restitution | 0.0 |
| Density | 1.0 |
| Collision category | `Car` (group `None`) |
| Suspension length | 65 cm |
| Spring stiffness | 4.0 |
| Spring damping | 0.3 |
| Max ground surface angle | 179° |
| Suspension distance from origin | (75, 25) cm |

`BP_VehicleSimData_Merc` (`pak_data/06399.bin` + `06400.bin`) shows the per-car
override pattern: 240 × 80 polygon, friction 0.2, suspension 50 cm,
distance (110, 35).

`BP_Vehicle` CDO (`pak_data/06070.bin` + `06071.bin`):

| Group | Property | Value |
|---|---|---|
| Drive | MaxDriveSpeed | **1450 cm/s** |
| | MoveForceScaler | **38.0** |
| | BrakeForceScaler | **3.0** |
| | HardVelocityCap | **2800 cm/s** |
| | SoftVelocityCap | **1600 cm/s** (drag 300) |
| Jump | JumpForceScale | **24.0** |
| | JumpImpulseScale | **4.0** |
| | JumpForceTime | **0.25 s** |
| | JumpDelay | **0.075 s** |
| | JumpVelocityCancelScaler | **0.9** |
| | JumpBrakeScaler | 0.15 |
| | ApplyJumpForceAlongJumpAxis | true |
| Air | AirTorque | **2000.0** |
| | AirDamping | **2.5** |
| | AirRollSpeed | **525** |
| Dodge | DISpeedCap | **1850 cm/s** |
| | DIFreeFallImpulseDown | 0.3 |
| | DIHasBoostImpulseDown | 0.25 |
| | AllowDIWithBoostFuel | true |
| | DodgeSafetyTime | 0.25 s |
| | DodgePerpendicularVelocityCancelScaler | (0.15, 0.9) |

Components: `VehicleBodyComponent_RL` (kinematic, bullet,
`MassOverrideSettings.bOverrideCenter`), `BodyAirControlComponent2D`
(target = `PhysicsBody`), and four `SuspensionSpringComponent2D`
(lower-left/right, upper-left/right) that collide with
`[StaticLevel, Ball, StaticLevel_CarOnly]`.

### How the simulator maps this

* The car is a **kinematic** Box2D body with the exact polygon fixture.  Box2D
  integrates its velocity and gives correct ball bounces; the drive model sets
  that velocity every tick.
* The four suspension springs become **two downward probes** (left and right
  axle) of length `bottom + 65 cm`.  A hit means "grounded"; the surface normal
  is used to align the body and to project the velocity onto the surface.  This
  is what lets the car drive up walls and on the ceiling.
* Kinematic bodies never collide with static ones in Box2D, so `_resolve_bounds`
  clamps the car inside the arena analytically (the arena is a rectangle with a
  goal notch at each end, so the clamp is exact).
* Drive: `a = MoveForceScaler × 100 cm/s² × f(|v|/1450)`, where `f` is
  `Curve_NormalizedDriveForce`.  Braking uses `BrakeForceScaler × 100 ×
  Curve_BrakeForce(|v|)`.
* Jump: instantaneous `JumpImpulseScale × 100 = 400 cm/s` along the ground
  normal, plus `JumpForceScale × 100 = 2400 cm/s²` for `JumpForceTime = 0.25 s`
  ⇒ total Δv ≈ 1000 cm/s (measured apex 462 cm, airtime 1.97 s; see
  `tools/measure.py` and the test).
* Dodge: velocity set to `DISpeedCap = 1850 cm/s` along the stick direction.
* Boost: not present in any asset or ini — see §6.

### Curves

Decoded from `FRichCurve` keys (`InterpMode = 0 = Linear`, so evaluation is
exact):

`Curve_MaxGroundSpeed` (`pak_data/06403`/`06404`)

```
(0.0, 0.0) (1.0, 1450.0)
```

`Curve_NormalizedDriveForce` (`pak_data/06407`/`06408`)

```
(0.0, 1.0) (0.376, 0.872) (1.0, 0.0)
```

`Curve_BrakeForce` (`pak_data/06401`/`06402`)

```
(-6000, 35) (-1790, 10) (0, 0) (1790, 10) (6000, 35)
```

---

## 4. Collision matrix

`/Game/RL2D/Core/2DCollisionDefs` (`pak_data/05998.bin` + `05999.bin`), all 14
categories with their `CollidesWith` lists:

| Category | Collides with |
|---|---|
| Car | Dynamic, Ball, StaticLevel, ForceField_Car, NonStickyStatic, Car, Goal, StaticLevel_CarOnly |
| Dynamic | Ball, Bullet, StaticLevel, ForceField_Car, ForceField_Ball |
| StaticLevel | Car, Ball, Bullet, Dynamic |
| Ball | Car, Dynamic, StaticLevel, Fin, Wheel, Goal, ForceField_Ball, NonStickyStatic |
| Bullet | Bullet, Dynamic, StaticLevel |
| Fin | Ball |
| Wheel | Ball |
| Goal | Ball, Car |
| ForceField_Car | Car, Dynamic |
| ForceField_Ball | Ball, Dynamic |
| NonStickyStatic | Car, Ball |
| AudioSurface | — |
| Ring | — |
| StaticLevel_CarOnly | Car, Dynamic |

The simulator assigns one Box2D filter bit per category and derives masks from
this exact table (`sideswipe/world.py`).

---

## 5. Arena geometry

The level is authored with splines: `BP_World` (`pak_data/06439`/`06440`) builds
its `LevelBody` chains at BeginPlay via `MakeSplineCompsFromChains`, and
`Prefab_Spline_C` (`pak_data/06500`/`06501`) generates the per-spline bodies
(`OutwardBoundaryScale = 1.0075`, `KillBodyBoundaryScale = 1.5`,
`CollisionCategory = StaticLevel`).

**Those chains live inside the cooked map packages**
(`Stadium_Basic_P`, `Field_SCField`, `Field_TBotMatch_*`, `Map_*`).  Every
level-containing package in this build has obfuscated export data — the only
assets that do not parse — so the raw chains cannot be recovered statically.
That is the one part of the simulation that is not bit-exact.

What *is* exact: the sizes of each field family, read from the static-mesh
bounds.  The build ships **two complete collision layouts**; the other ten
style sets (`CityNeo`, `Mountain`, `Space`, `Tropical`, `Babby`, `Prototype`,
`Fantasy`) reuse one of them and swap materials only.

### Basic (`SM_BSC_Field_*`)

| Mesh | Pak | Origin (cm) | Box extent (cm) |
|---|---|---|---|
| `SM_BSC_Field_Pitch` | 04903 | (0, 0, 1.46) | (2129.46, 1375.80, 0) |
| `SM_BSC_Field_CeilingCircle` | 04889 | (0, 0, 2683.41) | (1790.11, 920.31, 4.15) |
| `SM_BSC_Field_Goal` | 04891 | (−1730.11, 0, 1398.97) | (1730.12, 520.94, 1410.50) |
| `SM_BSC_Field_GoalLower` | 04895 | (−2315.46, 0, 369.14) | (322.71, 158.97, 378.43) |
| `SM_BSC_Field_GoalOutline` | 04897 | (−2566.16, 0, 1278.67) | (6.16, 261.16, 517.64) |
| `SM_BSC_Field_QtrPipe` | 04913 | (−1282.36, 978.05, 190.46) | (1282.36, 821.94, 195.0) |
| `SM_BSC_Field_Outside` | 04899 | (0, 0, −40.91) | (3750.65, 2771.59, 25.05) |

### LongField (`SM_LongField_*`)

| Mesh | Pak | Origin (cm) | Box extent (cm) |
|---|---|---|---|
| `SM_LongField_Pitch` | 05404 | (0, 0, 0) | (3408.00, 1376.00, 0) |
| `SM_LongField_CeilingCircle` | 05378 | (−895.05, 0, 2683.41) | (895.05, 920.31, 4.15) |
| `SM_LongField_Goal` | 05392 | (−2368.36, 0, 1398.97) | (2368.36, 520.94, 1410.50) |
| `SM_LongField_GoalLower` | 05396 | (−3591.96, 0, 369.14) | (322.71, 158.97, 378.43) |
| `SM_LongField_GoalFrame` | 05394 | (−3854.29, 0, 1231.14) | (6.22, 512.34, 902.36) |
| `SM_LongField_QtrPipe` | 05406 | (−1921.63, −978.05, 189.0) | (1921.63, 821.94, 195.0) |
| `SM_LongField_Outside` | 05402 | (0, 0, 0) | (7600.13, 2938.97, 0) |

The two derived arenas live in `sideswipe/arena_spec.py`:

![both arenas](arenas.png)

| Quantity | Basic | LongField |
|---|---|---|
| pitch half width | 2129.46 | 3408.00 |
| ceiling | 2683.41 | 2683.41 |
| goal mouth height | 748.0 | 747.6 |
| goal depth (sideline → back wall) | 508.71 | 506.66 |
| goal front face (inside the pitch) | 1992.75 | 3269.25 |
| goal back wall | 2638.17 | 3914.66 |
| goal frame plane | 2566.16 | 3854.29 |

The goal mesh is ≈645.4 cm long on **both** fields and overlaps the pitch by
≈136.7 cm.  Using its full length as the depth (the old 645 / 2774.46 value)
put the back wall 136.3 cm past the real geometry, which let the car and ball
escape the arena.

Select an arena when constructing the environment:

```python
from sideswipe import SideswipeEnv

env = SideswipeEnv(arena="longfield")   # default
env = SideswipeEnv(arena="basic")
```

The selected `ArenaSpec` is the single source of truth: collision chains, the
kinematic car clamp, goal zones and scoring, goal centres used for aiming,
observation normalisation, reward normalisation and rendering all read
`env.spec` / `env.arena.spec`.  Nothing reads a global arena constant.

Replace the chains with real level splines any time (the spec still defines
scoring and bounds):

```python
chains = [[(x0, y0), (x1, y1), ...], ...]   # centimetres
env = SideswipeEnv(arena="basic", arena_chains=chains)
```

---

## 6. What could not be extracted (and how it is handled)

These live in native C++ (`libUE4.so`) or are absent from the cooked data.  They
are collected in `physics.json → calibration` with documented defaults, so they
can be tuned without touching code.

| Constant | Default | Why |
|---|---|---|
| `MaxBoostFuel` | 100 | no asset/ini entry |
| boost consumption | 33.3 /s | idem (100 fuel ≈ 3 s of boost) |
| boost acceleration | 3500 cm/s² | idem |
| boost speed cap | 2300 cm/s | idem |
| drive acceleration unit | 100 cm/s² per scaler | `MoveForceScaler` has no unit; chosen so 0→90 % of 1450 cm/s takes ≈0.6 s |
| jump impulse unit | 100 cm/s per scaler | same reasoning; measured apex 462 cm |
| air torque acceleration | 10 rad/s² | `AirTorque = 2000` is engine-internal |
| ball soft-cap drag rate | 22 s⁻¹ | `SoftVelocityCapDragScaler = 220` has no unit |
| ball angular drag rate | 2 s⁻¹ | idem |
| level friction | 1.0 | level fixtures come from the (missing) spline chains |

### Calibration workflow

Run the game in **Free Play / Practice**, record with a capture at 30 fps, and
fit:

1. **Drive** — from standstill, time to reach 1450 cm/s.  Adjust
   `calibration.drive_accel_unit_cm_s2`.
2. **Jump** — measure the apex height.  Adjust `jump_impulse_unit_cm_s`
   (`apex = (impulse·4 + force·24·0.25)² / (2·882)`).
3. **Boost** — time from 100 fuel to empty and the top speed.  Adjust
   `boost.consumption_per_second` / `boost.acceleration_cm_s2`.
4. **Ball drag** — hit the ball with a known impulse and fit the decay above
   1380 cm/s.  Adjust `ball_soft_cap_drag_rate_per_s`.
5. **Arena** — take one screenshot, measure pixels per centimetre from the ball
   (300 cm) and rebuild the chains with `arena_chains=`.

`docs/CALIBRATION.md` contains a ready-to-run recording/analysis helper.

---

## 7. Verification

```
python -m pytest tests -q
```

| Test | What it proves |
|---|---|
| `test_constants_match_game` | the JSON still carries the extracted values |
| `test_ball_bounce_uses_static_level_override` | `restitution 0.7` contact override works |
| `test_ball_hard_cap` / `test_ball_soft_cap_decays` | 2800 / 1380 caps |
| `test_jump_arc_and_landing` | jump clears the 300 cm ball and lands at ride height |
| `test_car_reaches_max_drive_speed` | drive curve tops out at 1450 cm/s |
| `test_car_cannot_leave_arena` | the kinematic clamp keeps the car inside |
| `test_goal_scored_and_rewarded` / `test_own_goal_is_penalised` | goal detection and reward sign |
| `test_observation_bounds_and_space` | Gymnasium API contract |
| `test_determinism` | same seed ⇒ same trajectory |
