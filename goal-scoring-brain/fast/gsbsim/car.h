// The game-match car (mechanics/vehicle.py MechanicsVehicle on top of the
// vendor sideswipe/vehicle.py Vehicle), ported line by line for milestone B.
// Every number is a double exactly as in Python; the Box2D body is float32 as
// in pybox2d.  The constants are passed in from the Python modules
// (fast/gsbsim/car_bridge.py), never retyped.
#pragma once

#include <Box2D/Box2D.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace gsb {

// ---- Python numerics -------------------------------------------------------
struct DL { double hi, lo; };
static inline DL dl_fast_sum(double a, double b) { double x = a + b; double z = x - a; return {x, b - z}; }
static inline DL dl_mul(double x, double y) { double z = x * y; return {z, std::fma(x, y, -z)}; }
static double vector_norm2(double a, double b) {   // CPython 3.11 math.hypot(a, b)
    double v[2] = {std::fabs(a), std::fabs(b)};
    double max = v[0] > v[1] ? v[0] : v[1];
    if (std::isnan(v[0]) || std::isnan(v[1])) return NAN;
    if (std::isinf(max)) return max;
    if (max == 0.0) return max;
    int e; std::frexp(max, &e);
    if (e < -1023) {   // subnormal: never in this simulator
        return std::hypot(a, b);
    }
    double scale = std::ldexp(1.0, -e);
    double csum = 1.0, f1 = 0.0, f2 = 0.0;
    for (int i = 0; i < 2; ++i) {
        double x = v[i] * scale;
        DL pr = dl_mul(x, x); DL sm = dl_fast_sum(csum, pr.hi);
        csum = sm.hi; f1 += pr.lo; f2 += sm.lo;
    }
    double h = std::sqrt(csum - 1.0 + (f1 + f2));
    DL pr = dl_mul(-h, h); DL sm = dl_fast_sum(csum, pr.hi);
    csum = sm.hi; f1 += pr.lo; f2 += sm.lo;
    double x = csum - 1.0 + (f1 + f2);
    h += x / (2.0 * h);
    return h / scale;
}
static inline double py_hypot(double a, double b) { return vector_norm2(a, b); }
static inline double py_min(double a, double b) { return (b < a) ? b : a; }
static inline double py_max(double a, double b) { return (b > a) ? b : a; }
static inline double py_mod(double vx, double wx) {   // CPython float %
    double mod = std::fmod(vx, wx);
    if (mod != 0.0) { if ((wx < 0) != (mod < 0)) mod += wx; }
    else mod = std::copysign(0.0, wx);
    return mod;
}
static const double PI = 3.141592653589793;
static inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline double move_toward(double v, double target, double step) {
    if (v < target) return py_min(v + step, target);
    return py_max(v - step, target);
}
static inline double lerp_angle(double a, double b, double t) {
    double d = py_mod(b - a + PI, 2 * PI) - PI;
    return a + d * t;
}

struct Curve {   // sideswipe/curves.py RichCurve (keys already sorted)
    std::vector<double> t, v;
    double eval(double x) const {
        size_t n = t.size();
        if (x <= t[0]) return v[0];
        if (x >= t[n - 1]) return v[n - 1];
        size_t lo = 0, hi = n - 1;
        while (hi - lo > 1) { size_t mid = (lo + hi) / 2; if (t[mid] <= x) lo = mid; else hi = mid; }
        double t0 = t[lo], v0 = v[lo], t1 = t[hi], v1 = v[hi];
        if (t1 == t0) return v1;
        double a = (x - t0) / (t1 - t0);
        return v0 + (v1 - v0) * a;
    }
};

// ---- constants (from the Python modules) ------------------------------------
struct CarConst {
    double accel_unit, air_torque_accel, align_rate, ride_height, roll_resist, susp_len, susp_x;
    uint16 ground_mask;
    double brake_force_scaler, move_force_scaler, jump_cancel, jump_force_time, max_fuel, air_damping;
    double bottom, half_len;
    Curve brake, drive;
    bool has_coast_fraction; double coast_fraction;
    double moving_away, throttle_min_align, turn_drive_delay, air_control_gain, air_roll_speed;
    double max_angvel, hard_speed, dodge_spin, coyote, tip_rest, tip_rate, flip_margin, flip_cooldown, flip_roll_window;
    bool hold_uses_brake;
    std::vector<double> prehold;
    std::vector<std::pair<double, double>> poly;   // _poly_local (cm)
    // arena
    double a, d, g, c, floor, goal_top;
    std::vector<double> arcs;                       // 5 per arc: cx, cy, r, sx, sy
};

struct Params {   // VehicleParams
    double gravity, jump_impulse, jump_force, double_jump_scale, drive_accel_scale, max_drive_speed,
        coast_decel, boost_accel, boost_cap, boost_consumption, boost_regen, dodge_speed, dodge_free_fall,
        air_control_rate, air_control_accel, turn_time, sticky_accel;
};

enum Ev : uint32_t {
    EV_BOOST_REFILL = 1u << 0, EV_GROUND_JUMP = 1u << 1, EV_BOOST_REJECTED = 1u << 2, EV_JUMP_RELEASED = 1u << 3,
    EV_JUMP_THRUST = 1u << 4, EV_COYOTE_JUMP = 1u << 5, EV_DODGE = 1u << 6, EV_AIR_DODGE_NO_JUMP = 1u << 7,
    EV_AIR_JUMP = 1u << 8, EV_DOUBLE_JUMP = 1u << 9, EV_JUMP_REJECTED = 1u << 10, EV_TURNAROUND = 1u << 11,
    EV_AIR_CONTROL = 1u << 12, EV_AIR_ROLL = 1u << 13, EV_TIP_OVER = 1u << 14,
};

struct Hit { double dist, px, py, nx, ny; };

class RayCB : public b2RayCastCallback {
public:
    uint16 mask; b2Body* ignore; bool hit = false; float best = 0.f; b2Vec2 point, normal;
    float32 ReportFixture(b2Fixture* f, const b2Vec2& p, const b2Vec2& n, float32 fraction) override {
        if (mask && !(f->GetFilterData().categoryBits & mask)) return -1.0f;
        if (ignore && f->GetBody() == ignore) return -1.0f;
        if (!hit || fraction < best) { hit = true; best = fraction; point = p; normal = n; }
        return fraction;
    }
};

struct Action {
    double move = 0, fx = 0, fy = 0, air_roll = 0, air_control = 0;
    bool jump = false, boost = false, has_stick = false;
    double sx = 0, sy = 0;   // the raw stick (before the dead zone)
};

struct Car {
    const CarConst* K = nullptr;
    Params P{};
    b2World* world = nullptr;
    b2Body* body = nullptr;
    // vendor Vehicle state
    double pos[2] = {0, 0}, vel[2] = {0, 0}, angle = 0, angvel = 0;
    bool grounded = false; double normal[2] = {0, 1};
    long jumps_used = 0; double jump_thrust = 0; double jump_axis[2] = {0, 1};
    double air_time = 0, boost = 100, goal_timer = 0, air_lock = 0;
    // MechanicsVehicle state
    double team_facing = 1, facing = 1, turn_timer = 0; long turn_count = 0;
    double stick[2] = {0, 0}; long stick_frames = 0; double detach_v = 0;
    long long mech_seed = 0; long long draws = 0;
    bool jump_prev = false, flip_available = false;
    double dodge_timer = 0, dodge_elapsed = 0; bool jump_hold_active = false;
    double last_dodge_local[2] = {0, 0}, last_dodge_world[2] = {0, 0};
    uint32_t events = 0;
    long flip_reset_count = 0, stall_count = 0, recovery_landings = 0, rejected_jump_count = 0, rejected_boost_count = 0;
    double air_roll_time = 0, air_control_time = 0, sim_time = 0, air_roll_last_time = -1;
    double flip_reset_cooldown = 0, was_airborne_for = 0; long landing_count = 0;
    bool grounded_at_pre = false; double coyote_time = 0;
    bool has_tip_prev = false; double tip_prev[2] = {0, 0}; double tip_rest_s = 0;

    double logical_offset() const { return facing > 0 ? 0.0 : PI; }
    void right(double& x, double& y) const { x = std::cos(angle); y = std::sin(angle); }
    void up(double& x, double& y) const { x = -std::sin(angle); y = std::cos(angle); }
    void forward(double& x, double& y) const { double a = angle + logical_offset(); x = std::cos(a); y = std::sin(a); }
    double logical_angle() const { return angle + logical_offset(); }

    void write_body() {
        body->SetTransform(b2Vec2((float)(pos[0] * 0.01), (float)(pos[1] * 0.01)), (float)angle);
        body->SetLinearVelocity(b2Vec2((float)(vel[0] * 0.01), (float)(vel[1] * 0.01)));
        body->SetAngularVelocity((float)angvel);
        body->SetAwake(true);
    }

    int probe(Hit* hits) const {
        double ux, uy; up(ux, uy);
        double dx = -ux, dy = -uy;
        double rx, ry; right(rx, ry);
        double length = K->bottom + K->susp_len;
        int n = 0;
        const double sxs[2] = {-K->susp_x, K->susp_x};
        for (int i = 0; i < 2; ++i) {
            double sx = sxs[i];
            double px = pos[0] + rx * sx, py = pos[1] + ry * sx;
            b2Vec2 p1((float)(px * 0.01), (float)(py * 0.01));
            b2Vec2 p2((float)((px + dx * length) * 0.01), (float)((py + dy * length) * 0.01));
            RayCB cb; cb.mask = K->ground_mask; cb.ignore = body;
            world->RayCast(&cb, p1, p2);
            if (cb.hit) {
                hits[n++] = {(double)cb.best * length, (double)cb.point.x * 100.0, (double)cb.point.y * 100.0,
                             (double)cb.normal.x, (double)cb.normal.y};
            }
        }
        return n;
    }

    double coast_decel(double vt) const {
        if (!K->has_coast_fraction) return P.coast_decel;
        return (P.coast_decel / K->roll_resist) * K->coast_fraction * K->brake_force_scaler * K->accel_unit *
               K->brake.eval(py_min(std::fabs(vt), 6000.0));
    }
    double uniform() {
        draws += 1;
        uint64_t z = (uint64_t)mech_seed * 0x9E3779B97F4A7C15ULL + (uint64_t)draws * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return (double)(z >> 11) / (double)(1ULL << 53);
    }
    void turn_around() { facing = -facing; turn_timer = P.turn_time; turn_count += 1; events |= EV_TURNAROUND; }
    static void unit(double x, double y, double& ux, double& uy) {
        double n = py_hypot(x, y);
        if (n < 1e-12) { ux = 0.0; uy = 0.0; return; }
        ux = x / n; uy = y / n;
    }
    void cap_speed(double cap) {
        double s = py_hypot(vel[0], vel[1]);
        if (s > cap && s > 0) { double k = cap / s; vel[0] = vel[0] * k; vel[1] = vel[1] * k; }
    }
    void apply_boost(double dx, double dy, double dt) {
        vel[0] += dx * P.boost_accel * dt;
        vel[1] += dy * P.boost_accel * dt;
        boost = py_max(0.0, boost - P.boost_consumption * dt);
        double speed = py_hypot(vel[0], vel[1]);
        if (speed > P.boost_cap) { double k = P.boost_cap / speed; vel[0] *= k; vel[1] *= k; }
    }
    void first_jump(double nx, double ny) {
        jumps_used = 1;
        double speed = P.jump_impulse;
        double vn = vel[0] * nx + vel[1] * ny;
        if (vn < 0.0) { vel[0] -= nx * vn * K->jump_cancel; vel[1] -= ny * vn * K->jump_cancel; }
        vel[0] += nx * speed; vel[1] += ny * speed;
        jump_axis[0] = nx; jump_axis[1] = ny;
        jump_thrust = K->jump_force_time;
        air_lock = 0.14; grounded = false; flip_available = true; detach_v = 0.0;
    }
    void air_jump() {
        jumps_used = 1;
        double speed = P.jump_impulse * P.double_jump_scale;
        double ux, uy; up(ux, uy);
        vel[0] += ux * speed; vel[1] += uy * speed;
        jump_axis[0] = ux; jump_axis[1] = uy;
        jump_thrust = K->jump_force_time * 0.5;
        flip_available = true; air_lock = 0.10;
    }
    void double_jump() {
        jumps_used = 2;
        double speed = P.jump_impulse * P.double_jump_scale;
        double ux, uy; up(ux, uy);
        vel[0] += ux * speed; vel[1] += uy * speed;
        jump_axis[0] = ux; jump_axis[1] = uy;
        jump_thrust = K->jump_force_time * 0.5;
        flip_available = false; air_lock = 0.10;
    }
    void dodge(double lx, double ly) {
        double dlx, dly; unit(lx, ly, dlx, dly);
        if (dlx == 0.0 && dly == 0.0) return;
        double fx, fy, ux, uy; forward(fx, fy); up(ux, uy);
        double dx, dy; unit(fx * dlx + ux * dly, fy * dlx + uy * dly, dx, dy);
        jumps_used = 2;
        double speed = P.dodge_speed;
        vel[0] = dx * speed; vel[1] = dy * speed;
        vel[1] -= P.dodge_free_fall;
        double spin;
        if (std::fabs(dlx) >= 0.20) spin = -K->dodge_spin * (dlx > 0.0 ? 1.0 : -1.0);
        else spin = K->dodge_spin * (dly >= 0.0 ? 1.0 : -1.0);
        angvel = spin * facing;
        jump_thrust = 0.0; jump_hold_active = false; flip_available = false;
        dodge_timer = 0.40; dodge_elapsed = 0.0; air_lock = 0.14;
        last_dodge_local[0] = dlx; last_dodge_local[1] = dly;
        last_dodge_world[0] = dx; last_dodge_world[1] = dy;
    }
    void air_jump_press(double fx, double fy, bool raw_stick) {
        if (raw_stick) {
            double sx = stick[0], sy = stick[1];
            long held_before = stick_frames - 1 > 0 ? stick_frames - 1 : 0;
            double share = held_before >= (long)K->prehold.size() ? 1.0 : K->prehold[held_before];
            if (!(sx == 0.0 && sy == 0.0) && (share >= 1.0 || (share > 0.0 && uniform() < share))) {
                double fwx, fwy, ux, uy; forward(fwx, fwy); up(ux, uy);
                fx = sx * fwx + sy * fwy;
                fy = sx * ux + sy * uy;
            } else { fx = 0.0; fy = 0.0; }
        }
        bool has_dir = std::fabs(fx) + std::fabs(fy) > 1e-9;
        if (jumps_used == 0) {
            if (coyote_time > 0.0) { first_jump(normal[0], normal[1]); events |= EV_COYOTE_JUMP; }
            else if (has_dir) { dodge(fx, fy); flip_available = false; events |= EV_DODGE | EV_AIR_DODGE_NO_JUMP; }
            else { air_jump(); events |= EV_AIR_JUMP; }
        } else if (jumps_used == 1) {
            if (has_dir) { dodge(fx, fy); flip_available = false; events |= EV_DODGE; }
            else { double_jump(); events |= EV_DOUBLE_JUMP; }
        } else {
            rejected_jump_count += 1; events |= EV_JUMP_REJECTED;
        }
    }
    void air_stick_control(double dt) {
        double sx = stick[0], sy = stick[1];
        if (sx == 0.0 && sy == 0.0) return;
        if (turn_timer > 0.0) { angvel = move_toward(angvel, 0.0, P.air_control_accel * dt); return; }
        double target = std::atan2(sy, sx);
        double err = py_mod(target - logical_angle() + PI, 2.0 * PI) - PI;
        if (std::fabs(err) > PI / 2.0 + 1e-6) {
            turn_around(); angvel = 0.0; air_control_time += dt; events |= EV_AIR_CONTROL; return;
        }
        double want = std::copysign(py_min(P.air_control_rate, K->air_control_gain * std::fabs(err)), err);
        angvel = move_toward(angvel, want, P.air_control_accel * dt);
        air_control_time += dt; events |= EV_AIR_CONTROL;
    }
    void tip_over_if_resting(double dt, const Action& act) {
        double p0 = pos[0], p1 = pos[1];
        bool had_prev = has_tip_prev; double prev1 = tip_prev[1];
        has_tip_prev = true; tip_prev[0] = p0; tip_prev[1] = p1;
        bool neutral = !act.has_stick || (act.sx == 0.0 && act.sy == 0.0);
        if (!had_prev || !neutral || dt <= 0.0) { tip_rest_s = 0.0; return; }
        double v_n = (p1 - prev1) / dt;
        tip_rest_s = std::fabs(v_n) < 5.0 ? (tip_rest_s + dt) : 0.0;
        if (tip_rest_s < K->tip_rest) return;
        double diff = py_mod(0.0 - angle + PI, 2 * PI) - PI;
        angvel = clampd(diff * 10.0, -K->tip_rate, K->tip_rate);
        events |= EV_TIP_OVER;
    }

    void pre_step(double dt, const Action& act) {
        const Params& p = P;
        sim_time += dt;
        events = 0;
        flip_reset_cooldown = py_max(0.0, flip_reset_cooldown - dt);
        if (dodge_timer > 0.0) { dodge_timer = py_max(0.0, dodge_timer - dt); dodge_elapsed += dt; }
        if (turn_timer > 0.0) turn_timer = py_max(0.0, turn_timer - dt);
        const b2Vec2& bp = body->GetPosition();
        pos[0] = (double)bp.x * 100.0; pos[1] = (double)bp.y * 100.0;
        angle = (double)body->GetAngle();
        angvel = (double)body->GetAngularVelocity();

        double move = act.move;
        bool jump_held = act.jump, boost_on = act.boost;
        double fx = act.fx, fy = act.fy, air_roll = act.air_roll, air_control = act.air_control;
        if (act.has_stick) {
            double sx = act.sx, sy = act.sy;
            if (std::fabs(sx) < 0.05 && std::fabs(sy) < 0.05) { sx = 0.0; sy = 0.0; }
            if (sx == 0.0 && sy == 0.0) stick_frames = 0;
            else if (sx == stick[0] && sy == stick[1]) stick_frames += 1;
            else stick_frames = 1;
            stick[0] = sx; stick[1] = sy;
        }
        bool jump_pressed = jump_held && !jump_prev;
        bool jump_released = !jump_held && jump_prev;
        jump_prev = jump_held;
        grounded_at_pre = grounded;

        Hit hits[2]; int nh = probe(hits);
        bool was_grounded = grounded;
        if (air_lock > 0.0) air_lock = py_max(0.0, air_lock - dt);
        double n0x, n0y;
        if (nh) {
            double sx = 0.0, sy = 0.0;
            for (int i = 0; i < nh; ++i) sx += hits[i].nx;
            for (int i = 0; i < nh; ++i) sy += hits[i].ny;
            double ln0 = py_hypot(sx, sy); if (ln0 == 0.0) ln0 = 1.0;
            n0x = sx / ln0; n0y = sy / ln0;
        } else { n0x = normal[0]; n0y = normal[1]; }
        bool moving_away = (vel[0] * n0x + vel[1] * n0y) > K->moving_away;
        grounded = nh > 0 && air_lock <= 0.0 && !moving_away;
        if (nh) {
            double closest = hits[0].dist; for (int i = 1; i < nh; ++i) closest = py_min(closest, hits[i].dist);
            double sx = 0.0, sy = 0.0;
            for (int i = 0; i < nh; ++i) if (hits[i].dist <= closest + 12.0) sx += hits[i].nx;
            for (int i = 0; i < nh; ++i) if (hits[i].dist <= closest + 12.0) sy += hits[i].ny;
            double ln = py_hypot(sx, sy); if (ln == 0.0) ln = 1.0;
            normal[0] = sx / ln; normal[1] = sy / ln;
        }
        if (!boost_on && nh >= 2 && boost < K->max_fuel) {
            boost = py_min(K->max_fuel, boost + p.boost_regen * dt);
            events |= EV_BOOST_REFILL;
        }
        if (grounded) {
            air_time = 0.0; was_airborne_for = 0.0; coyote_time = 0.0;
            jumps_used = 0; flip_available = true; jump_thrust = 0.0;
            double nx = normal[0], ny = normal[1];
            double tx = ny, ty = -nx;
            double target = std::atan2(ny, nx) - PI / 2;
            angle = lerp_angle(angle, target, py_min(1.0, K->align_rate * dt));
            angvel = 0.0;
            if (act.has_stick && move < -0.05 && turn_timer <= 0.0) { turn_around(); move = -move; }
            double vn = vel[0] * nx + vel[1] * ny;
            double vt = vel[0] * tx + vel[1] * ty;
            vel[0] = vel[0] - nx * vn; vel[1] = vel[1] - ny * vn;
            double max_speed = p.max_drive_speed;
            bool boosting = boost_on && boost > 0.0;
            double limit = boosting ? p.boost_cap : max_speed;
            double drive_sign = 1.0;
            double fwx, fwy; forward(fwx, fwy);
            double dot_forward_t = fwx * tx + fwy * ty;
            if (dot_forward_t < 0.0) drive_sign = -1.0;
            if (act.has_stick && std::fabs(move) < K->throttle_min_align) move = 0.0;
            double driven = move * drive_sign;
            double g_t = -p.gravity * ty;
            bool stick_held = act.has_stick && !(stick[0] == 0.0 && stick[1] == 0.0);
            if (std::fabs(vt) > limit) {
                vt = move_toward(vt, std::copysign(limit, vt), 1500.0 * dt);
            } else if (std::fabs(driven) > 0.05) {
                if (driven * vt < -1.0) {
                    double force = K->brake.eval(py_min(std::fabs(vt), 6000.0));
                    double decel = K->brake_force_scaler * K->accel_unit * force * py_min(1.0, std::fabs(driven));
                    vt = move_toward(vt, 0.0, decel * dt);
                } else {
                    double f = K->drive.eval(py_min(std::fabs(vt) / max_speed, 1.0));
                    double accel = K->move_force_scaler * K->accel_unit * f * p.drive_accel_scale;
                    if (turn_timer > py_max(0.0, p.turn_time - K->turn_drive_delay)) accel = 0.0;
                    vt += accel * driven * dt;
                    vt = clampd(vt, -limit, limit);
                }
            } else if (stick_held) {
                double decel = p.coast_decel;
                if (K->hold_uses_brake)
                    decel = py_max(decel, K->brake_force_scaler * K->accel_unit * K->brake.eval(py_min(std::fabs(vt), 6000.0)));
                vt = move_toward(vt, 0.0, decel * dt);
                if (std::fabs(vt) <= std::fabs(g_t) * dt * 1.5) { vt = 0.0; g_t = 0.0; }
            } else {
                vt = move_toward(vt, 0.0, coast_decel(vt) * dt);
            }
            vt += g_t * dt;
            double g_n = -p.gravity * ny;
            double away = g_n - p.sticky_accel;
            if (away > 0.0) detach_v += away * dt; else detach_v = 0.0;
            vel[0] = tx * vt + nx * detach_v; vel[1] = ty * vt + ny * detach_v;
            if (jump_pressed) { first_jump(normal[0], normal[1]); events |= EV_GROUND_JUMP; }
            if (boost_on && boost > 0.0) apply_boost(tx * drive_sign, ty * drive_sign, dt);
            else if (boost_on) { rejected_boost_count += 1; events |= EV_BOOST_REJECTED; }
            cap_speed(K->hard_speed);
        } else {
            detach_v = 0.0;
            air_time += dt;
            if (was_grounded) was_airborne_for = 0.0; else was_airborne_for += dt;
            coyote_time = py_max(0.0, coyote_time - dt);
            vel[1] -= p.gravity * dt;
            if (jump_pressed) air_jump_press(fx, fy, act.has_stick);
            if (dodge_timer <= 0.0) {
                if (act.has_stick) air_stick_control(dt);
                else if (std::fabs(air_roll) > 0.05) {
                    double target = std::copysign(K->air_roll_speed, air_roll);
                    angvel = move_toward(angvel, target, 60.0 * dt);
                    air_roll_time += dt; air_roll_last_time = sim_time; events |= EV_AIR_ROLL;
                } else {
                    angvel += air_control * facing * K->air_torque_accel * dt;
                    if (std::fabs(air_control) > 0.05) { air_control_time += dt; events |= EV_AIR_CONTROL; }
                }
                if (!(act.has_stick && !(stick[0] == 0.0 && stick[1] == 0.0)))
                    angvel -= angvel * K->air_damping * dt;
                angvel = clampd(angvel, -K->max_angvel, K->max_angvel);
                tip_over_if_resting(dt, act);
            } else {
                angvel -= angvel * 0.5 * dt;
            }
            if (boost_on && boost > 0.0) { double fwx, fwy; forward(fwx, fwy); apply_boost(fwx, fwy, dt); }
            else if (boost_on) { rejected_boost_count += 1; events |= EV_BOOST_REJECTED; }
            cap_speed(K->hard_speed);
        }
        if (jump_released) { jump_thrust = 0.0; jump_hold_active = false; events |= EV_JUMP_RELEASED; }
        if (jump_thrust > 0.0) {
            if (!jump_held) jump_thrust = 0.0;
            else {
                double step = py_min(dt, jump_thrust);
                double rate = p.jump_force;
                vel[0] += jump_axis[0] * rate * step;
                vel[1] += jump_axis[1] * rate * step;
                jump_thrust -= step;
                jump_hold_active = true; events |= EV_JUMP_THRUST;
            }
        }
        cap_speed(K->hard_speed);
        angvel = clampd(angvel, -K->max_angvel, K->max_angvel);
        write_body();
    }

    void rotated_extents(double& mnx, double& mxx, double& mny, double& mxy) const {
        double c = std::cos(angle), s = std::sin(angle);
        bool first = true;
        for (auto& pt : K->poly) {
            double x = c * pt.first - s * pt.second, y = s * pt.first + c * pt.second;
            if (first) { mnx = mxx = x; mny = mxy = y; first = false; }
            else { mnx = py_min(mnx, x); mxx = py_max(mxx, x); mny = py_min(mny, y); mxy = py_max(mxy, y); }
        }
    }
    void resolve_corner_arcs() {
        double c = std::cos(angle), s = std::sin(angle);
        size_t na = K->arcs.size() / 5;
        for (int it = 0; it < 3; ++it) {
            double worst = 0.0; bool have = false; double push[2] = {0, 0};
            for (auto& pt : K->poly) {
                double vx = pos[0] + c * pt.first - s * pt.second;
                double vy = pos[1] + s * pt.first + c * pt.second;
                for (size_t k = 0; k < na; ++k) {
                    const double* A = &K->arcs[5 * k];
                    double dx = vx - A[0], dy = vy - A[1];
                    if (A[3] * dx <= 0.0 || A[4] * dy <= 0.0) continue;
                    double d = py_hypot(dx, dy);
                    if (d > A[2] && d - A[2] > worst) { worst = d - A[2]; push[0] = -dx / d; push[1] = -dy / d; have = true; }
                }
            }
            if (!have) return;
            pos[0] += push[0] * worst; pos[1] += push[1] * worst;
            double v_out = -(vel[0] * push[0] + vel[1] * push[1]);
            if (v_out > 0.0) { vel[0] += push[0] * v_out; vel[1] += push[1] * v_out; }
        }
    }
    void resolve_bounds() {
        double a = K->a, d = K->d, g = K->g, c = K->c, floor = K->floor;
        double mnx, mxx, mny, mxy; rotated_extents(mnx, mxx, mny, mxy);
        double x = pos[0], y = pos[1], vx = vel[0], vy = vel[1];
        double top_y = y + mxy;
        bool fits;
        if (floor > 0.0) fits = y + mny >= floor && top_y <= K->goal_top;
        else fits = top_y <= g;
        double x_min, x_max;
        if (fits) { x_min = -a - d - mnx; x_max = a + d - mxx; }
        else { x_min = -a - mnx; x_max = a - mxx; }
        double y_min = -mny, y_max = c - mxy;
        if (x < x_min) { x = x_min; vx = py_max(vx, 0.0); }
        else if (x > x_max) { x = x_max; vx = py_min(vx, 0.0); }
        if (floor > 0.0 && std::fabs(x) > a) { y_min = floor - mny; y_max = K->goal_top - mxy; }
        if (y < y_min) { y = y_min; vy = py_max(vy, 0.0); }
        else if (y > y_max) { y = y_max; vy = py_min(vy, 0.0); }
        pos[0] = x; pos[1] = y; vel[0] = vx; vel[1] = vy;
        if (!K->arcs.empty()) resolve_corner_arcs();
    }

    void post_step(double dt) {
        (void)dt;
        bool was_airborne = !grounded_at_pre || !grounded;
        const b2Vec2& bp = body->GetPosition();
        pos[0] = (double)bp.x * 100.0; pos[1] = (double)bp.y * 100.0;
        angle = (double)body->GetAngle();
        angvel = (double)body->GetAngularVelocity();
        Hit hits[2]; int nh = probe(hits);
        if (nh) {
            double sx = 0.0, sy = 0.0;
            for (int i = 0; i < nh; ++i) sx += hits[i].nx;
            for (int i = 0; i < nh; ++i) sy += hits[i].ny;
            double ln = py_hypot(sx, sy); if (ln == 0.0) ln = 1.0;
            double nx = sx / ln, ny = sy / ln;
            bool away = (vel[0] * nx + vel[1] * ny) > K->moving_away;
            if (!away) {
                double closest = hits[0].dist; for (int i = 1; i < nh; ++i) closest = py_min(closest, hits[i].dist);
                double sum = 0.0; int cnt = 0;
                for (int i = 0; i < nh; ++i) if (hits[i].dist <= closest + 12.0) { sum += hits[i].dist; cnt++; }
                double avg = sum / cnt;
                double corr = avg - (K->bottom + K->ride_height);
                if (detach_v > 0.0 && corr > 0.0) corr = 0.0;
                pos[0] -= nx * corr; pos[1] -= ny * corr;
                grounded = air_lock <= 0.0;
                normal[0] = nx; normal[1] = ny;
            } else grounded = false;
        } else grounded = false;
        resolve_bounds();
        Hit h2[2]; int n2 = probe(h2);
        if (n2) {
            double sx = 0.0, sy = 0.0;
            for (int i = 0; i < n2; ++i) sx += h2[i].nx;
            for (int i = 0; i < n2; ++i) sy += h2[i].ny;
            double ln = py_hypot(sx, sy); if (ln == 0.0) ln = 1.0;
            double nx = sx / ln, ny = sy / ln;
            bool away = (vel[0] * nx + vel[1] * ny) > K->moving_away;
            normal[0] = nx; normal[1] = ny;
            grounded = !away && air_lock <= 0.0;
        } else grounded = false;
        if (grounded) {
            if (was_airborne && was_airborne_for > 0.10) recovery_landings += 1;
            jumps_used = 0; flip_available = true; dodge_timer = 0.0; jump_thrust = 0.0; air_time = 0.0;
        } else if (coyote_time <= 0.0 && was_airborne_for <= 0.0) {
            coyote_time = K->coyote;
        }
        write_body();
    }


    // MechanicsVehicle._reset_game_state / reset / set_pose
    void reset_game_state() { facing = team_facing; turn_timer = 0.0; turn_count = 0; stick[0] = stick[1] = 0.0; stick_frames = 0; detach_v = 0.0; }
    void body_pose(double x, double y, double body_angle, double vx, double vy, double w) {
        body->SetTransform(b2Vec2((float)(x * 0.01), (float)(y * 0.01)), (float)body_angle);
        body->SetLinearVelocity(b2Vec2((float)(vx * 0.01), (float)(vy * 0.01)));
        body->SetAngularVelocity((float)w);
        body->SetAwake(true);
    }
    void reset(double x, double y, double ang) {
        reset_game_state();
        double body_angle = ang - logical_offset();
        body->SetTransform(b2Vec2((float)(x * 0.01), (float)(y * 0.01)), (float)body_angle);
        body->SetLinearVelocity(b2Vec2(0.0f, 0.0f));
        body->SetAngularVelocity(0.0f);
        body->SetAwake(true);
        pos[0] = x; pos[1] = y; vel[0] = 0.0; vel[1] = 0.0; angle = body_angle; angvel = 0.0;
        grounded = false; normal[0] = 0.0; normal[1] = 1.0; jumps_used = 0; jump_thrust = 0.0;
        jump_axis[0] = 0.0; jump_axis[1] = 1.0; air_time = 0.0; boost = K->max_fuel; goal_timer = 0.0; air_lock = 0.0;
        jump_prev = false; flip_available = false; dodge_timer = 0.0; dodge_elapsed = 0.0; jump_hold_active = false;
        events = 0; flip_reset_count = 0; stall_count = 0; recovery_landings = 0; rejected_jump_count = 0;
        rejected_boost_count = 0; air_roll_time = 0.0; air_control_time = 0.0; sim_time = 0.0; air_roll_last_time = -1.0;
        flip_reset_cooldown = 0.0; was_airborne_for = 0.0; landing_count = 0; grounded_at_pre = false; coyote_time = 0.0;
    }
    void set_pose(double x, double y, double ang, double vx, double vy, double w, long ju, bool has_boost, double bst, bool gr) {
        reset_game_state();
        double body_angle = ang - logical_offset();
        body->SetTransform(b2Vec2((float)(x * 0.01), (float)(y * 0.01)), (float)body_angle);
        body->SetLinearVelocity(b2Vec2((float)(vx * 0.01), (float)(vy * 0.01)));
        body->SetAngularVelocity((float)w);
        body->SetAwake(true);
        pos[0] = x; pos[1] = y; vel[0] = vx; vel[1] = vy; angle = body_angle; angvel = w;
        grounded = gr; normal[0] = 0.0; normal[1] = 1.0; jumps_used = ju; flip_available = ju <= 1;
        jump_thrust = 0.0; air_time = 0.0; air_lock = 0.0; dodge_timer = 0.0; dodge_elapsed = 0.0; grounded_at_pre = gr;
        if (has_boost) boost = py_max(0.0, py_min(K->max_fuel, bst));
    }
    // MechanicsVehicle.observe_ball_contact -> 0 none, 1 stall, 2 flip reset
    int observe_ball_contact(double bx, double by, double ball_radius, bool has_point) {
        if (!has_point || grounded) return 0;
        if (flip_reset_cooldown > 0.0) return 0;
        double c = std::cos(angle), s = std::sin(angle);
        double w[2][2];
        const double sxs[2] = {-K->susp_x, K->susp_x};
        for (int i = 0; i < 2; ++i) {
            double lx = sxs[i], ly = -K->bottom;
            w[i][0] = pos[0] + c * lx - s * ly; w[i][1] = pos[1] + s * lx + c * ly;
        }
        double limit = ball_radius + K->flip_margin;
        double d0 = py_hypot(w[0][0] - bx, w[0][1] - by), d1 = py_hypot(w[1][0] - bx, w[1][1] - by);
        if (d0 > limit || d1 > limit) return 0;
        bool rolling = (sim_time - air_roll_last_time) <= K->flip_roll_window;
        flip_reset_cooldown = K->flip_cooldown;
        if (rolling) { angvel = 0.0; jump_thrust = 0.0; stall_count += 1; return 1; }
        jumps_used = 1; flip_available = true; flip_reset_count += 1; return 2;
    }
};

}  // namespace gsb
