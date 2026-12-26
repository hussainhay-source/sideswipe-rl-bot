// gsbfast: a C++ copy of the training observation pipeline (GSB phase 1).
//
// screen projector (observations/screen.py ScreenProjector.project)
//   -> live ObservationBridge.build (live/bridge.py: SceneCalibration,
//      velocity / heading estimates, ShadowMechanics, boost fuel)
//   -> ObservationV2.build (observations/v2.py, the bridge's snapshot)
//   -> ObservationV3.project (52 kept fields) -> colour mirror.
//
// It must give the SAME numbers as the Python code, bit for bit:
// * the random draws come from the env's own numpy Generator (its bit
//   generator capsule) through numpy's own random_standard_normal, in the
//   same order and number as the Python code;
// * math.hypot is CPython 3.11's vector_norm (not the C library hypot);
// * Python's round() is round-half-even (nearbyint);
// * the C library cos / sin / atan2 / pow are the same ucrtbase functions
//   CPython calls; build with /fp:precise (no contraction, no fast math).
// fast/check_equivalence.py compares it with the Python pipeline.

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <numpy/random/bitgen.h>

#include <cfloat>
#include <cmath>
#include <deque>
#include <vector>
#include <cstdlib>
#include <immintrin.h>
#include <intrin.h>

extern "C" double random_standard_normal(bitgen_t* bitgen_state);

// ---------------------------------------------------------------------------
// CPython 3.11 math.hypot (Modules/mathmodule.c vector_norm, n = 2)
// ---------------------------------------------------------------------------
struct DL { double hi, lo; };
static inline DL dl_fast_sum(double a, double b) {
    double x = a + b; double z = x - a; double y = b - z; return {x, y};
}
static inline DL dl_mul(double x, double y) {
    double z = x * y; double zz = std::fma(x, y, -z); return {z, zz};
}
static double vector_norm(int n, double* vec, double max, bool found_nan) {
    if (std::isinf(max)) return max;
    if (found_nan) return NAN;
    if (max == 0.0 || n <= 1) return max;
    int max_e; std::frexp(max, &max_e);
    if (max_e < -1023) {
        for (int i = 0; i < n; ++i) vec[i] /= DBL_MIN;
        return DBL_MIN * vector_norm(n, vec, max / DBL_MIN, found_nan);
    }
    double scale = std::ldexp(1.0, -max_e);
    double csum = 1.0, frac1 = 0.0, frac2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = vec[i] * scale;
        DL pr = dl_mul(x, x);
        DL sm = dl_fast_sum(csum, pr.hi);
        csum = sm.hi; frac1 += pr.lo; frac2 += sm.lo;
    }
    double h = std::sqrt(csum - 1.0 + (frac1 + frac2));
    DL pr = dl_mul(-h, h);
    DL sm = dl_fast_sum(csum, pr.hi);
    csum = sm.hi; frac1 += pr.lo; frac2 += sm.lo;
    double x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    return h / scale;
}
static double py_hypot(double a, double b) {
    double v[2] = {std::fabs(a), std::fabs(b)};
    double max = 0.0; bool nan = false;
    for (double x : v) { nan |= std::isnan(x); if (x > max) max = x; }
    return vector_norm(2, v, max, nan);
}
static inline double py_round(double x) { return std::nearbyint(x); }  // half-even
static inline double py_min(double a, double b) { return (b < a) ? b : a; }  // min(a, b)
static inline double py_max(double a, double b) { return (b > a) ? b : a; }  // max(a, b)

// ---------------------------------------------------------------------------
struct Box { double x0, y0, x1, y1; };
struct OptPt { bool ok = false; double x = 0, y = 0; };
struct OptBox { bool ok = false; Box b{}; };

struct Frame {
    OptPt ball, car, opp;
    OptBox ball_bbox, car_bbox, opp_bbox;
    bool jump_available = false, boost_available = false, full_tank = false;
    std::vector<Box> ref_boxes, ref1_boxes, ref2_boxes;
    bool has_ground = false; double ground_y_px = 0.0;
};

struct Camera {
    double viewport_w, viewport_h, cm_per_px, follow_gain, origin_jitter_px,
        vertical_gain, ground_y_px, ball_size_bias, ball_size_x_gain, ball_size_y_gain,
        jitter_px, scale_drift_pct, scale_drift_frames;
};

static const double REF_SPAN_CM = 1047.7653252308917;
static const double REF_MARKER_SIZE_CM = 40.0;
static const double CAR_LENGTH_CM = 170.0;
static const double CAR_HEIGHT_CM = 60.0;
static const double BALL_DIAMETER_CM = 300.0;
static const double PI = 3.141592653589793;

struct CarIn { double x, y, angle, turn; };

struct Projector {
    Camera cam{};
    double scale_drift = 0.0;
    long frame = 0;
    double ground_offset = 0.0;

    static double normal(bitgen_t* bg, double scale) {   // rng.normal(0.0, scale)
        return 0.0 + scale * random_standard_normal(bg);
    }
    void reset(bitgen_t* bg, bool absolute_ground, double offset_sigma) {
        scale_drift = 0.0; frame = 0; ground_offset = 0.0;
        if (absolute_ground) ground_offset = normal(bg, offset_sigma);
    }
    double drifting_scale(bitgen_t* bg) {
        if (cam.scale_drift_pct <= 0.0) return 1.0;
        double step = cam.scale_drift_pct / 100.0 / py_max(1.0, cam.scale_drift_frames);
        scale_drift += normal(bg, step);
        double lim = cam.scale_drift_pct / 100.0;
        double lo = -lim, hi = lim;
        scale_drift = scale_drift < lo ? lo : (scale_drift > hi ? hi : scale_drift);  // np.clip
        return 1.0 + scale_drift;
    }
    bool visible(double px, double py) const {
        return 0 <= px && px < cam.viewport_w && 0 <= py && py < cam.viewport_h;
    }
    Box sprite_box(double x, double y, double len, double hgt, double ang, double scale, double turn) const {
        double c = std::fabs(std::cos(ang)), s = std::fabs(std::sin(ang));
        double w_cm = len * c + hgt * s;
        double h_cm = len * s + hgt * c;
        if (turn > 0.0) {
            double k = std::sin(PI * py_min(1.0, turn));
            w_cm *= 1.0 - 0.23 * k;
            h_cm *= 1.0 + 0.47 * k;
        }
        double w_px = w_cm / scale, h_px = h_cm / scale;
        return {x - w_px / 2.0, y - h_px / 2.0, x + w_px / 2.0, y + h_px / 2.0};
    }
    // ScreenProjector.project (the agent's screen)
    Frame project(bitgen_t* bg, double ball_x, double ball_y, const CarIn& agent, const CarIn& opp,
                  bool flip_available, double boost_fuel, double nx, double ny,
                  bool absolute_ground, double ground_jitter) {
        Frame f;
        frame += 1;
        double scale = cam.cm_per_px * drifting_scale(bg);
        double px_per_cm = 1.0 / scale;
        double origin_x = cam.viewport_w / 2.0 + normal(bg, cam.origin_jitter_px);
        origin_x += cam.vertical_gain * 0.0;
        double ground_y = cam.ground_y_px + cam.vertical_gain * (ball_y - 600.0);
        auto to_px = [&](double x_cm, double y_cm, double& px, double& py) {
            double offset = x_cm - cam.follow_gain * ball_x;
            px = origin_x + px_per_cm * offset;
            py = ground_y - y_cm * px_per_cm;
        };
        auto detect = [&](double x_cm, double y_cm) -> OptPt {
            OptPt out;
            if (nx > 0.0 || ny > 0.0) {
                x_cm = x_cm + normal(bg, nx);
                y_cm = y_cm + normal(bg, ny);
            }
            double px, py; to_px(x_cm, y_cm, px, py);
            if (!visible(px, py)) return out;
            px += normal(bg, cam.jitter_px);
            py += normal(bg, cam.jitter_px);
            out.ok = true; out.x = py_round(px); out.y = py_round(py);
            return out;
        };
        f.ball = detect(ball_x, ball_y);
        f.car = detect(agent.x, agent.y);
        f.opp = detect(opp.x, opp.y);
        if (f.ball.ok) {
            double bias = cam.ball_size_bias + cam.ball_size_x_gain * ball_x + cam.ball_size_y_gain * ball_y;
            double diameter_px = py_max(4.0, BALL_DIAMETER_CM * px_per_cm * bias);
            double half = diameter_px / 2.0;
            f.ball_bbox.ok = true;
            f.ball_bbox.b = {f.ball.x - half, f.ball.y - half, f.ball.x + half, f.ball.y + half};
        }
        if (f.car.ok) {
            f.car_bbox.ok = true;
            f.car_bbox.b = sprite_box(f.car.x, f.car.y, CAR_LENGTH_CM, CAR_HEIGHT_CM, agent.angle, scale, agent.turn);
        }
        if (f.opp.ok) {
            f.opp_bbox.ok = true;
            f.opp_bbox.b = sprite_box(f.opp.x, f.opp.y, CAR_LENGTH_CM, CAR_HEIGHT_CM, opp.angle, scale, opp.turn);
        }
        if (absolute_ground) {
            f.has_ground = true;
            f.ground_y_px = (ground_y + ground_offset + normal(bg, ground_jitter));
        }
        f.jump_available = flip_available;
        f.boost_available = boost_fuel > 0.0;
        f.full_tank = boost_fuel >= 99.999;
        const double markers[2] = {0.0, REF_SPAN_CM};
        for (int m = 0; m < 2; ++m) {
            double px, py; to_px(markers[m], 0.0, px, py);
            if (!visible(px, py)) continue;
            double half = (REF_MARKER_SIZE_CM / 2.0) * px_per_cm;
            Box b{px - half, py - half, px + half, py + half};
            f.ref_boxes.push_back(b);
            if (markers[m] == 0.0) f.ref1_boxes.push_back(b); else f.ref2_boxes.push_back(b);
        }
        return f;
    }
};

// ---------------------------------------------------------------------------
// live/bridge.py SceneCalibration
// ---------------------------------------------------------------------------
struct Calibration {
    static constexpr double MIN_SCALE = 2.2, MAX_SCALE = 9.0;
    static constexpr int GROUND_WINDOW = 240;
    double scale = 0.0, origin_x = 0.0, ground_y = 0.0;
    std::vector<double> scale_samples, ref_scale_samples, fallback_samples, ground_samples;
    bool have_origin = false, have_ground = false, ref_identity_ok = false;
    bool has_override = false; double ground_override = 0.0;

    void reset() { *this = Calibration(); }

    static double mode(const std::vector<double>& values, double bucket = 6.0) {
        if (values.empty()) return 0.0;
        std::vector<long long> keys; std::vector<double> counts, totals;   // insertion order
        for (double v : values) {
            long long key = (long long)py_round(v / bucket);
            size_t i = 0;
            for (; i < keys.size(); ++i) if (keys[i] == key) break;
            if (i == keys.size()) { keys.push_back(key); counts.push_back(0.0); totals.push_back(0.0); }
            counts[i] = counts[i] + 1.0;
            totals[i] = totals[i] + v;
        }
        size_t best = 0;
        for (size_t i = 1; i < keys.size(); ++i) if (counts[i] > counts[best]) best = i;
        return totals[best] / counts[best];
    }
    static double mean(const std::vector<double>& v) {
        double s = 0.0; for (double x : v) s += x; return s / (double)v.size();
    }
    static void push_cap(std::vector<double>& v, double x, size_t cap) {
        v.push_back(x); if (v.size() > cap) v.erase(v.begin());
    }
    void update(const OptBox& ball_bbox, const OptBox& car_bbox, const Box* ref1, const Box* ref2) {
        if (ref1 && ref2) {
            double r1c = (ref1->x0 + ref1->x1) / 2.0, r2c = (ref2->x0 + ref2->x1) / 2.0;
            double r1y = (ref1->y0 + ref1->y1) / 2.0, r2y = (ref2->y0 + ref2->y1) / 2.0;
            double span = py_hypot(r2c - r1c, r2y - r1y);
            if (span > 20.0) {
                double sc = REF_SPAN_CM / span;
                if (MIN_SCALE <= sc && sc <= MAX_SCALE) {
                    scale_samples.push_back(sc);
                    ref_scale_samples.push_back(sc);
                    if (scale_samples.size() > 30) scale_samples.erase(scale_samples.begin());
                    if (ref_scale_samples.size() > 30) ref_scale_samples.erase(ref_scale_samples.begin());
                    scale = mean(scale_samples);
                }
            }
            origin_x = r1c; have_origin = true; ref_identity_ok = true;
        } else if (ref1) {
            double r1c = (ref1->x0 + ref1->x1) / 2.0;
            double sc;
            if (!ref_scale_samples.empty()) sc = mean(ref_scale_samples);
            else {
                double typical = REF_SPAN_CM / ((MIN_SCALE + MAX_SCALE) / 2.0);
                sc = REF_SPAN_CM / typical;
            }
            if (MIN_SCALE <= sc && sc <= MAX_SCALE) {
                scale = sc; origin_x = r1c; have_origin = true; ref_identity_ok = true;
                push_cap(scale_samples, sc, 30);
            } else {
                ref_identity_ok = false;
            }
        } else {
            ref_identity_ok = false;
        }
        if (scale_samples.empty() && ball_bbox.ok) {
            double w = ball_bbox.b.x1 - ball_bbox.b.x0, h = ball_bbox.b.y1 - ball_bbox.b.y0;
            double d = 0.5 * (w + h);
            if (d > 8.0) {
                double sc = BALL_DIAMETER_CM / d;
                if (MIN_SCALE <= sc && sc <= MAX_SCALE) {
                    push_cap(scale_samples, sc, 30);
                    push_cap(fallback_samples, sc, 30);
                    scale = mean(scale_samples);
                }
            }
        }
        if (has_override) { ground_y = ground_override; have_ground = true; }
        else if (car_bbox.ok) {
            push_cap(ground_samples, car_bbox.b.y1, GROUND_WINDOW);
            ground_y = mode(ground_samples); have_ground = true;
        }
    }
    bool valid() const { return scale > 0.0 && have_origin && have_ground && ref_identity_ok; }
    void to_cm(double px, double py, double& x, double& y) const {
        x = (px - origin_x) * scale; y = (ground_y - py) * scale;
    }
};

// ---------------------------------------------------------------------------
// live/bridge.py ShadowMechanics + ObservationBridge
// ---------------------------------------------------------------------------
struct OptD { bool ok = false; double v = 0.0; };

struct Shadow {
    int jumps_used = 0; bool airborne = false;
    OptD last_jump_time, dodge_started, air_roll_until;
    int stall_count = 0, flip_reset_count = 0, recovery_landings = 0, rejected_jumps = 0, rejected_boosts = 0;
    bool flip_available = true;
    // class attributes in Python: never touched by reset()
    double boost_fuel = 100.0; bool boost_key = false; OptD fuel_t;
    void reset() {
        jumps_used = 0; airborne = false; last_jump_time = {}; dodge_started = {}; air_roll_until = {};
        stall_count = flip_reset_count = recovery_landings = rejected_jumps = rejected_boosts = 0;
        flip_available = true;
    }
    void note_action(int drive, int jump, int boost, int flip, double now, bool jump_held, bool boost_held) {
        (void)drive; (void)boost_held;
        if (jump && !jump_held) {
            if (jumps_used >= 2) rejected_jumps += 1;
            else { jumps_used = (jumps_used + 1 < 2) ? jumps_used + 1 : 2; last_jump_time = {true, now}; }
        }
        if (jump_held && last_jump_time.ok) {
            if (now - last_jump_time.v > 0.30) last_jump_time = {};
        }
        if (flip && jump && jumps_used == 1) { dodge_started = {true, now}; jumps_used = 2; }
        boost_key = boost != 0;
        if (boost && boost_fuel <= 0.0) rejected_boosts += 1;
    }
    void update(double now, bool jump_available, bool grounded) {
        if (grounded) {
            if (airborne) recovery_landings += 1;
            jumps_used = 0; flip_available = true; airborne = false; air_roll_until = {};
        } else {
            airborne = true;
        }
        flip_available = jump_available;   // the sim HUD always shows jump_avail / jump_unavail
        if (dodge_started.ok && now - dodge_started.v > 0.4) dodge_started = {};
    }
};

struct Hist { double t, x, y; };

struct Geometry {
    double half_width, ceiling;
    double goal_blue_x, goal_blue_y, goal_orange_x, goal_orange_y;
};

static const double MAX_PLAUSIBLE = 3200.0;
static const double BOOST_DRAIN = 33.3, BOOST_REGEN = 33.3, BOOST_MIN_AVAILABLE = 5.0;

struct Bridge {
    bool exists = false;
    bool blue = true;              // agent_team of this bridge
    bool heading_window = true, velocity_window = false, mirror = false;
    double attack_dir = 1.0;
    Calibration cal;
    Shadow shadow;
    OptPt prev_pos[3]; double prev_t[3] = {0, 0, 0};
    std::vector<Hist> vel_hist[3];
    double vel[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    bool grounded = false;
    long implausible = 0;
    std::vector<Hist> heading_hist;
    double default_heading = 0.0, heading = 0.0;

    void reset() {
        shadow.reset(); cal.reset();
        for (int r = 0; r < 3; ++r) { prev_pos[r] = OptPt(); prev_t[r] = 0; vel_hist[r].clear(); vel[r][0] = vel[r][1] = 0; }
        grounded = false; implausible = 0; heading_hist.clear(); heading = default_heading;
    }
    void window_velocity(int role, double x, double y, double now, double& vx, double& vy) {
        auto& h = vel_hist[role];
        if (!h.empty() && (now - h.back().t > 0.5 || now <= h.back().t)) h.clear();
        if (!h.empty()) {
            double dt = now - h.back().t;
            if (py_hypot(x - h.back().x, y - h.back().y) / dt > MAX_PLAUSIBLE) { implausible += 1; h.clear(); }
        }
        h.push_back({now, x, y});
        while (h.size() > 2 && now - h[1].t >= 0.1) h.erase(h.begin());
        vx = vy = 0.0;
        if (h.size() < 2) return;
        double n = (double)h.size();
        double st = 0, sx = 0, sy = 0;
        for (auto& e : h) st += e.t; for (auto& e : h) sx += e.x; for (auto& e : h) sy += e.y;
        double mt = st / n, mx = sx / n, my = sy / n;
        double den = 0; for (auto& e : h) den += std::pow(e.t - mt, 2.0);
        if (den <= 1e-12) return;
        double nvx = 0, nvy = 0;
        for (auto& e : h) nvx += (e.t - mt) * (e.x - mx);
        for (auto& e : h) nvy += (e.t - mt) * (e.y - my);
        nvx /= den; nvy /= den;
        if (py_hypot(nvx, nvy) > MAX_PLAUSIBLE) { implausible += 1; return; }
        vx = nvx; vy = nvy;
    }
    void velocity(int role, double x, double y, double now, double& vx, double& vy) {
        if (velocity_window) { window_velocity(role, x, y, now, vx, vy); return; }
        OptPt prev = prev_pos[role]; double pt = prev_t[role];
        prev_pos[role] = {true, x, y}; prev_t[role] = now;
        vx = vy = 0.0;
        if (!prev.ok) return;
        double dt = now - pt;
        if (dt <= 1e-3 || dt > 0.5) return;
        double a = (x - prev.x) / dt, b = (y - prev.y) / dt;
        if (py_hypot(a, b) > MAX_PLAUSIBLE) { implausible += 1; return; }
        vx = a; vy = b;
    }
    double update_heading(const OptPt& cm, double now) {
        if (!cm.ok) return heading;
        auto& h = heading_hist;
        if (!h.empty() && (now - h.back().t > 0.5 || now <= h.back().t)) h.clear();
        h.push_back({now, cm.x, cm.y});
        while (h.size() > 2 && h.back().t - h[1].t >= 0.07) h.erase(h.begin());
        double dx = cm.x - h[0].x, dy = cm.y - h[0].y;
        if (py_hypot(dx, dy) >= 25.0) heading = std::atan2(dy, dx);
        return heading;
    }

    // ObservationBridge.build -> ObservationV2.build (73 values, float32, clipped)
    double build(const Frame& f, double now, int score_for, int score_against, double max_steps,
                 const Geometry& g, float* out73) {
        const Box* r1 = f.ref1_boxes.size() == 1 ? &f.ref1_boxes[0] : nullptr;
        const Box* r2 = f.ref2_boxes.size() == 1 ? &f.ref2_boxes[0] : nullptr;
        cal.update(f.ball_bbox, f.car_bbox, r1, r2);
        auto to_cm = [&](const OptPt& p) -> OptPt {
            OptPt o; if (!p.ok || !cal.valid()) return o;
            o.ok = true; cal.to_cm(p.x, p.y, o.x, o.y); return o;
        };
        OptPt ball = to_cm(f.ball), car = to_cm(f.car), opp = to_cm(f.opp);
        const OptPt* cms[3] = {&ball, &car, &opp};
        for (int r = 0; r < 3; ++r) {
            if (cms[r]->ok) velocity(r, cms[r]->x, cms[r]->y, now, vel[r][0], vel[r][1]);
            else { vel[r][0] = 0.0; vel[r][1] = 0.0; }
        }
        bool gr = false;
        if (f.car_bbox.ok && cal.valid()) gr = (cal.ground_y - f.car_bbox.b.y1) * cal.scale < 45.0;
        grounded = gr;
        double hd;
        if (heading_window) hd = update_heading(car, now);
        else {
            hd = 0.0;
            if (py_hypot(vel[1][0], vel[1][1]) > 120.0) hd = std::atan2(vel[1][1], vel[1][0]);
        }
        Shadow& sh = shadow;
        double dt = !sh.fuel_t.ok ? 0.0 : py_max(0.0, py_min(0.2, now - sh.fuel_t.v));
        sh.fuel_t = {true, now};
        if (sh.boost_key) sh.boost_fuel = py_max(0.0, sh.boost_fuel - BOOST_DRAIN * dt);
        else if (gr) sh.boost_fuel = py_min(100.0, sh.boost_fuel + BOOST_REGEN * dt);
        if (f.full_tank) sh.boost_fuel = 100.0;
        else if (!f.boost_available) sh.boost_fuel = 0.0;
        else {
            sh.boost_fuel = py_max(sh.boost_fuel, BOOST_MIN_AVAILABLE);
            if (sh.boost_fuel >= 100.0) sh.boost_fuel = 99.0;
        }
        sh.update(now, f.jump_available, gr);

        // ---- ObservationV2.build on the bridge's snapshot ----
        double a = g.half_width, ceiling = g.ceiling;
        double diagonal = py_hypot(a, ceiling);
        const double CAR_CAP = 2300.0, BALL_CAP = 2800.0;
        double ax = car.ok ? car.x : 0.0, ay = car.ok ? car.y : 0.0;
        double avx = vel[1][0], avy = vel[1][1];
        double bx = ball.ok ? ball.x : 0.0, by = ball.ok ? ball.y : 0.0;
        double bvx = vel[0][0], bvy = vel[0][1];
        double ox = opp.ok ? opp.x : 0.0, oy = opp.ok ? opp.y : 0.0;
        double ovx = vel[2][0], ovy = vel[2][1];
        double fuel = sh.boost_fuel;
        double v[73]; int k = 0;
        // 1. agent car (14)
        double speed = py_hypot(avx, avy);
        v[k++] = ax / a; v[k++] = ay / ceiling; v[k++] = avx / CAR_CAP; v[k++] = avy / CAR_CAP;
        v[k++] = std::cos(hd); v[k++] = std::sin(hd); v[k++] = 0.0 / (3600.0 * PI / 180.0);
        v[k++] = gr ? 1.0 : 0.0; v[k++] = gr ? 0.0 : 1.0; v[k++] = py_min(1.0, 0.0 / 2.0);
        v[k++] = fuel / 100.0; v[k++] = fuel > 0.0 ? 1.0 : 0.0; v[k++] = speed / CAR_CAP;
        v[k++] = py_min(1.0, 0.0 / 0.25);
        // 2. ball (10)
        double bspeed = py_hypot(bvx, bvy);
        double bcos = 0.0, bsin = 0.0;
        if (bspeed > 1e-6) { bcos = bvx / bspeed; bsin = bvy / bspeed; }
        double dxb = bx - ax, dyb = by - ay;
        v[k++] = bx / a; v[k++] = by / ceiling; v[k++] = bvx / BALL_CAP; v[k++] = bvy / BALL_CAP;
        v[k++] = bspeed / BALL_CAP; v[k++] = bcos; v[k++] = bsin; v[k++] = dxb / a; v[k++] = dyb / ceiling;
        v[k++] = py_hypot(dxb, dyb) / diagonal;
        // 3. opponent (10)
        double ospeed = py_hypot(ovx, ovy);
        double dxo = bx - ox, dyo = by - oy;
        v[k++] = ox / a; v[k++] = oy / ceiling; v[k++] = ovx / CAR_CAP; v[k++] = ovy / CAR_CAP;
        v[k++] = std::cos(0.0); v[k++] = std::sin(0.0); v[k++] = 0.0; v[k++] = ospeed / CAR_CAP;
        v[k++] = dxo / a; v[k++] = dyo / ceiling;
        // 4. goals (11)
        double gx = blue ? g.goal_orange_x : g.goal_blue_x, gy = blue ? g.goal_orange_y : g.goal_blue_y;
        double owx = blue ? g.goal_blue_x : g.goal_orange_x, owy = blue ? g.goal_blue_y : g.goal_orange_y;
        auto unit = [](double x, double y, double& ux, double& uy) {
            double n = py_hypot(x, y);
            if (n < 1e-9) { ux = 0.0; uy = 0.0; return; }
            ux = x / n; uy = y / n;
        };
        double tgx, tgy, tox, toy;
        unit(gx - ax, gy - ay, tgx, tgy);
        unit(owx - ax, owy - ay, tox, toy);
        double third = a / 3.0;
        double att = attack_dir;
        v[k++] = py_hypot(gx - ax, gy - ay) / diagonal; v[k++] = tgx; v[k++] = tgy;
        v[k++] = py_hypot(owx - ax, owy - ay) / diagonal; v[k++] = tox; v[k++] = toy;
        v[k++] = att; v[k++] = att * bx / a;
        v[k++] = (att * bx > third) ? 1.0 : 0.0; v[k++] = (att * bx < -third) ? 1.0 : 0.0;
        v[k++] = py_hypot(gx - bx, gy - by) / diagonal;
        // 5. mechanics (11)
        double dodge = sh.dodge_started.ok ? 0.4 : 0.0;
        v[k++] = sh.jumps_used / 2.0; v[k++] = sh.flip_available ? 1.0 : 0.0;
        v[k++] = py_min(1.0, dodge / 0.40); v[k++] = py_min(1.0, 0.0 / 2.0); v[k++] = py_min(1.0, 0.0 / 2.0);
        v[k++] = py_min(1.0, sh.stall_count / 10.0); v[k++] = py_min(1.0, sh.flip_reset_count / 10.0);
        v[k++] = py_min(1.0, sh.recovery_landings / 10.0); v[k++] = py_min(1.0, sh.rejected_jumps / 10.0);
        v[k++] = py_min(1.0, sh.rejected_boosts / 10.0);
        v[k++] = (sh.flip_available && !gr) ? 1.0 : 0.0;
        // 6. shot (4 + 5): 'none' / 'none'
        v[k++] = 1.0; v[k++] = 0.0; v[k++] = 0.0; v[k++] = 0.0;
        v[k++] = 1.0; v[k++] = 0.0; v[k++] = 0.0; v[k++] = 0.0; v[k++] = 0.0;
        // 7. match (8): the bridge's snapshot has max_goals = 1
        double elapsed = now;
        double remaining = py_max(0.0, max_steps / 30.0 - elapsed);
        double sf = (double)score_for, sa = (double)score_against;
        v[k++] = sf / 1.0; v[k++] = sa / 1.0; v[k++] = (double)(score_for - score_against) / 1.0;
        v[k++] = elapsed / py_max(1e-6, elapsed + remaining);
        v[k++] = remaining / py_max(1e-6, elapsed + remaining);
        v[k++] = 0.0; v[k++] = 0.0; v[k++] = 0.0;
        for (int i = 0; i < 73; ++i) {
            float x = (float)v[i];
            out73[i] = x < -10.0f ? -10.0f : (x > 10.0f ? 10.0f : x);
        }
        return hd;
    }
};

// ---------------------------------------------------------------------------
// the Python type
// ---------------------------------------------------------------------------
struct EngineObject {
    PyObject_HEAD
    Projector proj;
    Bridge seats[2];
    Geometry geom;
    int keep[52];
    float sign[52];
};

static bitgen_t* capsule_bitgen(PyObject* cap) {
    bitgen_t* bg = (bitgen_t*)PyCapsule_GetPointer(cap, "BitGenerator");
    return bg;
}

static int Engine_init(EngineObject* self, PyObject* args, PyObject*) {
    PyObject *cam, *geom, *keep, *sign;
    if (!PyArg_ParseTuple(args, "OOOO", &cam, &geom, &keep, &sign)) return -1;
    double c[13];
    for (int i = 0; i < 13; ++i) { c[i] = PyFloat_AsDouble(PyTuple_GetItem(cam, i)); }
    self->proj = Projector();
    self->proj.cam = {c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12]};
    double gv[6];
    for (int i = 0; i < 6; ++i) gv[i] = PyFloat_AsDouble(PyTuple_GetItem(geom, i));
    self->geom = {gv[0], gv[1], gv[2], gv[3], gv[4], gv[5]};
    for (int i = 0; i < 52; ++i) {
        self->keep[i] = (int)PyLong_AsLong(PyTuple_GetItem(keep, i));
        self->sign[i] = (float)PyFloat_AsDouble(PyTuple_GetItem(sign, i));
    }
    if (PyErr_Occurred()) return -1;
    self->seats[0] = Bridge(); self->seats[1] = Bridge();
    return 0;
}

static PyObject* Engine_seat_init(EngineObject* self, PyObject* args) {
    int seat, blue, hw, vw, mirror; double dh;
    if (!PyArg_ParseTuple(args, "iipppd", &seat, &blue, &hw, &vw, &mirror, &dh)) return nullptr;
    Bridge& b = self->seats[seat & 1];
    b = Bridge();
    b.exists = true; b.blue = blue != 0; b.attack_dir = b.blue ? 1.0 : -1.0;
    b.heading_window = hw; b.velocity_window = vw; b.mirror = mirror;
    b.default_heading = 0.0; b.heading = 0.0;
    if (dh == dh) { b.default_heading = dh; }   // NaN = leave 0.0
    Py_RETURN_NONE;
}
static PyObject* Engine_seat_modes(EngineObject* self, PyObject* args) {
    int seat, hw, vw;
    if (!PyArg_ParseTuple(args, "ipp", &seat, &hw, &vw)) return nullptr;
    self->seats[seat & 1].heading_window = hw; self->seats[seat & 1].velocity_window = vw;
    Py_RETURN_NONE;
}
static PyObject* Engine_set_default_heading(EngineObject* self, PyObject* args) {
    int seat; double h;
    if (!PyArg_ParseTuple(args, "id", &seat, &h)) return nullptr;
    self->seats[seat & 1].default_heading = h;
    Py_RETURN_NONE;
}
static PyObject* Engine_seat_reset(EngineObject* self, PyObject* args) {
    int seat; if (!PyArg_ParseTuple(args, "i", &seat)) return nullptr;
    self->seats[seat & 1].reset();
    Py_RETURN_NONE;
}
static PyObject* Engine_projector_reset(EngineObject* self, PyObject* args) {
    PyObject* cap; int ag; double sigma;
    if (!PyArg_ParseTuple(args, "Opd", &cap, &ag, &sigma)) return nullptr;
    bitgen_t* bg = capsule_bitgen(cap); if (!bg) return nullptr;
    self->proj.reset(bg, ag, sigma);
    Py_RETURN_NONE;
}
static PyObject* Engine_note_action(EngineObject* self, PyObject* args) {
    int seat, d, j, b, fl, jh, bh; double now;
    if (!PyArg_ParseTuple(args, "iiiiidpp", &seat, &d, &j, &b, &fl, &now, &jh, &bh)) return nullptr;
    self->seats[seat & 1].shadow.note_action(d, j, b, fl, now, jh, bh);
    Py_RETURN_NONE;
}

// observe(seat, capsule, state) -> (float32[52], heading)
// state = (ball_x, ball_y,
//          agent_x, agent_y, agent_angle, agent_turn, opp_x, opp_y, opp_angle, opp_turn,
//          hud_flip_available, hud_boost_fuel,   # the seat's own car (HUD)
//          noise_x, noise_y, proj_absolute_ground, ground_jitter, env_absolute_ground,
//          now_s, score_for, score_against, max_steps)
static PyObject* Engine_observe(EngineObject* self, PyObject* args) {
    int seat; PyObject* cap;
    double bx, by, ax, ay, aa, at, ox, oy, oa, ot, fuel, nx, ny, gj, now, max_steps;
    int flip, pag, eag, sf, sa;
    if (!PyArg_ParseTuple(args, "iO(ddddddddddpdddpdpdiid)", &seat, &cap, &bx, &by, &ax, &ay, &aa, &at,
                          &ox, &oy, &oa, &ot, &flip, &fuel, &nx, &ny, &pag, &gj, &eag, &now, &sf, &sa, &max_steps))
        return nullptr;
    bitgen_t* bg = capsule_bitgen(cap); if (!bg) return nullptr;
    Bridge& br = self->seats[seat & 1];
    CarIn agent{ax, ay, aa, at}, opp{ox, oy, oa, ot};
    // the projector always renders the AGENT's screen; the HUD flags passed in
    // belong to the seat's own car (screen_env._seat_frame)
    Frame f = self->proj.project(bg, bx, by, agent, opp, flip, fuel, nx, ny, pag, gj);
    if (seat & 1) {
        std::swap(f.car, f.opp); std::swap(f.car_bbox, f.opp_bbox);
    }
    if (eag) {
        if (f.has_ground) { br.cal.has_override = true; br.cal.ground_override = f.ground_y_px; }
        else { br.cal.has_override = false; }
    }
    float v73[73];
    double hd = br.build(f, now, sf, sa, max_steps, self->geom, v73);
    npy_intp dims[1] = {52};
    PyObject* arr = PyArray_SimpleNew(1, dims, NPY_FLOAT32);
    if (!arr) return nullptr;
    float* o = (float*)PyArray_DATA((PyArrayObject*)arr);
    for (int i = 0; i < 52; ++i) {
        float x = v73[self->keep[i]];
        o[i] = br.mirror ? x * self->sign[i] : x;
    }
    PyObject* res = Py_BuildValue("(Nd)", arr, hd);
    return res;
}

static PyObject* Engine_hypot(PyObject*, PyObject* args) {   // for the equivalence tests
    double a, b; if (!PyArg_ParseTuple(args, "dd", &a, &b)) return nullptr;
    return PyFloat_FromDouble(py_hypot(a, b));
}
static PyObject* Engine_round(PyObject*, PyObject* args) {
    double a; if (!PyArg_ParseTuple(args, "d", &a)) return nullptr;
    return PyFloat_FromDouble(py_round(a));
}
static PyObject* Engine_normals(PyObject*, PyObject* args) {   // n draws of rng.normal(0, s)
    PyObject* cap; int n; double s;
    if (!PyArg_ParseTuple(args, "Oid", &cap, &n, &s)) return nullptr;
    bitgen_t* bg = capsule_bitgen(cap); if (!bg) return nullptr;
    PyObject* lst = PyList_New(n);
    for (int i = 0; i < n; ++i) PyList_SET_ITEM(lst, i, PyFloat_FromDouble(Projector::normal(bg, s)));
    return lst;
}

static PyMethodDef Engine_methods[] = {
    {"seat_init", (PyCFunction)Engine_seat_init, METH_VARARGS, ""},
    {"seat_modes", (PyCFunction)Engine_seat_modes, METH_VARARGS, ""},
    {"set_default_heading", (PyCFunction)Engine_set_default_heading, METH_VARARGS, ""},
    {"seat_reset", (PyCFunction)Engine_seat_reset, METH_VARARGS, ""},
    {"projector_reset", (PyCFunction)Engine_projector_reset, METH_VARARGS, ""},
    {"note_action", (PyCFunction)Engine_note_action, METH_VARARGS, ""},
    {"observe", (PyCFunction)Engine_observe, METH_VARARGS, ""},
    {nullptr, nullptr, 0, nullptr}};

static void Engine_dealloc(EngineObject* self) {
    self->proj.~Projector(); self->seats[0].~Bridge(); self->seats[1].~Bridge();
    Py_TYPE(self)->tp_free((PyObject*)self);
}
static PyObject* Engine_new(PyTypeObject* type, PyObject*, PyObject*) {
    EngineObject* self = (EngineObject*)type->tp_alloc(type, 0);
    if (self) { new (&self->proj) Projector(); new (&self->seats[0]) Bridge(); new (&self->seats[1]) Bridge(); }
    return (PyObject*)self;
}

static PyTypeObject EngineType = {PyVarObject_HEAD_INIT(nullptr, 0)};


// ---------------------------------------------------------------------------
// the opponent policy (training/ppo.py Policy.act for ONE observation, after
// RunningNormaliser.normalise).  The matrix products are summed in index
// order; numpy's BLAS sums in its own order, so the logits can differ in the
// last bits (about 1e-15); the random draws are the same ones.
// ---------------------------------------------------------------------------
struct NetObject {
    PyObject_HEAD
    std::vector<std::vector<double>> W;   // W[i] row-major (in x out)
    std::vector<std::vector<double>> B;
    std::vector<int> sizes;               // obs, h1, h2, ...
    std::vector<double> Wp, bp;           // (h x total), total
    std::vector<int> dims;
    std::vector<double> mean, inv_std;
    double clip;
    // GSB_NET_F32=1 (2026-12-15): a float32 copy of the weights and an AVX2/FMA
    // matrix-vector product for the hidden layers (big networks). Unset = the
    // float64 path above, unchanged.
    bool f32;
    std::vector<std::vector<float>> Wf, Bf;
};

static bool cpu_has_avx2_fma() {
    int r[4]; __cpuid(r, 0); if (r[0] < 7) return false;
    __cpuid(r, 1); bool fma = (r[2] & (1 << 12)) != 0, osx = (r[2] & (1 << 27)) != 0, avx = (r[2] & (1 << 28)) != 0;
    if (!(fma && osx && avx)) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0); return (r[1] & (1 << 5)) != 0;
}

// y[0:n] += a * x[0:n]  (float)
static inline void axpy_f32(float a, const float* x, float* y, int n, bool avx) {
    int j = 0;
    if (avx) {
        __m256 va = _mm256_set1_ps(a);
        for (; j + 8 <= n; j += 8)
            _mm256_storeu_ps(y + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j)));
    }
    for (; j < n; ++j) y[j] += a * x[j];
}

static bool fill_vec(PyObject* arr, std::vector<double>& out) {
    PyArrayObject* a = (PyArrayObject*)PyArray_FROMANY(arr, NPY_FLOAT64, 0, 0, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!a) return false;
    npy_intp n = PyArray_SIZE(a);
    double* d = (double*)PyArray_DATA(a);
    out.assign(d, d + n);
    Py_DECREF(a);
    return true;
}

static int Net_init(NetObject* self, PyObject* args, PyObject*) {
    PyObject *ws, *bs, *wp, *bp, *dims, *mean, *var; double clip;
    if (!PyArg_ParseTuple(args, "OOOOOOOd", &ws, &bs, &wp, &bp, &dims, &mean, &var, &clip)) return -1;
    new (&self->W) std::vector<std::vector<double>>(); new (&self->B) std::vector<std::vector<double>>();
    new (&self->sizes) std::vector<int>(); new (&self->Wp) std::vector<double>(); new (&self->bp) std::vector<double>();
    new (&self->dims) std::vector<int>(); new (&self->mean) std::vector<double>(); new (&self->inv_std) std::vector<double>();
    new (&self->Wf) std::vector<std::vector<float>>(); new (&self->Bf) std::vector<std::vector<float>>();
    { const char* e = std::getenv("GSB_NET_F32"); self->f32 = (e && e[0] == '1'); }
    Py_ssize_t L = PyList_Size(ws);
    for (Py_ssize_t i = 0; i < L; ++i) {
        PyArrayObject* w = (PyArrayObject*)PyList_GetItem(ws, i);
        if (i == 0) self->sizes.push_back((int)PyArray_DIM(w, 0));
        self->sizes.push_back((int)PyArray_DIM(w, 1));
        std::vector<double> wv, bv;
        if (!fill_vec((PyObject*)w, wv) || !fill_vec(PyList_GetItem(bs, i), bv)) return -1;
        self->W.push_back(wv); self->B.push_back(bv);
    }
    if (!fill_vec(wp, self->Wp) || !fill_vec(bp, self->bp)) return -1;
    for (Py_ssize_t i = 0; i < PyTuple_Size(dims); ++i) self->dims.push_back((int)PyLong_AsLong(PyTuple_GetItem(dims, i)));
    std::vector<double> var_v;
    if (!fill_vec(mean, self->mean) || !fill_vec(var, var_v)) return -1;
    self->inv_std.resize(var_v.size());
    for (size_t i = 0; i < var_v.size(); ++i) self->inv_std[i] = std::sqrt(var_v[i] + 1e-8);   // a divisor, see below
    self->clip = clip;
    if (self->f32) {
        for (size_t l = 0; l < self->W.size(); ++l) {
            self->Wf.emplace_back(self->W[l].begin(), self->W[l].end());
            self->Bf.emplace_back(self->B[l].begin(), self->B[l].end());
        }
    }
    return 0;
}
static void Net_dealloc(NetObject* self) {
    using VV = std::vector<std::vector<double>>; using V = std::vector<double>; using VI = std::vector<int>;
    self->W.~VV(); self->B.~VV(); self->sizes.~VI(); self->Wp.~V(); self->bp.~V(); self->dims.~VI();
    self->mean.~V(); self->inv_std.~V();
    using VVF = std::vector<std::vector<float>>; self->Wf.~VVF(); self->Bf.~VVF();
    Py_TYPE(self)->tp_free((PyObject*)self);
}

// act(x, capsule, greedy) -> (tuple of actions, logits list) ; x = the policy input (float32/64)
static PyObject* Net_act(NetObject* self, PyObject* args) {
    PyObject *xo, *cap; int greedy;
    if (!PyArg_ParseTuple(args, "OOp", &xo, &cap, &greedy)) return nullptr;
    std::vector<double> x;
    if (!fill_vec(xo, x)) return nullptr;
    if ((int)x.size() != self->sizes[0]) { PyErr_SetString(PyExc_ValueError, "bad input size"); return nullptr; }
    bitgen_t* bg = capsule_bitgen(cap); if (!bg) return nullptr;
    // RunningNormaliser.normalise: (x - mean) / sqrt(var + 1e-8), clipped
    for (size_t i = 0; i < x.size(); ++i) {
        double v = (x[i] - self->mean[i]) / self->inv_std[i];
        x[i] = v < -self->clip ? -self->clip : (v > self->clip ? self->clip : v);
    }
    std::vector<double> h = x, nh;
    if (self->f32) {
        static const bool avx = cpu_has_avx2_fma();
        std::vector<float> hf(x.begin(), x.end()), nf;
        for (size_t l = 0; l < self->Wf.size(); ++l) {
            int nin = self->sizes[l], nout = self->sizes[l + 1];
            const float* w = self->Wf[l].data();
            nf.assign(self->Bf[l].begin(), self->Bf[l].end());
            for (int i = 0; i < nin; ++i) {
                float hi = hf[i];
                if (hi != 0.0f) axpy_f32(hi, w + (size_t)i * nout, nf.data(), nout, avx);
            }
            for (int j = 0; j < nout; ++j) nf[j] = std::tanh(nf[j]);
            hf.swap(nf);
        }
        h.assign(hf.begin(), hf.end());
    } else
    for (size_t l = 0; l < self->W.size(); ++l) {
        int nin = self->sizes[l], nout = self->sizes[l + 1];
        const double* w = self->W[l].data();
        nh.assign(nout, 0.0);
        for (int i = 0; i < nin; ++i) {
            double hi = h[i];
            const double* row = w + (size_t)i * nout;
            for (int j = 0; j < nout; ++j) nh[j] += hi * row[j];
        }
        for (int j = 0; j < nout; ++j) nh[j] = std::tanh(nh[j] + self->B[l][j]);
        h.swap(nh);
    }
    int total = 0; for (int d : self->dims) total += d;
    int hn = self->sizes.back();
    std::vector<double> logits(total, 0.0);
    for (int i = 0; i < hn; ++i) {
        double hi = h[i];
        const double* row = self->Wp.data() + (size_t)i * total;
        for (int j = 0; j < total; ++j) logits[j] += hi * row[j];
    }
    for (int j = 0; j < total; ++j) logits[j] += self->bp[j];
    PyObject* acts = PyTuple_New((Py_ssize_t)self->dims.size());
    PyObject* lg = PyList_New(total);
    for (int j = 0; j < total; ++j) PyList_SET_ITEM(lg, j, PyFloat_FromDouble(logits[j]));
    int off = 0;
    for (size_t k = 0; k < self->dims.size(); ++k) {
        int n = self->dims[k];
        const double* z = logits.data() + off;
        long a = 0;
        if (greedy) {
            for (int j = 1; j < n; ++j) if (z[j] > z[a]) a = j;
        } else {
            double m = z[0]; for (int j = 1; j < n; ++j) if (z[j] > m) m = z[j];
            double s = 0.0; std::vector<double> e(n);
            for (int j = 0; j < n; ++j) { e[j] = std::exp(z[j] - m); s += e[j]; }
            double ls = std::log(s);
            double u = bg->next_double(bg->state);          // rng.random((1, 1))
            double cdf = 0.0; long cnt = 0;
            for (int j = 0; j < n; ++j) { cdf += std::exp((z[j] - m) - ls); if (u > cdf) cnt++; }
            a = cnt < 0 ? 0 : (cnt > n - 1 ? n - 1 : cnt);
        }
        PyTuple_SET_ITEM(acts, (Py_ssize_t)k, PyLong_FromLong(a));
        off += n;
    }
    return Py_BuildValue("(NN)", acts, lg);
}
static PyMethodDef Net_methods[] = {{"act", (PyCFunction)Net_act, METH_VARARGS, ""}, {nullptr, nullptr, 0, nullptr}};
static PyTypeObject NetType = {PyVarObject_HEAD_INIT(nullptr, 0)};
static PyObject* Net_new(PyTypeObject* type, PyObject*, PyObject*) { return type->tp_alloc(type, 0); }

static PyMethodDef module_methods[] = {
    {"py_hypot", Engine_hypot, METH_VARARGS, ""},
    {"py_round", Engine_round, METH_VARARGS, ""},
    {"normals", Engine_normals, METH_VARARGS, ""},
    {nullptr, nullptr, 0, nullptr}};
static struct PyModuleDef moddef = {PyModuleDef_HEAD_INIT, "gsbfast", "GSB fast observation engine", -1, module_methods};

PyMODINIT_FUNC PyInit_gsbfast(void) {
    import_array();
    EngineType.tp_name = "gsbfast.ObsEngine";
    EngineType.tp_basicsize = sizeof(EngineObject);
    EngineType.tp_flags = Py_TPFLAGS_DEFAULT;
    EngineType.tp_new = Engine_new;
    EngineType.tp_init = (initproc)Engine_init;
    EngineType.tp_dealloc = (destructor)Engine_dealloc;
    EngineType.tp_methods = Engine_methods;
    if (PyType_Ready(&EngineType) < 0) return nullptr;
    PyObject* m = PyModule_Create(&moddef);
    if (!m) return nullptr;
    Py_INCREF(&EngineType);
    PyModule_AddObject(m, "ObsEngine", (PyObject*)&EngineType);
    NetType.tp_name = "gsbfast.PolicyNet";
    NetType.tp_basicsize = sizeof(NetObject);
    NetType.tp_flags = Py_TPFLAGS_DEFAULT;
    NetType.tp_new = Net_new;
    NetType.tp_init = (initproc)Net_init;
    NetType.tp_dealloc = (destructor)Net_dealloc;
    NetType.tp_methods = Net_methods;
    if (PyType_Ready(&NetType) < 0) return nullptr;
    Py_INCREF(&NetType);
    PyModule_AddObject(m, "PolicyNet", (PyObject*)&NetType);
    return m;
}
