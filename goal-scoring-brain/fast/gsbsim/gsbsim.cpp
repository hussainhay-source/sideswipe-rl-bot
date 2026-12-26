// gsbsim: the GSB simulator physics in C++ (phase 3, docs/handoff/GSB-PHASE3-PLAN.md).
//
// Milestone A: a Box2D 2.3 world (the same source series as the installed
// pybox2d, fast/third_party/box2d_src) built from an export of the Python
// world (fast/gsbsim/world_export.py), the game's contact material rules
// (sideswipe/world.py GameContactListener + mechanics/contact.py PreSolve),
// and a plain world step.  The car mechanics come in milestone B.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <Box2D/Box2D.h>

#include <cstring>
#include <string>
#include <vector>

#include "car.h"

// ---------------------------------------------------------------------------
struct Materials {
    uint16 ball = 0, static_mask = 0, car = 0;
    float ball_static_restitution = 0.7f;   // CFG ball.static_level_restitution_override
    float ball_vehicle_friction = 0.5f;     // CFG ball.vehicle_friction_override
    bool has_ball_static_override = false;  // MechanicsContactListener.ball_static_restitution
    float ball_static_override = 0.0f;
    b2Body* ball_body = nullptr;
};

// mechanics/contact.py MechanicsContactListener: car/ball manifolds
struct Info { long step; double point[2], normal[2], ball[2], car[2], car_vel[2], ball_vel[2]; };
struct OrderedTeams {   // a Python dict keyed by team (insertion order kept)
    std::vector<std::pair<int, Info>> items;
    Info* find(int t) { for (auto& kv : items) if (kv.first == t) return &kv.second; return nullptr; }
    void set(int t, const Info& i) { Info* f = find(t); if (f) *f = i; else items.push_back({t, i}); }
    bool pop(int t, Info& out) {
        for (size_t k = 0; k < items.size(); ++k) if (items[k].first == t) { out = items[k].second; items.erase(items.begin() + k); return true; }
        return false;
    }
    void clear() { items.clear(); }
};

class Listener : public b2ContactListener {
public:
    Materials* mat = nullptr;
    b2Body* ball = nullptr;
    b2Body* cars[2] = {nullptr, nullptr};   // 0 blue, 1 orange
    bool capture = false;
    long step = 0;
    OrderedTeams active, recent;
    std::vector<std::pair<int, Info>> new_contacts;
    std::vector<std::pair<int, long>> dedupe;
    bool in_dedupe(int t, long s) const { for (auto& d : dedupe) if (d.first == t && d.second == s) return true; return false; }
    int team_for(b2Contact* c) const {
        if (!ball) return -1;
        b2Body* a = c->GetFixtureA()->GetBody(); b2Body* b = c->GetFixtureB()->GetBody();
        for (int t = 0; t < 2; ++t) {
            if (!cars[t]) continue;
            if ((a == ball && b == cars[t]) || (b == ball && a == cars[t])) return t;
        }
        return -1;
    }
    void grab(b2Contact* contact, bool is_new) {
        if (!capture) return;
        int team = team_for(contact);
        if (team < 0) return;
        b2Body* ba = contact->GetFixtureA()->GetBody(); b2Body* bb = contact->GetFixtureB()->GetBody();
        bool car_is_a = ba == cars[team];
        b2Body* ball_body = car_is_a ? bb : ba;
        b2Body* car_body = car_is_a ? ba : bb;
        // As mechanics/contact.py ACTUALLY behaves (KNOWN, 2026-12-13): the
        // except branch always runs, so normal (0, 0) and the ball centre as the
        // point; below, the zero normal becomes the car -> ball centre direction.
        // The shot layer is tuned on this; kept until the shots are re-fitted.
        // (With the real manifold: zero-filled b2WorldManifold, points[0],
        // (0, 0) -> ball centre.)
        double nx = 0.0, ny = 0.0;
        double px = (double)ball_body->GetPosition().x, py = (double)ball_body->GetPosition().y;
        if (!car_is_a) { nx = -nx; ny = -ny; }
        double n = gsb::py_hypot(nx, ny);
        if (n < 1e-9) {
            double dx = (double)ball_body->GetPosition().x - (double)car_body->GetPosition().x;
            double dy = (double)ball_body->GetPosition().y - (double)car_body->GetPosition().y;
            n = gsb::py_hypot(dx, dy); if (n == 0.0) n = 1.0;
            nx = dx / n; ny = dy / n;
        } else { nx = nx / n; ny = ny / n; }
        const b2Vec2& cv = car_body->GetLinearVelocity(); const b2Vec2& bv = ball_body->GetLinearVelocity();
        Info info;
        info.step = step;
        info.point[0] = px * 100.0; info.point[1] = py * 100.0;
        info.normal[0] = nx; info.normal[1] = ny;
        info.ball[0] = (double)ball_body->GetPosition().x * 100.0; info.ball[1] = (double)ball_body->GetPosition().y * 100.0;
        info.car[0] = (double)car_body->GetPosition().x * 100.0; info.car[1] = (double)car_body->GetPosition().y * 100.0;
        info.car_vel[0] = (double)cv.x * 100.0; info.car_vel[1] = (double)cv.y * 100.0;
        info.ball_vel[0] = (double)bv.x * 100.0; info.ball_vel[1] = (double)bv.y * 100.0;
        active.set(team, info);
        recent.set(team, info);
        if (is_new && !in_dedupe(team, step)) { dedupe.push_back({team, step}); new_contacts.push_back({team, info}); }
    }
    void BeginContact(b2Contact* c) override { grab(c, true); }
    void PostSolve(b2Contact* c, const b2ContactImpulse*) override { grab(c, false); }
    void EndContact(b2Contact* c) override {
        if (!capture) return;
        int team = team_for(c);
        if (team < 0) return;
        Info info;
        if (active.pop(team, info)) { recent.set(team, info); }
    }
    void PreSolve(b2Contact* contact, const b2Manifold*) override {
        b2Fixture* fa = contact->GetFixtureA();
        b2Fixture* fb = contact->GetFixtureB();
        uint16 ca = fa->GetFilterData().categoryBits, cb = fb->GetFilterData().categoryBits;
        // sideswipe/world.py GameContactListener.PreSolve
        if ((ca == mat->ball && (cb & mat->static_mask)) || (cb == mat->ball && (ca & mat->static_mask))) {
            contact->SetRestitution(mat->ball_static_restitution);
        } else if ((ca == mat->ball && (cb & mat->car)) || (cb == mat->ball && (ca & mat->car))) {
            contact->SetFriction(mat->ball_vehicle_friction);
        }
        // mechanics/contact.py MechanicsContactListener.PreSolve
        if (mat->has_ball_static_override && mat->ball_body) {
            if (fa->GetBody() == mat->ball_body || fb->GetBody() == mat->ball_body) {
                b2Fixture* other = fa->GetBody() == mat->ball_body ? fb : fa;
                if (other->GetBody()->GetType() == b2_staticBody)
                    contact->SetRestitution(mat->ball_static_override);
            }
        }
    }
};

struct SimObject {
    PyObject_HEAD
    b2World* world;
    Listener* listener;
    Materials* mat;
    std::vector<b2Body*>* bodies;
};

static b2Body* body_at(SimObject* s, int i) {
    if (i < 0 || i >= (int)s->bodies->size()) { PyErr_SetString(PyExc_IndexError, "body index"); return nullptr; }
    return (*s->bodies)[i];
}

static int Sim_init(SimObject* self, PyObject* args, PyObject*) {
    float gx, gy; int do_sleep;
    if (!PyArg_ParseTuple(args, "ffp", &gx, &gy, &do_sleep)) return -1;
    self->world = new b2World(b2Vec2(gx, gy));
    self->world->SetAllowSleeping(do_sleep != 0);
    self->mat = new Materials();
    self->listener = new Listener();
    self->listener->mat = self->mat;
    self->world->SetContactListener(self->listener);
    self->bodies = new std::vector<b2Body*>();
    return 0;
}
static void Sim_dealloc(SimObject* self) {
    delete self->world; delete self->listener; delete self->mat; delete self->bodies;
    Py_TYPE(self)->tp_free((PyObject*)self);
}

// set_world_flags(continuous, warm_starting, sub_stepping, auto_clear)
static PyObject* Sim_flags(SimObject* self, PyObject* args) {
    int c, w, s, a;
    if (!PyArg_ParseTuple(args, "pppp", &c, &w, &s, &a)) return nullptr;
    self->world->SetContinuousPhysics(c); self->world->SetWarmStarting(w);
    self->world->SetSubStepping(s); self->world->SetAutoClearForces(a);
    Py_RETURN_NONE;
}
// materials(ball_bits, static_mask, car_bits, ball_static_restitution, ball_vehicle_friction)
static PyObject* Sim_materials(SimObject* self, PyObject* args) {
    int b, s, c; float r, f;
    if (!PyArg_ParseTuple(args, "iiiff", &b, &s, &c, &r, &f)) return nullptr;
    self->mat->ball = (uint16)b; self->mat->static_mask = (uint16)s; self->mat->car = (uint16)c;
    self->mat->ball_static_restitution = r; self->mat->ball_vehicle_friction = f;
    Py_RETURN_NONE;
}
// ball_static_override(None | value)
static PyObject* Sim_ball_override(SimObject* self, PyObject* args) {
    PyObject* v; if (!PyArg_ParseTuple(args, "O", &v)) return nullptr;
    if (v == Py_None) self->mat->has_ball_static_override = false;
    else { self->mat->has_ball_static_override = true; self->mat->ball_static_override = (float)PyFloat_AsDouble(v); }
    Py_RETURN_NONE;
}
static PyObject* Sim_set_ball(SimObject* self, PyObject* args) {
    int i; if (!PyArg_ParseTuple(args, "i", &i)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    self->mat->ball_body = b;
    Py_RETURN_NONE;
}

// add_body(type, x, y, angle, vx, vy, w, bullet, gravity_scale, fixed_rotation,
//          linear_damping, angular_damping, awake, allow_sleep) -> index
static PyObject* Sim_add_body(SimObject* self, PyObject* args) {
    int type, bullet, fixed, awake, allow_sleep;
    float x, y, a, vx, vy, w, gs, ld, ad;
    if (!PyArg_ParseTuple(args, "iffffffpfpffpp", &type, &x, &y, &a, &vx, &vy, &w, &bullet, &gs, &fixed,
                          &ld, &ad, &awake, &allow_sleep)) return nullptr;
    b2BodyDef def;
    def.type = (b2BodyType)type;
    def.position.Set(x, y); def.angle = a;
    def.linearVelocity.Set(vx, vy); def.angularVelocity = w;
    def.bullet = bullet; def.gravityScale = gs; def.fixedRotation = fixed;
    def.linearDamping = ld; def.angularDamping = ad; def.awake = awake; def.allowSleep = allow_sleep;
    b2Body* b = self->world->CreateBody(&def);
    self->bodies->push_back(b);
    return PyLong_FromLong((long)self->bodies->size() - 1);
}

static bool read_points(PyObject* seq, std::vector<b2Vec2>& out) {
    Py_ssize_t n = PySequence_Size(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* p = PySequence_GetItem(seq, i);
        PyObject* px = PySequence_GetItem(p, 0); PyObject* py = PySequence_GetItem(p, 1);
        out.push_back(b2Vec2((float)PyFloat_AsDouble(px), (float)PyFloat_AsDouble(py)));
        Py_DECREF(px); Py_DECREF(py); Py_DECREF(p);
    }
    return !PyErr_Occurred();
}

// add_fixture(body, kind, data, friction, restitution, density, sensor, cat, mask, group)
//   kind "circle": data = (radius, px, py)
//   kind "polygon": data = (points, radius)
//   kind "chain": data = (points, prev or None, next or None)
static PyObject* Sim_add_fixture(SimObject* self, PyObject* args) {
    int bi, sensor, cat, mask, group; const char* kind; PyObject* data; float fr, re, de;
    if (!PyArg_ParseTuple(args, "isOfffpiii", &bi, &kind, &data, &fr, &re, &de, &sensor, &cat, &mask, &group))
        return nullptr;
    b2Body* b = body_at(self, bi); if (!b) return nullptr;
    b2FixtureDef fd;
    fd.friction = fr; fd.restitution = re; fd.density = de; fd.isSensor = sensor;
    fd.filter.categoryBits = (uint16)cat; fd.filter.maskBits = (uint16)mask; fd.filter.groupIndex = (int16)group;
    std::string k(kind);
    if (k == "circle") {
        float r, px, py; if (!PyArg_ParseTuple(data, "fff", &r, &px, &py)) return nullptr;
        b2CircleShape s; s.m_radius = r; s.m_p.Set(px, py);
        fd.shape = &s; b->CreateFixture(&fd);
    } else if (k == "polygon") {
        PyObject* pts; float r; if (!PyArg_ParseTuple(data, "Of", &pts, &r)) return nullptr;
        std::vector<b2Vec2> v; if (!read_points(pts, v)) return nullptr;
        b2PolygonShape s; s.Set(v.data(), (int32)v.size()); s.m_radius = r;
        fd.shape = &s; b->CreateFixture(&fd);
    } else if (k == "chain") {
        PyObject *pts, *prev, *next; if (!PyArg_ParseTuple(data, "OOO", &pts, &prev, &next)) return nullptr;
        std::vector<b2Vec2> v; if (!read_points(pts, v)) return nullptr;
        b2ChainShape s; s.CreateChain(v.data(), (int32)v.size());
        if (prev != Py_None) { std::vector<b2Vec2> p; PyObject* l = PyTuple_Pack(1, prev); read_points(l, p); Py_DECREF(l); s.SetPrevVertex(p[0]); }
        if (next != Py_None) { std::vector<b2Vec2> p; PyObject* l = PyTuple_Pack(1, next); read_points(l, p); Py_DECREF(l); s.SetNextVertex(p[0]); }
        fd.shape = &s; b->CreateFixture(&fd);
    } else {
        PyErr_SetString(PyExc_ValueError, "unknown fixture kind"); return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* Sim_step(SimObject* self, PyObject* args) {
    float dt; int vi, pi, n = 1;
    if (!PyArg_ParseTuple(args, "fii|i", &dt, &vi, &pi, &n)) return nullptr;
    for (int i = 0; i < n; ++i) self->world->Step(dt, vi, pi);
    Py_RETURN_NONE;
}
// state(body) -> (x, y, angle, vx, vy, w, awake)
static PyObject* Sim_state(SimObject* self, PyObject* args) {
    int i; if (!PyArg_ParseTuple(args, "i", &i)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    const b2Vec2& p = b->GetPosition(); const b2Vec2& v = b->GetLinearVelocity();
    return Py_BuildValue("(ddddddO)", (double)p.x, (double)p.y, (double)b->GetAngle(), (double)v.x, (double)v.y,
                         (double)b->GetAngularVelocity(), b->IsAwake() ? Py_True : Py_False);
}
static PyObject* Sim_set_velocity(SimObject* self, PyObject* args) {
    int i; float vx, vy, w;
    if (!PyArg_ParseTuple(args, "ifff", &i, &vx, &vy, &w)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    b->SetLinearVelocity(b2Vec2(vx, vy)); b->SetAngularVelocity(w);
    Py_RETURN_NONE;
}
static PyObject* Sim_set_transform(SimObject* self, PyObject* args) {
    int i; float x, y, a;
    if (!PyArg_ParseTuple(args, "ifff", &i, &x, &y, &a)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    b->SetTransform(b2Vec2(x, y), a);
    Py_RETURN_NONE;
}
static PyObject* Sim_set_awake(SimObject* self, PyObject* args) {
    int i, a; if (!PyArg_ParseTuple(args, "ip", &i, &a)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    b->SetAwake(a != 0);
    Py_RETURN_NONE;
}
static PyObject* Sim_mass(SimObject* self, PyObject* args) {
    int i; if (!PyArg_ParseTuple(args, "i", &i)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    return Py_BuildValue("(dd)", (double)b->GetMass(), (double)b->GetInertia());
}


// ---- the contact listener (mechanics/contact.py) ----
// listen(ball, blue, orange, step): bind the bodies (bind(): clears the records)
static PyObject* Sim_listen(SimObject* self, PyObject* args) {
    int b, c0, c1; long step;
    if (!PyArg_ParseTuple(args, "iiil", &b, &c0, &c1, &step)) return nullptr;
    Listener* L = self->listener;
    L->ball = body_at(self, b); L->cars[0] = body_at(self, c0); L->cars[1] = body_at(self, c1);
    if (PyErr_Occurred()) return nullptr;
    L->capture = true; L->step = step;
    L->active.clear(); L->recent.clear(); L->new_contacts.clear(); L->dedupe.clear();
    Py_RETURN_NONE;
}
static PyObject* Sim_begin_step(SimObject* self, PyObject*) {
    Listener* L = self->listener; L->step += 1; L->new_contacts.clear(); L->dedupe.clear(); Py_RETURN_NONE;
}
static PyObject* Sim_clear_new(SimObject* self, PyObject*) {
    Listener* L = self->listener; L->new_contacts.clear(); L->dedupe.clear(); Py_RETURN_NONE;
}
static PyObject* info_tuple(int team, const Info& i, bool is_new) {
    return Py_BuildValue("(slddddddddddddO)", team == 0 ? "blue" : "orange", i.step, i.point[0], i.point[1], i.normal[0],
                         i.normal[1], i.ball[0], i.ball[1], i.car[0], i.car[1], i.car_vel[0], i.car_vel[1], i.ball_vel[0],
                         i.ball_vel[1], is_new ? Py_True : Py_False);
}
// contacts(max_age) -> list of tuples (MechanicsContactListener.contacts_this_step)
static PyObject* Sim_contacts(SimObject* self, PyObject* args) {
    long max_age = 3; if (!PyArg_ParseTuple(args, "|l", &max_age)) return nullptr;
    Listener* L = self->listener;
    std::vector<std::pair<int, PyObject*>> out;
    for (auto& kv : L->active.items) out.push_back({kv.first, info_tuple(kv.first, kv.second, L->in_dedupe(kv.first, L->step))});
    for (auto& kv : L->recent.items) {
        if (L->step - kv.second.step <= max_age) {
            bool have = false; for (auto& o : out) if (o.first == kv.first) have = true;
            if (!have) out.push_back({kv.first, info_tuple(kv.first, kv.second, false)});
        }
    }
    PyObject* lst = PyList_New((Py_ssize_t)out.size());
    for (size_t k = 0; k < out.size(); ++k) PyList_SET_ITEM(lst, k, out[k].second);
    return lst;
}
static PyObject* Sim_new_contacts(SimObject* self, PyObject*) {
    Listener* L = self->listener;
    PyObject* lst = PyList_New((Py_ssize_t)L->new_contacts.size());
    for (size_t k = 0; k < L->new_contacts.size(); ++k)
        PyList_SET_ITEM(lst, k, info_tuple(L->new_contacts[k].first, L->new_contacts[k].second, true));
    return lst;
}
static PyObject* Sim_listener_step(SimObject* self, PyObject*) { return PyLong_FromLong(self->listener->step); }
static PyObject* Sim_active_teams(SimObject* self, PyObject*) {
    Listener* L = self->listener;
    PyObject* t = PyTuple_New((Py_ssize_t)L->active.items.size());
    for (size_t k = 0; k < L->active.items.size(); ++k) PyTuple_SET_ITEM(t, k, PyUnicode_FromString(L->active.items[k].first == 0 ? "blue" : "orange"));
    return t;
}
// ---- body extras: impulse, gravity scale, mass, awake ----
static PyObject* Sim_impulse(SimObject* self, PyObject* args) {
    int i, wake; float ix, iy, px, py;
    if (!PyArg_ParseTuple(args, "iffffp", &i, &ix, &iy, &px, &py, &wake)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    b->ApplyLinearImpulse(b2Vec2(ix, iy), b2Vec2(px, py), wake != 0);
    Py_RETURN_NONE;
}
static PyObject* Sim_gravity_scale(SimObject* self, PyObject* args) {
    int i; PyObject* v = nullptr; if (!PyArg_ParseTuple(args, "i|O", &i, &v)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    if (v) { b->SetGravityScale((float)PyFloat_AsDouble(v)); Py_RETURN_NONE; }
    return PyFloat_FromDouble((double)b->GetGravityScale());
}
static PyObject* Sim_lin_vel(SimObject* self, PyObject* args) {   // set the linear velocity only
    int i; float vx, vy; if (!PyArg_ParseTuple(args, "iff", &i, &vx, &vy)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    b->SetLinearVelocity(b2Vec2(vx, vy)); Py_RETURN_NONE;
}
static PyObject* Sim_ang_vel(SimObject* self, PyObject* args) {
    int i; float w; if (!PyArg_ParseTuple(args, "if", &i, &w)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    b->SetAngularVelocity(w); Py_RETURN_NONE;
}

// fixtures(body) -> number; filter(body, k[, cat, mask, group]) (k in creation order)
static b2Fixture* fixture_at(b2Body* b, int k) {
    std::vector<b2Fixture*> v;
    for (b2Fixture* f = b->GetFixtureList(); f; f = f->GetNext()) v.push_back(f);
    int n = (int)v.size();
    if (k < 0 || k >= n) return nullptr;
    return v[n - 1 - k];
}
static PyObject* Sim_fixture_count(SimObject* self, PyObject* args) {
    int i; if (!PyArg_ParseTuple(args, "i", &i)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    int n = 0; for (b2Fixture* f = b->GetFixtureList(); f; f = f->GetNext()) ++n;
    return PyLong_FromLong(n);
}
static PyObject* Sim_filter(SimObject* self, PyObject* args) {
    int i, k, cat = -1, mask = -1, group = 0;
    if (!PyArg_ParseTuple(args, "ii|iii", &i, &k, &cat, &mask, &group)) return nullptr;
    b2Body* b = body_at(self, i); if (!b) return nullptr;
    b2Fixture* f = fixture_at(b, k); if (!f) { PyErr_SetString(PyExc_IndexError, "fixture"); return nullptr; }
    if (cat >= 0) {
        b2Filter fl; fl.categoryBits = (uint16)cat; fl.maskBits = (uint16)mask; fl.groupIndex = (int16)group;
        f->SetFilterData(fl);
        Py_RETURN_NONE;
    }
    const b2Filter& fl = f->GetFilterData();
    return Py_BuildValue("(iii)", (int)fl.categoryBits, (int)fl.maskBits, (int)fl.groupIndex);
}
static PyMethodDef Sim_methods[] = {
    {"flags", (PyCFunction)Sim_flags, METH_VARARGS, ""},
    {"materials", (PyCFunction)Sim_materials, METH_VARARGS, ""},
    {"ball_static_override", (PyCFunction)Sim_ball_override, METH_VARARGS, ""},
    {"set_ball", (PyCFunction)Sim_set_ball, METH_VARARGS, ""},
    {"add_body", (PyCFunction)Sim_add_body, METH_VARARGS, ""},
    {"add_fixture", (PyCFunction)Sim_add_fixture, METH_VARARGS, ""},
    {"step", (PyCFunction)Sim_step, METH_VARARGS, ""},
    {"state", (PyCFunction)Sim_state, METH_VARARGS, ""},
    {"set_velocity", (PyCFunction)Sim_set_velocity, METH_VARARGS, ""},
    {"set_transform", (PyCFunction)Sim_set_transform, METH_VARARGS, ""},
    {"set_awake", (PyCFunction)Sim_set_awake, METH_VARARGS, ""},
    {"mass", (PyCFunction)Sim_mass, METH_VARARGS, ""},
    {"listen", (PyCFunction)Sim_listen, METH_VARARGS, ""},
    {"begin_step", (PyCFunction)Sim_begin_step, METH_NOARGS, ""},
    {"clear_new", (PyCFunction)Sim_clear_new, METH_NOARGS, ""},
    {"contacts", (PyCFunction)Sim_contacts, METH_VARARGS, ""},
    {"new_contacts", (PyCFunction)Sim_new_contacts, METH_NOARGS, ""},
    {"listener_step", (PyCFunction)Sim_listener_step, METH_NOARGS, ""},
    {"active_teams", (PyCFunction)Sim_active_teams, METH_NOARGS, ""},
    {"impulse", (PyCFunction)Sim_impulse, METH_VARARGS, ""},
    {"gravity_scale", (PyCFunction)Sim_gravity_scale, METH_VARARGS, ""},
    {"lin_vel", (PyCFunction)Sim_lin_vel, METH_VARARGS, ""},
    {"ang_vel", (PyCFunction)Sim_ang_vel, METH_VARARGS, ""},
    {"fixture_count", (PyCFunction)Sim_fixture_count, METH_VARARGS, ""},
    {"filter", (PyCFunction)Sim_filter, METH_VARARGS, ""},
    {nullptr, nullptr, 0, nullptr}};

static PyTypeObject SimType = {PyVarObject_HEAD_INIT(nullptr, 0)};

// ---------------------------------------------------------------------------
// the car (milestone B)
// ---------------------------------------------------------------------------
#define CAR_DOUBLES(X) X(angle) X(angvel) X(jump_thrust) X(air_time) X(boost) X(goal_timer) X(air_lock) \
    X(team_facing) X(facing) X(turn_timer) X(detach_v) X(dodge_timer) X(dodge_elapsed) X(air_roll_time) \
    X(air_control_time) X(sim_time) X(air_roll_last_time) X(flip_reset_cooldown) X(was_airborne_for) \
    X(coyote_time) X(tip_rest_s)
#define CAR_LONGS(X) X(jumps_used) X(turn_count) X(stick_frames) X(mech_seed) X(draws) X(flip_reset_count) \
    X(stall_count) X(recovery_landings) X(rejected_jump_count) X(rejected_boost_count) X(landing_count)
#define CAR_BOOLS(X) X(grounded) X(jump_prev) X(flip_available) X(jump_hold_active) X(grounded_at_pre) X(has_tip_prev)
#define CAR_PAIRS(X) X(pos) X(vel) X(normal) X(jump_axis) X(stick) X(last_dodge_local) X(last_dodge_world) X(tip_prev)
#define PARAM_FIELDS(X) X(gravity) X(jump_impulse) X(jump_force) X(double_jump_scale) X(drive_accel_scale) \
    X(max_drive_speed) X(coast_decel) X(boost_accel) X(boost_cap) X(boost_consumption) X(boost_regen) \
    X(dodge_speed) X(dodge_free_fall) X(air_control_rate) X(air_control_accel) X(turn_time) X(sticky_accel)

struct CarObject {
    PyObject_HEAD
    PyObject* sim;          // keeps the world alive
    gsb::CarConst* K;
    gsb::Car* car;
};

static double dget(PyObject* d, const char* k) {
    PyObject* v = PyDict_GetItemString(d, k);
    if (!v) { PyErr_Format(PyExc_KeyError, "missing constant %s", k); return 0.0; }
    return PyFloat_AsDouble(v);
}
static void read_curve(PyObject* seq, gsb::Curve& c) {
    Py_ssize_t n = PySequence_Size(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* kv = PySequence_GetItem(seq, i);
        PyObject* a = PySequence_GetItem(kv, 0); PyObject* b = PySequence_GetItem(kv, 1);
        c.t.push_back(PyFloat_AsDouble(a)); c.v.push_back(PyFloat_AsDouble(b));
        Py_DECREF(a); Py_DECREF(b); Py_DECREF(kv);
    }
}
static void read_doubles(PyObject* seq, std::vector<double>& out) {
    Py_ssize_t n = PySequence_Size(seq);
    for (Py_ssize_t i = 0; i < n; ++i) { PyObject* v = PySequence_GetItem(seq, i); out.push_back(PyFloat_AsDouble(v)); Py_DECREF(v); }
}

// Car(sim, body_index, constants: dict)
static int Car_init(CarObject* self, PyObject* args, PyObject*) {
    PyObject *simo, *K; int bi;
    if (!PyArg_ParseTuple(args, "OiO", &simo, &bi, &K)) return -1;
    SimObject* s = (SimObject*)simo;
    b2Body* b = body_at(s, bi); if (!b) return -1;
    Py_INCREF(simo); self->sim = simo;
    gsb::CarConst* k = new gsb::CarConst();
#define KD(n) k->n = dget(K, #n);
    KD(accel_unit) KD(air_torque_accel) KD(align_rate) KD(ride_height) KD(roll_resist) KD(susp_len) KD(susp_x)
    KD(brake_force_scaler) KD(move_force_scaler) KD(jump_cancel) KD(jump_force_time) KD(max_fuel) KD(air_damping)
    KD(bottom) KD(half_len) KD(coast_fraction) KD(moving_away) KD(throttle_min_align) KD(turn_drive_delay)
    KD(air_control_gain) KD(air_roll_speed) KD(max_angvel) KD(hard_speed) KD(dodge_spin) KD(coyote) KD(tip_rest)
    KD(tip_rate) KD(flip_margin) KD(flip_cooldown) KD(flip_roll_window) KD(a) KD(d) KD(g) KD(c) KD(floor) KD(goal_top)
#undef KD
    k->ground_mask = (uint16)dget(K, "ground_mask");
    k->has_coast_fraction = dget(K, "has_coast_fraction") != 0.0;
    k->hold_uses_brake = dget(K, "hold_uses_brake") != 0.0;
    read_curve(PyDict_GetItemString(K, "brake"), k->brake);
    read_curve(PyDict_GetItemString(K, "drive"), k->drive);
    read_doubles(PyDict_GetItemString(K, "prehold"), k->prehold);
    read_doubles(PyDict_GetItemString(K, "arcs"), k->arcs);
    std::vector<double> poly; read_doubles(PyDict_GetItemString(K, "poly"), poly);
    for (size_t i = 0; i + 1 < poly.size(); i += 2) k->poly.push_back({poly[i], poly[i + 1]});
    if (PyErr_Occurred()) { delete k; return -1; }
    self->K = k;
    self->car = new gsb::Car();
    self->car->K = k; self->car->world = s->world; self->car->body = b;
    return 0;
}
static void Car_dealloc(CarObject* self) {
    delete self->car; delete self->K; Py_XDECREF(self->sim);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

// load(state: dict) - every field (and the params) from the Python car
static PyObject* Car_load(CarObject* self, PyObject* args) {
    PyObject* st; if (!PyArg_ParseTuple(args, "O!", &PyDict_Type, &st)) return nullptr;
    gsb::Car* c = self->car;
#define LD(n) { PyObject* v = PyDict_GetItemString(st, #n); if (v) c->n = PyFloat_AsDouble(v); }
#define LL(n) { PyObject* v = PyDict_GetItemString(st, #n); if (v) c->n = (decltype(c->n))PyLong_AsLongLong(v); }
#define LB(n) { PyObject* v = PyDict_GetItemString(st, #n); if (v) c->n = PyObject_IsTrue(v) != 0; }
#define LP(n) { PyObject* v = PyDict_GetItemString(st, #n); if (v) { PyObject* a = PySequence_GetItem(v, 0); PyObject* b = PySequence_GetItem(v, 1); \
        c->n[0] = PyFloat_AsDouble(a); c->n[1] = PyFloat_AsDouble(b); Py_DECREF(a); Py_DECREF(b); } }
#define LPAR(n) { PyObject* v = PyDict_GetItemString(st, "p_" #n); if (v) c->P.n = PyFloat_AsDouble(v); }
    CAR_DOUBLES(LD) CAR_LONGS(LL) CAR_BOOLS(LB) CAR_PAIRS(LP) PARAM_FIELDS(LPAR)
    { PyObject* v = PyDict_GetItemString(st, "events"); if (v) c->events = (uint32_t)PyLong_AsUnsignedLong(v); }
    if (PyErr_Occurred()) return nullptr;
    Py_RETURN_NONE;
}
static PyObject* Car_dump(CarObject* self, PyObject*) {
    gsb::Car* c = self->car;
    PyObject* d = PyDict_New();
#define DD(n) { PyObject* v = PyFloat_FromDouble(c->n); PyDict_SetItemString(d, #n, v); Py_DECREF(v); }
#define DL_(n) { PyObject* v = PyLong_FromLongLong((long long)c->n); PyDict_SetItemString(d, #n, v); Py_DECREF(v); }
#define DB(n) { PyDict_SetItemString(d, #n, c->n ? Py_True : Py_False); }
#define DP(n) { PyObject* v = Py_BuildValue("(dd)", c->n[0], c->n[1]); PyDict_SetItemString(d, #n, v); Py_DECREF(v); }
    CAR_DOUBLES(DD) CAR_LONGS(DL_) CAR_BOOLS(DB) CAR_PAIRS(DP)
    { PyObject* v = PyLong_FromUnsignedLong(c->events); PyDict_SetItemString(d, "events", v); Py_DECREF(v); }
#define DPAR(n) { PyObject* v = PyFloat_FromDouble(c->P.n); PyDict_SetItemString(d, "p_" #n, v); Py_DECREF(v); }
    PARAM_FIELDS(DPAR)
    return d;
}
// pre_step(dt, move, jump, boost, fx, fy, air_roll, air_control, has_stick, sx, sy)
static PyObject* Car_pre_step(CarObject* self, PyObject* args) {
    double dt; gsb::Action a; int j, b, hs;
    if (!PyArg_ParseTuple(args, "ddppddddpdd", &dt, &a.move, &j, &b, &a.fx, &a.fy, &a.air_roll, &a.air_control,
                          &hs, &a.sx, &a.sy)) return nullptr;
    a.jump = j; a.boost = b; a.has_stick = hs;
    self->car->pre_step(dt, a);
    Py_RETURN_NONE;
}
static PyObject* Car_post_step(CarObject* self, PyObject* args) {
    double dt; if (!PyArg_ParseTuple(args, "d", &dt)) return nullptr;
    self->car->post_step(dt);
    Py_RETURN_NONE;
}
static PyObject* Car_observe_ball_contact(CarObject* self, PyObject* args) {
    double bx, by, r; int hp;
    if (!PyArg_ParseTuple(args, "dddp", &bx, &by, &r, &hp)) return nullptr;
    return PyLong_FromLong(self->car->observe_ball_contact(bx, by, r, hp));
}

// fast field access: the field list is CAR_FIELD_NAMES (index = position)
static const char* CAR_FIELD_NAMES[] = {
#define NM(n) #n,
    CAR_DOUBLES(NM) CAR_LONGS(NM) CAR_BOOLS(NM) CAR_PAIRS(NM)
#undef NM
    nullptr};
static PyObject* Car_field_names(PyObject*, PyObject*) {
    PyObject* l = PyList_New(0);
    for (int i = 0; CAR_FIELD_NAMES[i]; ++i) { PyObject* s = PyUnicode_FromString(CAR_FIELD_NAMES[i]); PyList_Append(l, s); Py_DECREF(s); }
    return l;
}
static PyObject* Car_geti(CarObject* self, PyObject* arg) {
    long i = PyLong_AsLong(arg); gsb::Car* c = self->car; long k = 0;
#define GD(n) if (i == k++) return PyFloat_FromDouble(c->n);
#define GL(n) if (i == k++) return PyLong_FromLongLong((long long)c->n);
#define GB(n) if (i == k++) { if (c->n) Py_RETURN_TRUE; Py_RETURN_FALSE; }
#define GP(n) if (i == k++) return Py_BuildValue("(dd)", c->n[0], c->n[1]);
    CAR_DOUBLES(GD) CAR_LONGS(GL) CAR_BOOLS(GB) CAR_PAIRS(GP)
    PyErr_SetString(PyExc_IndexError, "car field"); return nullptr;
}
static PyObject* Car_seti(CarObject* self, PyObject* args) {
    long i; PyObject* v; if (!PyArg_ParseTuple(args, "lO", &i, &v)) return nullptr;
    gsb::Car* c = self->car; long k = 0;
#define SD(n) if (i == k++) { c->n = PyFloat_AsDouble(v); goto done; }
#define SL(n) if (i == k++) { c->n = (decltype(c->n))PyLong_AsLongLong(v); goto done; }
#define SB(n) if (i == k++) { c->n = PyObject_IsTrue(v) != 0; goto done; }
#define SP(n) if (i == k++) { PyObject* a = PySequence_GetItem(v, 0); PyObject* b = PySequence_GetItem(v, 1); \
        c->n[0] = PyFloat_AsDouble(a); c->n[1] = PyFloat_AsDouble(b); Py_XDECREF(a); Py_XDECREF(b); goto done; }
    CAR_DOUBLES(SD) CAR_LONGS(SL) CAR_BOOLS(SB) CAR_PAIRS(SP)
    PyErr_SetString(PyExc_IndexError, "car field"); return nullptr;
done:
    if (PyErr_Occurred()) return nullptr;
    Py_RETURN_NONE;
}
// one component of a pair: setc(index, component, value)
static PyObject* Car_setc(CarObject* self, PyObject* args) {
    long i, j; double v; if (!PyArg_ParseTuple(args, "lld", &i, &j, &v)) return nullptr;
    gsb::Car* c = self->car; long k = 0;
#define CNT(n) k++;
    CAR_DOUBLES(CNT) CAR_LONGS(CNT) CAR_BOOLS(CNT)
#undef CNT
#define PC(n) if (i == k++) { c->n[j & 1] = v; Py_RETURN_NONE; }
    CAR_PAIRS(PC)
    PyErr_SetString(PyExc_IndexError, "car pair"); return nullptr;
}
static PyObject* Car_set_params(CarObject* self, PyObject* args) {
    PyObject* d; if (!PyArg_ParseTuple(args, "O!", &PyDict_Type, &d)) return nullptr;
#define SPAR(n) { PyObject* v = PyDict_GetItemString(d, #n); if (v) self->car->P.n = PyFloat_AsDouble(v); }
    PARAM_FIELDS(SPAR)
    Py_RETURN_NONE;
}
static PyObject* Car_reset(CarObject* self, PyObject* args) {
    double x, y, a; if (!PyArg_ParseTuple(args, "ddd", &x, &y, &a)) return nullptr;
    self->car->reset(x, y, a); Py_RETURN_NONE;
}
// set_pose(x, y, angle, vx, vy, w, jumps_used, boost or None, grounded)
static PyObject* Car_set_pose(CarObject* self, PyObject* args) {
    double x, y, a, vx, vy, w; long ju; PyObject* b; int gr;
    if (!PyArg_ParseTuple(args, "ddddddlOp", &x, &y, &a, &vx, &vy, &w, &ju, &b, &gr)) return nullptr;
    self->car->set_pose(x, y, a, vx, vy, w, ju, b != Py_None, b != Py_None ? PyFloat_AsDouble(b) : 0.0, gr);
    Py_RETURN_NONE;
}
static PyObject* Car_events(CarObject* self, PyObject*) { return PyLong_FromUnsignedLong(self->car->events); }
static PyMethodDef Car_methods[] = {
    {"events", (PyCFunction)Car_events, METH_NOARGS, ""},
    {"load", (PyCFunction)Car_load, METH_VARARGS, ""},
    {"dump", (PyCFunction)Car_dump, METH_NOARGS, ""},
    {"pre_step", (PyCFunction)Car_pre_step, METH_VARARGS, ""},
    {"post_step", (PyCFunction)Car_post_step, METH_VARARGS, ""},
    {"observe_ball_contact", (PyCFunction)Car_observe_ball_contact, METH_VARARGS, ""},
    {"geti", (PyCFunction)Car_geti, METH_O, ""},
    {"seti", (PyCFunction)Car_seti, METH_VARARGS, ""},
    {"setc", (PyCFunction)Car_setc, METH_VARARGS, ""},
    {"set_params", (PyCFunction)Car_set_params, METH_VARARGS, ""},
    {"reset", (PyCFunction)Car_reset, METH_VARARGS, ""},
    {"set_pose", (PyCFunction)Car_set_pose, METH_VARARGS, ""},
    {"field_names", (PyCFunction)Car_field_names, METH_NOARGS | METH_STATIC, ""},
    {nullptr, nullptr, 0, nullptr}};
static PyTypeObject CarType = {PyVarObject_HEAD_INIT(nullptr, 0)};

static struct PyModuleDef moddef = {PyModuleDef_HEAD_INIT, "gsbsim", "GSB physics (phase 3)", -1, nullptr};

PyMODINIT_FUNC PyInit_gsbsim(void) {
    SimType.tp_name = "gsbsim.Sim";
    SimType.tp_basicsize = sizeof(SimObject);
    SimType.tp_flags = Py_TPFLAGS_DEFAULT;
    SimType.tp_new = PyType_GenericNew;
    SimType.tp_init = (initproc)Sim_init;
    SimType.tp_dealloc = (destructor)Sim_dealloc;
    SimType.tp_methods = Sim_methods;
    if (PyType_Ready(&SimType) < 0) return nullptr;
    PyObject* m = PyModule_Create(&moddef);
    if (!m) return nullptr;
    Py_INCREF(&SimType);
    PyModule_AddObject(m, "Sim", (PyObject*)&SimType);
    CarType.tp_name = "gsbsim.Car";
    CarType.tp_basicsize = sizeof(CarObject);
    CarType.tp_flags = Py_TPFLAGS_DEFAULT;
    CarType.tp_new = PyType_GenericNew;
    CarType.tp_init = (initproc)Car_init;
    CarType.tp_dealloc = (destructor)Car_dealloc;
    CarType.tp_methods = Car_methods;
    if (PyType_Ready(&CarType) < 0) return nullptr;
    Py_INCREF(&CarType);
    PyModule_AddObject(m, "Car", (PyObject*)&CarType);
    return m;
}
