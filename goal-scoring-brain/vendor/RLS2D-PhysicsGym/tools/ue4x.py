"""UE4.27 cooked package reader with export table support."""
import json, struct, os

_DB = None


def db(path=r"pak\assets_names.json"):
    global _DB
    if _DB is None:
        _DB = json.load(open(path))
    return _DB


class Pkg:
    def __init__(self, uasset, uexp=None):
        key = uasset.replace("/", "\\")
        self.path = uasset
        self.names = db()[key]["names"]
        self.ua = open(uasset, "rb").read()
        self.uexp = open(uexp, "rb").read() if uexp else b""
        self.ua_size = len(self.ua)
        self._summary()
        self._imports()
        self._exports()

    # ---------------- header ----------------
    def _summary(self):
        b = self.ua
        p = 8
        p += 4  # legacy ue3
        self.ue4, self.lic = struct.unpack_from("<ii", b, p); p += 8
        cv, = struct.unpack_from("<i", b, p); p += 4
        for _ in range(cv):
            p += 20
            n, = struct.unpack_from("<i", b, p); p += 4 + max(n, 0)
        self.total_header, = struct.unpack_from("<i", b, p); p += 4
        self.pkg_name, p = self._fstr(b, p)
        self.flags, = struct.unpack_from("<I", b, p); p += 4
        for f in ("name_count", "name_off", "gath_count", "gath_off",
                  "export_count", "export_off", "import_count", "import_off",
                  "depends_off", "softref_count", "softref_off"):
            v, = struct.unpack_from("<i", b, p); p += 4
            setattr(self, f, v)

    @staticmethod
    def _fstr(b, p):
        n, = struct.unpack_from("<i", b, p); p += 4
        if n == 0:
            return "", p
        if n > 0:
            return b[p:p + n - 1].decode("latin-1", "replace"), p + n
        return b[p:p + (-n) * 2].decode("utf-16-le", "replace").rstrip("\x00"), p + (-n) * 2

    def fname(self, b, p):
        i, n = struct.unpack_from("<ii", b, p)
        s = self.names[i] if 0 <= i < len(self.names) else "<%d>" % i
        if n:
            s += "_%d" % (n - 1)
        return s, p + 8

    def _imports(self):
        self.imports = []
        p = self.import_off
        for _ in range(self.import_count):
            cp, p = self.fname(self.ua, p)
            cn, p = self.fname(self.ua, p)
            outer, = struct.unpack_from("<i", self.ua, p); p += 4
            nm, p = self.fname(self.ua, p)
            self.imports.append((nm, cn, cp, outer))

    def _exports(self):
        self.exports = []
        p = self.export_off
        for _ in range(self.export_count):
            cls, = struct.unpack_from("<i", self.ua, p)
            sup, = struct.unpack_from("<i", self.ua, p + 4)
            tmpl, = struct.unpack_from("<i", self.ua, p + 8)
            outer, = struct.unpack_from("<i", self.ua, p + 12)
            nm, _ = self.fname(self.ua, p + 16)
            flags, = struct.unpack_from("<I", self.ua, p + 24)
            size, = struct.unpack_from("<q", self.ua, p + 28)
            off, = struct.unpack_from("<q", self.ua, p + 36)
            self.exports.append(dict(class_idx=cls, super_idx=sup, template_idx=tmpl,
                                     outer=outer, name=nm, flags=flags,
                                     size=size, offset=off))
            p += 104

    def resolve(self, idx):
        if idx == 0:
            return "None"
        if idx < 0:
            k = -idx - 1
            if 0 <= k < len(self.imports):
                return self.imports[k][0]
            return "<imp %d>" % k
        k = idx - 1
        if 0 <= k < len(self.exports):
            return self.exports[k]["name"]
        return "<exp %d>" % k

    def export_class(self, ex):
        return self.resolve(ex["class_idx"])

    def export_data(self, ex):
        off = ex["offset"] - self.ua_size
        if off < 0:
            off = 0
        return self.uexp[off: off + ex["size"]]

    def list_exports(self):
        for i, e in enumerate(self.exports):
            print("%3d %-46s cls=%-28s outer=%-3d size=%-7d off=%d" % (
                i, e["name"], self.export_class(e), e["outer"], e["size"], e["offset"]))

    # ---------------- property stream ----------------
    RAW = {"Vector2D": (8, 2), "Vector": (12, 3), "Rotator": (12, 3),
           "LinearColor": (16, 4), "Quat": (16, 4), "Color": (4, None), "Guid": (16, None)}

    def parse(self, p=0, end=None, depth=0, buf=None):
        b = buf if buf is not None else self.uexp
        if end is None:
            end = len(b)
        out = []
        guard = 0
        while p <= end - 20:
            guard += 1
            if guard > 100000:
                break
            start = p
            try:
                name, p = self.fname(b, p)
                if name == "None":
                    break
                typ, p = self.fname(b, p)
                size, = struct.unpack_from("<i", b, p); p += 4
                aidx, = struct.unpack_from("<i", b, p); p += 4
                extra = {}
                if typ == "StructProperty":
                    extra["struct"], p = self.fname(b, p); p += 16
                elif typ == "BoolProperty":
                    extra["value"] = b[p]; p += 1
                elif typ in ("ByteProperty", "EnumProperty"):
                    extra["enum"], p = self.fname(b, p)
                elif typ in ("ArrayProperty", "SetProperty"):
                    extra["inner"], p = self.fname(b, p)
                elif typ == "MapProperty":
                    extra["inner"], p = self.fname(b, p)
                    extra["vtype"], p = self.fname(b, p)
                hasg = b[p]; p += 1
                if hasg:
                    p += 16
            except Exception:
                break
            vs = p
            try:
                val = self._value(b, typ, size, p, extra, depth)
            except Exception as e:
                val = "<err %s>" % e
            out.append((name, typ, val, extra))
            p = vs + size
            if p <= start:
                break
        return out, p

    def _value(self, b, typ, size, p, extra, depth):
        if typ == "FloatProperty" and size == 4:
            return round(struct.unpack_from("<f", b, p)[0], 6)
        if typ == "DoubleProperty" and size == 8:
            return struct.unpack_from("<d", b, p)[0]
        if typ in ("IntProperty", "UInt32Property") and size == 4:
            return struct.unpack_from("<i", b, p)[0]
        if typ == "Int64Property" and size == 8:
            return struct.unpack_from("<q", b, p)[0]
        if typ == "BoolProperty":
            return bool(extra.get("value"))
        if typ == "NameProperty":
            return self.fname(b, p)[0]
        if typ in ("ObjectProperty", "ClassProperty", "WeakObjectProperty", "InterfaceProperty"):
            v, = struct.unpack_from("<i", b, p)
            return self.resolve(v)
        if typ in ("ByteProperty", "EnumProperty"):
            if size == 8:
                return self.fname(b, p)[0]
            if size == 1:
                return b[p]
            return b[p:p + size].hex()
        if typ == "StrProperty":
            return b[p:p + size].decode("utf-8", "replace")
        if typ == "StructProperty":
            sn = extra.get("struct", "")
            if sn in self.RAW and size == self.RAW[sn][0]:
                n = self.RAW[sn][1]
                if n:
                    return [round(struct.unpack_from("<f", b, p + 4 * i)[0], 4) for i in range(n)]
                return b[p:p + size].hex()
            if depth < 14 and size > 0:
                sub, ep = self.parse(p, p + size, depth + 1, b)
                if sub and ep <= p + size + 1:
                    return sub
            return b[p:p + size].hex()
        if typ == "ArrayProperty":
            return self._array(b, p, size, extra.get("inner"), depth)
        return b[p:p + size].hex()

    def _array(self, b, p, size, inner, depth):
        cnt, = struct.unpack_from("<i", b, p)
        q = p + 4
        lim = p + size
        items = []
        for _ in range(min(cnt, 50000)):
            if q >= lim:
                break
            if inner == "StructProperty" and depth < 14:
                sub, q2 = self.parse(q, lim, depth + 1, b)
                items.append(sub)
                q = q2 if q2 > q else q + 1
            elif inner == "FloatProperty":
                items.append(round(struct.unpack_from("<f", b, q)[0], 6)); q += 4
            elif inner == "IntProperty":
                items.append(struct.unpack_from("<i", b, q)[0]); q += 4
            elif inner == "NameProperty":
                v, q = self.fname(b, q); items.append(v)
            elif inner in ("ObjectProperty", "ClassProperty"):
                v, = struct.unpack_from("<i", b, q); q += 4
                items.append(self.resolve(v))
            elif inner == "ByteProperty":
                items.append(b[q]); q += 1
            elif inner == "BoolProperty":
                items.append(bool(b[q])); q += 1
            elif inner == "StrProperty":
                s, q = self._fstr(b, q); items.append(s)
            else:
                break
        return items


def dump(nodes, out=print, ind=0):
    for name, typ, val, extra in nodes:
        pad = "  " * ind
        if isinstance(val, list) and val and isinstance(val[0], list):
            out("%s%s <%s/%s> [%d]" % (pad, name, typ, extra.get("struct", ""), len(val)))
            for k, sub in enumerate(val):
                out("%s  [%d]" % (pad, k))
                dump(sub, out, ind + 2)
        else:
            sf = "/" + extra["struct"] if extra.get("struct") else ""
            ef = " enum=" + extra["enum"] if extra.get("enum") else ""
            out("%s%s <%s%s%s> = %r" % (pad, name, typ, sf, ef, val))
