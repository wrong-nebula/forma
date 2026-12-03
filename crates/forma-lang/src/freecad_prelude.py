import math
import os

import FreeCAD as App
import Part

S = 1000.0       # Forma works in metres, FreeCAD in millimetres
POLY_SEGS = 12   # an explicit segs= at or below this builds a true N-sided prism, otherwise a round solid

_REQ = object()
_O = App.Vector(0, 0, 0)
_X, _Y, _Z = App.Vector(1, 0, 0), App.Vector(0, 1, 0), App.Vector(0, 0, 1)
_DOC = App.newDocument("Forma")
_PARTS = []


class _P(object):
    """A shape plus the material it carries through the pipeline."""

    __slots__ = ("s", "mat")

    def __init__(self, s, mat=None):
        self.s, self.mat = s, mat


# ---------------------------------------------------------------- helpers

def _arg(a, k, i, names, default=_REQ):
    for n in names:
        if n in k:
            return k[n]
    if i is not None and i < len(a):
        return a[i]
    if default is _REQ:
        raise ValueError("forma: missing argument '%s'" % names[0])
    return default


def _vec(p):
    return App.Vector(p[0] * S, p[1] * S, p[2] * S)


def _pts(v):
    if len(v) == 3 and not hasattr(v[0], "__len__"):
        return [v]
    return list(v)


def _bb(sh):
    try:
        return sh.optimalBoundingBox(False, False)
    except Exception:
        return sh.BoundBox


def _moved(sh, v):
    sh = sh.copy()
    sh.translate(v)
    return sh


def _rotated(sh, rx, ry, rz):
    sh = sh.copy()
    for axis, deg in ((_X, rx), (_Y, ry), (_Z, rz)):
        if deg:
            sh.rotate(_O, axis, deg)
    return sh


def _solid(sh):
    solids = sh.Solids
    return solids[0] if len(solids) == 1 else sh


def _clean(sh):
    try:
        r = sh.removeSplitter()
        if not r.isNull() and r.isValid():
            sh = r
    except Exception:
        pass
    return _solid(sh)


def _ok(sh):
    try:
        return (not sh.isNull()) and sh.isValid() and len(sh.Solids) > 0 and abs(sh.Volume) > 1e-9
    except Exception:
        return False


def _fix(sh, what):
    if not _ok(sh):
        raise RuntimeError("forma: FreeCAD could not build %s" % what)
    if sh.Volume < 0:
        sh.reverse()
    return _solid(sh)


def _fuse_all(shapes):
    if len(shapes) == 1:
        return shapes[0]
    return _clean(shapes[0].multiFuse(shapes[1:]))


def _axis(sh, axis):
    axis = str(axis).lower()
    if axis == "x":
        return _rotated(sh, 0, 90, 0)
    if axis == "y":
        return _rotated(sh, 90, 0, 0)
    return sh


def _place(sh, k, at=True, mat=None):
    r = k.get("rot", k.get("rotate"))
    if r is not None:
        sh = _rotated(sh, r[0], r[1], r[2])
    p = k.get("at", k.get("center")) if at else None
    if p is not None:
        copies = [_moved(sh, _vec(q)) for q in _pts(p)]
        if copies:
            sh = _fuse_all(copies)
    if k.get("z0") is not None:
        sh = _moved(sh, App.Vector(0, 0, k["z0"] * S - _bb(sh).ZMin))
    return _P(sh, mat)


def _ngon(r, n, z):
    pts = [App.Vector(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]
    return Part.makePolygon(pts + [pts[0]])


def _frustum(r0, r1, h, segs):
    """Cone, cylinder or N-gon prism centred on the origin, z in [-h/2, h/2]."""
    r0, r1, h = r0 * S, r1 * S, h * S
    eps = 1e-9 * S
    if r0 <= eps and r1 <= eps:
        raise ValueError("forma: cone needs a positive radius")
    if segs is not None and int(segs) <= POLY_SEGS:
        n = max(3, int(segs))
        if abs(r0 - r1) <= eps:
            sh = Part.Face(_ngon(r0, n, -h / 2)).extrude(App.Vector(0, 0, h))
        else:
            lo = _ngon(r0, n, -h / 2) if r0 > eps else Part.Vertex(0, 0, -h / 2)
            hi = _ngon(r1, n, h / 2) if r1 > eps else Part.Vertex(0, 0, h / 2)
            sh = Part.makeLoft([lo, hi], True, True)
        return _fix(sh, "a %d-sided prism" % n)
    base = App.Vector(0, 0, -h / 2)
    if abs(r0 - r1) <= eps:
        return Part.makeCylinder(r0, h, base)
    return Part.makeCone(max(r0, 0.0), max(r1, 0.0), h, base)


# ---------------------------------------------------------------- primitives

def box(*a, **k):
    sx = _arg(a, k, 0, ("sx", "x", "w", "width"))
    sy = _arg(a, k, 1, ("sy", "y", "d", "depth"), sx)
    sz = _arg(a, k, 2, ("sz", "z", "h", "height"), sy)
    sh = Part.makeBox(sx * S, sy * S, sz * S, App.Vector(-sx * S / 2, -sy * S / 2, -sz * S / 2))
    return _place(sh, k)


def cyl(*a, **k):
    r = _arg(a, k, 0, ("r", "radius"))
    h = _arg(a, k, 1, ("h", "height", "len", "length"))
    segs = _arg(a, k, 2, ("segs", "segments", "sides"), None)
    sh = _axis(_frustum(r, r, h, segs), _arg(a, k, 3, ("axis",), "z"))
    return _place(sh, k)


cylinder = prism = cyl


def cone(*a, **k):
    r0 = _arg(a, k, 0, ("r0", "r_bot", "r_bottom"))
    r1 = _arg(a, k, 1, ("r1", "r_top"))
    h = _arg(a, k, 2, ("h", "height"))
    segs = _arg(a, k, 3, ("segs", "segments"), None)
    return _place(_axis(_frustum(r0, r1, h, segs), k.get("axis", "z")), k)


frustum = cone


def sphere(*a, **k):
    return _place(Part.makeSphere(_arg(a, k, 0, ("r", "radius")) * S), k)


def torus(*a, **k):
    major = _arg(a, k, 0, ("R", "major"))
    minor = _arg(a, k, 1, ("r", "minor"))
    return _place(Part.makeTorus(major * S, minor * S), k)


def pipe(*a, **k):
    ro = _arg(a, k, 0, ("r_out", "ro", "outer", "r"))
    ri = _arg(a, k, 1, ("r_in", "ri", "inner"))
    h = _arg(a, k, 2, ("h", "height", "len", "length"))
    segs = _arg(a, k, 3, ("segs", "segments"), None)
    if not 0 < ri < ro:
        raise ValueError("forma: pipe requires 0 < r_in < r_out")
    sh = _fix(_frustum(ro, ro, h, segs).cut(_frustum(ri, ri, h * 1.5, segs)), "a pipe")
    return _place(_axis(sh, _arg(a, k, 4, ("axis",), "z")), k)


hollow_cyl = pipe


def revolve(*a, **k):
    pts = []
    for r, z in _arg(a, k, 0, ("profile", "points", "pts")):
        r = max(r, 0.0)
        if pts and math.hypot(pts[-1][0] - r, pts[-1][1] - z) < 1e-9:
            continue
        pts.append((r, z))
    if len(pts) < 2:
        raise ValueError("forma: revolve profile needs at least 2 distinct points")
    if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-7:
        pts.pop()
    else:
        if pts[0][0] > 1e-7:
            pts.insert(0, (0.0, pts[0][1]))
        if pts[-1][0] > 1e-7:
            pts.append((0.0, pts[-1][1]))
    vs = [App.Vector(r * S, 0, z * S) for r, z in pts]
    face = Part.Face(Part.makePolygon(vs + [vs[0]]))
    return _place(_fix(face.revolve(_O, _Z, 360), "a revolve"), k)


def extrude2d(*a, **k):
    pts = _arg(a, k, 0, ("points", "pts"))
    z0 = _arg(a, k, 1, ("z0",), 0.0)
    z1 = _arg(a, k, 2, ("z1",), 1.0)
    lo, hi = min(z0, z1) * S, max(z0, z1) * S

    def face(poly):
        vs = [App.Vector(x * S, y * S, lo) for x, y in poly]
        return Part.Face(Part.makePolygon(vs + [vs[0]]))

    f = face(pts)
    for hole in k.get("holes") or []:
        f = f.cut(face(hole))
    sh = _fix(f.extrude(App.Vector(0, 0, hi - lo)), "an extrusion")
    # z0= is the extrusion start here, not a placement
    return _place(sh, dict((n, v) for n, v in k.items() if n != "z0"))


def _sweep_circle(path, start, tangent, r, frenet, transition):
    profile = Part.Wire(Part.Circle(start, tangent, r).toShape())
    sh = path.makePipeShell([profile], True, frenet, transition)
    if not _ok(sh):
        return None
    if sh.Volume < 0:
        sh.reverse()
    return _solid(sh)


def _capsules(pts, r, closed):
    n = len(pts)
    parts = []
    for i in range(n if closed else n - 1):
        d = pts[(i + 1) % n].sub(pts[i])
        parts.append(Part.makeCylinder(r, d.Length, pts[i], d))
    parts += [Part.makeSphere(r, p) for p in (pts if closed else pts[1:-1])]
    return _fuse_all(parts)


def tube(*a, **k):
    pts = [_vec(p) for p in _pts(_arg(a, k, 0, ("points", "pts")))]
    r = _arg(a, k, 1, ("r", "radius"), 0.08) * S
    closed = bool(k.get("closed", False))
    if len(pts) < 2:
        raise ValueError("forma: tube requires at least 2 path points")
    if len(pts) == 2:
        d = pts[1].sub(pts[0])
        return _P(Part.makeCylinder(r, d.Length, pts[0], d))
    dirs = [pts[i + 1].sub(pts[i]) for i in range(len(pts) - 1)]
    bend = max(math.degrees(dirs[i].getAngle(dirs[i + 1])) for i in range(len(dirs) - 1))
    sh = None
    try:
        if len(pts) >= 8 and bend < 30.0:
            # densely sampled smooth path (bezier()/nurbs()): sweep along one spline
            curve = Part.BSplineCurve()
            curve.interpolate(pts, PeriodicFlag=closed)
            sh = _sweep_circle(Part.Wire(curve.toShape()), pts[0], curve.tangent(curve.FirstParameter)[0], r, True, 0)
        if sh is None:
            path = Part.makePolygon(pts + ([pts[0]] if closed else []))
            sh = _sweep_circle(path, pts[0], dirs[0], r, False, 1)
    except Exception:
        sh = None
    if sh is None:
        sh = _capsules(pts, r, closed)
    return _P(_fix(sh, "a tube"))


def arc_tube(*a, **k):
    c = _vec(_arg(a, k, 0, ("center", "at"), (0, 0, 0)))
    rx = _arg(a, k, 1, ("rx", "r_x"))
    rz = _arg(a, k, 2, ("rz", "r_z"), rx)
    a0 = _arg(a, k, 3, ("start", "start_deg", "a0"), -90.0)
    a1 = _arg(a, k, 4, ("end", "end_deg", "a1"), 90.0)
    r = _arg(a, k, 5, ("r", "tube_r", "radius"), 0.08) * S
    rx, rz = rx * S, rz * S
    lo, hi = min(a0, a1), max(a0, a1)
    t = math.radians(lo)
    start = c.add(App.Vector(rx * math.cos(t), 0, rz * math.sin(t)))
    tangent = App.Vector(-rx * math.sin(t), 0, rz * math.cos(t))
    if abs(rx - rz) < 1e-9 * S:
        # circular arc: a true torus segment
        disc = Part.Face(Part.Wire(Part.Circle(start, tangent, r).toShape()))
        sh = disc.revolve(c, App.Vector(0, -1, 0), min(hi - lo, 360.0))
    else:
        if rx >= rz:
            ell, shift = Part.Ellipse(c.add(App.Vector(rx, 0, 0)), c.add(App.Vector(0, 0, rz)), c), 0.0
        else:
            ell, shift = Part.Ellipse(c.add(App.Vector(0, 0, rz)), c.add(App.Vector(-rx, 0, 0)), c), -90.0
        edge = ell.toShape(math.radians(lo + shift), math.radians(hi + shift))
        sh = _sweep_circle(Part.Wire(edge), start, tangent, r, True, 0)
        if sh is None:
            raise RuntimeError("forma: FreeCAD could not sweep the arc_tube")
    return _place(_fix(sh, "an arc_tube"), k, at=False)


def thread(*a, **k):
    """True helical thread (Forma's trapezoid profile, without its end run-out); mesh if the sweep fails."""
    r0 = _arg(a, k, 0, ("r_minor", "r_min", "r_in", "r"))
    r1 = _arg(a, k, 1, ("r_major", "r_maj", "r_out"), r0 * 1.15)
    pitch = _arg(a, k, 2, ("pitch", "p"), r0 * 0.3)
    turns = _arg(a, k, 3, ("turns", "n"), 4.0)
    try:
        if not (0 < r0 < r1 and pitch > 0 and turns > 0.25):
            raise ValueError("thread requires 0 < r_minor < r_major, pitch > 0, turns > 0.25")
        r0, r1, p = r0 * S, r1 * S, pitch * S
        h = p * turns
        root = r0 - 0.25 * (r1 - r0)  # tooth root sits inside the core so the fuse is clean
        zc = -0.5 * p                 # a crest passes angle 0 at z = pitch * (k + 0.5)
        prof = [(root, zc - 0.38 * p), (r0, zc - 0.38 * p), (r1, zc - 0.06 * p),
                (r1, zc + 0.06 * p), (r0, zc + 0.38 * p), (root, zc + 0.38 * p)]
        vs = [App.Vector(r, 0, z) for r, z in prof]
        helix = Part.makeHelix(p, h + 2 * p, r0)
        helix.translate(App.Vector(0, 0, zc))
        ridge = Part.Wire(helix).makePipeShell([Part.makePolygon(vs + [vs[0]])], True, True)
        if not _ok(ridge):
            raise RuntimeError("helical sweep failed")
        if ridge.Volume < 0:
            ridge.reverse()
        ridge = ridge.common(Part.makeCylinder(r1 * 1.01, h))
        core = Part.makeCylinder(r0, h)
        sh = _fix(core.fuse(ridge.Solids[0], 1e-5 * S), "a thread")  # fuzzy: flanks graze the core
        if sh.Volume <= core.Volume:
            raise RuntimeError("thread fuse lost the ridge")
        return _place(sh, k)
    except Exception as err:
        if k.get("_mesh") is None:
            raise
        print("FORMA note=thread kept as mesh (%s)" % err)
        return mesh(k["_mesh"])


helix = thread


def mesh(i, like=None):
    """Fallback for steps with no exact CAD equivalent: Forma's own triangles as a solid."""
    import Mesh

    verts, tris = _MESHES[i]
    m = Mesh.Mesh([[tuple(c * S for c in verts[j]) for j in t] for t in tris])
    sh = Part.Shape()
    try:
        sh.makeShapeFromMesh(m.Topology, 1e-6 * S, True)
    except TypeError:
        sh.makeShapeFromMesh(m.Topology, 1e-6 * S)
    solids = []
    for shell in sh.Shells or [Part.Shell(sh.Faces)]:
        solid = Part.Solid(shell)
        if solid.Volume < 0:
            solid.reverse()
        solids.append(solid)
    sh = solids[0] if len(solids) == 1 else Part.makeCompound(solids)
    return _P(_clean(sh), like.mat if like is not None else None)


# ---------------------------------------------------------------- booleans

def _bool(kind, a, k):
    base = a[0]
    other = _arg(a, k, 1, ("other",))
    pts = _pts(k["at"]) if k.get("at") is not None else [(0, 0, 0)]
    if not pts:
        return base
    tools = [_moved(other.s, _vec(p)) for p in pts]
    sh = getattr(base.s, kind)(tools[0] if len(tools) == 1 else tools)
    if sh.isNull() or not sh.isValid():
        raise RuntimeError("forma: FreeCAD boolean '%s' failed" % kind)
    return _P(_clean(sh), base.mat)


def add(*a, **k):
    return _bool("fuse", a, k)


def cut(*a, **k):
    return _bool("cut", a, k)


def intersect(*a, **k):
    return _bool("common", a, k)


union = add
sub = diff = cut


# ---------------------------------------------------------------- features

def _edge_faces(sh, e):
    try:
        faces = sh.ancestorsOfType(e, Part.Face)
    except Exception:
        faces = [f for f in sh.Faces if any(e.isSame(x) for x in f.Edges)]
    out = []
    for f in faces:
        if not any(f.isSame(g) for g in out):
            out.append(f)
    return out


def _dihedral(e, faces):
    p = e.valueAt(0.5 * (e.FirstParameter + e.LastParameter))
    n = [f.normalAt(*f.Surface.parameter(p)) for f in faces]
    return math.degrees(n[0].getAngle(n[1]))


def _select_edges(sh, sel):
    s = str(sel).strip().lower()
    min_deg = 35.0
    if s.startswith("sharp:"):
        s, min_deg = "sharp", float(s[6:])
    elif s.startswith("dihedral>"):
        s, min_deg = "sharp", float(s[9:])
    kinds = {
        "all": "all", "*": "all", "vertical": "vertical", "vert": "vertical",
        "horizontal": "horizontal", "horiz": "horizontal",
        "top_rim": "top", "top": "top", "top_edges": "top",
        "bottom_rim": "bottom", "bottom": "bottom", "bot_rim": "bottom",
        "outer_rim": "rims", "rim": "rims", "rims": "rims", "top_and_bottom": "rims",
        "sharp": "sharp",
    }
    if s not in kinds:
        raise ValueError("forma: edge selector '%s' has no FreeCAD equivalent" % sel)
    kind = kinds[s]
    bb = _bb(sh)
    eps = 1e-3 * S
    out = []
    for e in sh.Edges:
        faces = _edge_faces(sh, e)
        if len(faces) != 2:
            continue  # seam of a round face
        try:
            angle = _dihedral(e, faces)
        except Exception:
            continue
        if angle < 1.0:
            continue  # tangent-continuous: nothing to bevel
        eb = e.BoundBox
        top = abs(eb.ZMin - bb.ZMax) < eps and abs(eb.ZMax - bb.ZMax) < eps
        bottom = abs(eb.ZMin - bb.ZMin) < eps and abs(eb.ZMax - bb.ZMin) < eps
        if (kind == "all"
                or (kind == "vertical" and eb.ZLength > 0.7 * e.Length)
                or (kind == "horizontal" and eb.ZLength < 0.2 * e.Length)
                or (kind == "top" and top)
                or (kind == "bottom" and bottom)
                or (kind == "rims" and (top or bottom))
                or (kind == "sharp" and angle >= min_deg)):
            out.append(e)
    return out


def bevel(*a, **k):
    """segs=1 is a chamfer, segs>=2 a true round fillet of radius w."""
    base = a[0]
    sel = _arg(a, k, 1, ("edges",))
    w = _arg(a, k, 2, ("w", "width", "r", "radius"))
    segs = int(_arg(a, k, 3, ("segs", "segments"), 1))
    if w <= 1e-7:
        return base
    edges = _select_edges(base.s, sel)
    if not edges:
        raise ValueError("forma: bevel: edge selector matched 0 edges")
    try:
        sh = base.s.makeFillet(w * S, edges) if segs >= 2 else base.s.makeChamfer(w * S, edges)
    except Exception as err:
        raise RuntimeError("forma: bevel(%s, %g) failed on %d edges, try a smaller width (%s)" % (sel, w, len(edges), err))
    return _P(_fix(sh, "a bevel"), base.mat)


def _scaled_inner(sh, t, open_top):
    """Forma's own shell rule: the solid shrunk about its bounding box by the wall thickness."""
    bb = _bb(sh)
    sx = max(bb.XLength - 2 * t, 1e-4 * S) / max(bb.XLength, 1e-6 * S)
    sy = max(bb.YLength - 2 * t, 1e-4 * S) / max(bb.YLength, 1e-6 * S)
    cx, cy, cz = 0.5 * (bb.XMin + bb.XMax), 0.5 * (bb.YMin + bb.YMax), 0.5 * (bb.ZMin + bb.ZMax)
    if open_top:
        floor = bb.ZMin + t
        kz = (bb.ZMax + max(t, 0.1 * S) - floor) / max(bb.ZLength, 1e-6 * S)
        dz = floor - bb.ZMin * kz
    else:
        kz = max(bb.ZLength - 2 * t, 1e-4 * S) / max(bb.ZLength, 1e-6 * S)
        dz = cz * (1 - kz)
    m = App.Matrix(sx, 0, 0, cx * (1 - sx), 0, sy, 0, cy * (1 - sy), 0, 0, kz, dz, 0, 0, 0, 1)
    return sh.transformGeometry(m)


def shell(*a, **k):
    """Uniform wall thickness t (a real CAD offset); falls back to Forma's scaled cavity."""
    base = a[0]
    t = _arg(a, k, 1, ("t", "thickness", "wall")) * S
    open_top = bool(_arg(a, k, 2, ("open_top",), True))
    sh = base.s
    if t <= 1e-6 * S:
        raise ValueError("forma: shell thickness must be positive")
    bb = _bb(sh)
    if 2 * t >= min(bb.XLength, bb.YLength):
        raise ValueError("forma: shell thickness exceeds part dimensions")
    eps = 1e-3 * S
    vol = sh.Volume

    def good(r):
        return _ok(r) and 0 < abs(r.Volume) < vol * (1 - 1e-9)

    out = None
    if open_top:
        tops = [f for f in sh.Faces
                if abs(f.BoundBox.ZMin - bb.ZMax) < eps and abs(f.BoundBox.ZMax - bb.ZMax) < eps]
        for join in ((2, 0) if tops else ()):
            try:
                r = sh.makeThickness(tops, -t, 1e-3, False, False, 0, join)
                if good(r):
                    out = r
                    break
            except Exception:
                pass
    else:
        for join in (2, 0):
            try:
                inner = sh.makeOffsetShape(-t, 1e-3, False, False, 0, join)
                r = sh.cut(Part.Solid(inner.Shells[0]) if inner.Shells else inner)
                if good(r):
                    out = r
                    break
            except Exception:
                pass
    if out is None:
        out = sh.cut(_scaled_inner(sh, t, open_top))
    return _P(_clean(_fix(out, "a shell")), base.mat)


def mirror(*a, **k):
    base = a[0]
    axis = str(_arg(a, k, 1, ("axis",)))[:1].lower()
    normals = {"x": _X, "y": _Y, "z": _Z}
    if axis not in normals:
        raise ValueError("forma: invalid mirror axis '%s'" % axis)
    m = base.s.mirror(_O, normals[axis])
    if bool(_arg(a, k, 2, ("union",), True)):
        m = _clean(base.s.fuse(m))
    return _P(m, base.mat)


def _repeat(base, copies, union):
    return _P(_fuse_all(copies) if union else Part.makeCompound(copies), base.mat)


def pattern_linear(*a, **k):
    base = a[0]
    n = int(_arg(a, k, 1, ("count", "n")))
    step = _vec(_arg(a, k, 2, ("step",)))
    if n < 1:
        raise ValueError("forma: array count must be >= 1")
    copies = [_moved(base.s, App.Vector(step.x * i, step.y * i, step.z * i)) for i in range(n)]
    return _repeat(base, copies, bool(_arg(a, k, 3, ("union",), True)))


def pattern_radial(*a, **k):
    base = a[0]
    n = int(_arg(a, k, 1, ("count", "n")))
    if n < 1:
        raise ValueError("forma: radial array count must be >= 1")
    # second positional is the radius unless it is a bool, which is the union flag
    rest = list(a[2:])
    pos_r = rest.pop(0) if rest and not isinstance(rest[0], bool) else None
    pos_u = rest[0] if rest else None
    radius = k.get("r", k.get("radius", pos_r if pos_r is not None else 0.0)) * S
    union = bool(k.get("union", pos_u if pos_u is not None else True))
    axis = str(k.get("axis", "z"))[:1].lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("forma: invalid radial array axis '%s'" % axis)
    sh = base.s
    if abs(radius) > 1e-9:
        sh = _moved(sh, App.Vector(0, radius, 0) if axis == "x" else App.Vector(radius, 0, 0))
    copies = []
    for i in range(n):
        ang = 360.0 * i / n
        copies.append(_rotated(sh, ang if axis == "x" else 0, ang if axis == "y" else 0, ang if axis == "z" else 0))
    return _repeat(base, copies, union)


array = pattern_linear
radial = pattern_radial


# ---------------------------------------------------------------- transforms

def move(*a, **k):
    v = a[1] if len(a) == 2 else (list(a[1:4]) + [0, 0, 0])[:3]
    return _P(_moved(a[0].s, _vec(v)), a[0].mat)


def rot(*a, **k):
    r = (list(a[1:4]) + [0, 0, 0])[:3]
    return _P(_rotated(a[0].s, r[0], r[1], r[2]), a[0].mat)


def scale(*a, **k):
    sx = _arg(a, k, 1, ("sx",))
    sy = _arg(a, k, 2, ("sy",), sx)
    sz = _arg(a, k, 3, ("sz",), sy)
    if sx == sy == sz and sx > 0:
        sh = a[0].s.copy()
        sh.scale(sx)
    else:
        sh = a[0].s.transformGeometry(App.Matrix(sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, 0, 0, 0, 1))
        if sh.Solids and sh.Volume < 0:
            sh.reverse()
    return _P(sh, a[0].mat)


def align_z0(*a, **k):
    z = a[1] if len(a) > 1 else 0.0
    return _P(_moved(a[0].s, App.Vector(0, 0, z * S - _bb(a[0].s).ZMin)), a[0].mat)


def align(*a, **k):
    axis = str(_arg(a, k, 1, ("axis",)))[:1].lower()
    mode = str(_arg(a, k, 2, ("mode",), "min")).lower()
    val = _arg(a, k, 3, ("val", "to"), 0.0) * S
    bb = _bb(a[0].s)
    if axis not in ("x", "y", "z"):
        raise ValueError("forma: invalid align axis '%s'" % axis)
    lo, hi = {"x": (bb.XMin, bb.XMax), "y": (bb.YMin, bb.YMax), "z": (bb.ZMin, bb.ZMax)}[axis]
    if mode in ("min", "bottom", "left", "front", "lo"):
        cur = lo
    elif mode in ("max", "top", "right", "back", "hi"):
        cur = hi
    elif mode in ("center", "mid", "middle"):
        cur = 0.5 * (lo + hi)
    else:
        raise ValueError("forma: invalid align mode '%s'" % mode)
    d = val - cur
    v = App.Vector(d if axis == "x" else 0, d if axis == "y" else 0, d if axis == "z" else 0)
    return _P(_moved(a[0].s, v), a[0].mat)


def on(*a, **k):
    base = _arg(a, k, 1, ("base",))
    gap = _arg(a, k, 2, ("gap",), 0.0) * S
    dz = _bb(base.s).ZMax + gap - _bb(a[0].s).ZMin
    return _P(_moved(a[0].s, App.Vector(0, 0, dz)), a[0].mat)


translate = move
rotate = rot
place_on = on


# ---------------------------------------------------------------- materials

def mat(*a, **k):
    if "faces" in k or "tag" in k:
        return a[0]  # per-face materials are not carried into FreeCAD
    name = _arg(a, k, 1, ("name",), "mat")
    col = _arg(a, k, 2, ("color",), (0.78, 0.80, 0.84))
    return _P(a[0].s, (str(name), tuple(float(c) for c in col[:3])))


def color(*a, **k):
    col = a[1] if len(a) == 2 else a[1:4]
    return _P(a[0].s, ("rgb", tuple(float(c) for c in col[:3])))


material = mat


# ---------------------------------------------------------------- document

def part(name, p, show=True):
    obj = _DOC.addObject("Part::Feature", name)
    obj.Label = name
    obj.Shape = p.s
    _PARTS.append((name, obj, show))
    if App.GuiUp:
        try:
            if p.mat:
                obj.ViewObject.ShapeColor = p.mat[1]
            obj.ViewObject.Visibility = bool(show)
        except Exception:
            pass
    return obj


def finish():
    _DOC.recompute()
    for name, obj, show in _PARTS:
        sh = obj.Shape
        bb = _bb(sh)
        kinds = {}
        for f in sh.Faces:
            n = type(f.Surface).__name__
            kinds[n] = kinds.get(n, 0) + 1
        print("FORMA part=%s type=%s valid=%s vol=%.4f size=[%.3f,%.3f,%.3f] faces=%d (%s)" % (
            name, sh.ShapeType, sh.isValid(), sh.Volume / S ** 3,
            bb.XLength / S, bb.YLength / S, bb.ZLength / S, len(sh.Faces),
            " ".join("%s:%d" % kv for kv in sorted(kinds.items()))))
    out = os.environ.get("FORMA_FREECAD_OUT")
    if out and _PARTS:
        ext = os.path.splitext(out)[1].lower()
        last = [o for _, o, show in _PARTS if show][-1].Shape
        if ext == ".fcstd":
            _DOC.saveAs(out)
        elif ext in (".step", ".stp"):
            last.exportStep(out)
        elif ext in (".iges", ".igs"):
            last.exportIges(out)
        elif ext in (".brep", ".brp"):
            last.exportBrep(out)
        else:
            raise ValueError("forma: unsupported FreeCAD output '%s'" % out)
        print("FORMA saved=%s" % out)
    if App.GuiUp:
        try:
            import FreeCADGui as Gui
            Gui.activeDocument().activeView().viewIsometric()
            Gui.SendMsgToActiveView("ViewFit")
        except Exception:
            pass
    print("FORMA done")
