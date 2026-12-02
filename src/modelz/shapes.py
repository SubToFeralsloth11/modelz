"""Shape constructors. Every constructor: name first, returns a Part centered at origin
(or at `at=(x, y, z)` if given), with material `mat`."""
from __future__ import annotations

import os

import manifold3d as mf
import numpy as np

from .core import ModelzError, Part, scene, vec3

# ---------------------------------------------------------------- settings & low-level helpers


def quality(segments: int = 48):
    """Default number of segments for round shapes (cylinders, spheres, revolves). Higher = smoother."""
    scene().settings["segments"] = int(segments)


def _seg(segments):
    return int(segments or scene().settings.get("segments", 48))


_AXIS_M = {  # rotation taking local +Z to the requested axis (columns = images of local x, y, z)
    "z": np.eye(3),
    "y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
    "x": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
}


def _xf(m: mf.Manifold, R: np.ndarray, t=(0, 0, 0)) -> mf.Manifold:
    M = np.zeros((3, 4))
    M[:, :3] = R
    M[:, 3] = t
    return m.transform(M)


def _axis(m, axis):
    axis = str(axis).lower().lstrip("+")
    if axis not in _AXIS_M:
        raise ModelzError(f"axis must be 'x', 'y' or 'z', got '{axis}'.")
    return _xf(m, _AXIS_M[axis])


def _finish(name, m: mf.Manifold, at, mat, center=True) -> Part:
    if m.status() != mf.Error.NoError:
        raise ModelzError(f"Building '{name}' failed: {m.status()}. Check the profile/points are valid "
                          f"(no self-intersections, enough points).")
    p = Part(name, m, mat=mat)
    if p.empty:
        raise ModelzError(f"'{name}' came out empty. Check sizes are positive and the profile encloses an area.")
    if center:
        p.move(*(-p.center))
    if at is not None:
        p.move(*vec3(at))
    return p


def to_manifold(V, F):
    """Return a Manifold for a closed mesh, or None if it isn't watertight."""
    V = np.ascontiguousarray(np.asarray(V, np.float32)[:, :3])
    F = np.ascontiguousarray(np.asarray(F, np.uint32).reshape(-1, 3))
    mesh = mf.Mesh(vert_properties=V, tri_verts=F)
    m = mf.Manifold(mesh)
    if m.status() == mf.Error.NoError and not m.is_empty():
        return m
    try:
        mesh.merge()
        m = mf.Manifold(mesh)
        if m.status() == mf.Error.NoError and not m.is_empty():
            return m
    except Exception:
        pass
    return None


def _signed_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


def _solid(name, V, F, at, mat, center=False) -> Part:
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if _signed_volume(V, F) < 0:
        F = F[:, ::-1]
    m = to_manifold(V, F)
    if m is None:
        raise ModelzError(f"'{name}' isn't a closed solid (self-intersecting or degenerate input). "
                          f"Simplify the profile/path or avoid sharp self-overlaps.")
    return _finish(name, m, at, mat, center=center)


def _cs(contours) -> mf.CrossSection:
    cs = [np.asarray(c, float)[:, :2] for c in contours]
    for c in cs:
        if len(c) < 3:
            raise ModelzError("A 2D profile needs at least 3 points.")
    return mf.CrossSection(cs, mf.FillRule.EvenOdd)


def _polys(profile, holes=()):
    """Accept one polygon [(u,v),...] or a list of polygons; returns list of arrays."""
    first = profile[0]
    if np.ndim(first) == 1 and len(first) == 2 and np.isscalar(first[0]):
        polys = [np.asarray(profile, float)]
    else:
        polys = [np.asarray(p, float) for p in profile]
    return polys + [np.asarray(h, float) for h in holes]


# ---------------------------------------------------------------- 2D profile helpers


def rect2d(w, h, r=0.0, center=(0, 0), segments=8):
    """Rectangle w x h (optionally rounded corners radius r) as 2D points, CCW."""
    cx, cy = center
    if r <= 0:
        return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    r = min(r, w / 2 - 1e-9, h / 2 - 1e-9)
    pts = []
    for (sx, sy, a0) in ((1, -1, -90), (1, 1, 0), (-1, 1, 90), (-1, -1, 180)):
        ox, oy = cx + sx * (w / 2 - r), cy + sy * (h / 2 - r)
        for a in np.linspace(a0, a0 + 90, segments + 1):
            pts.append((ox + r * np.cos(np.radians(a)), oy + r * np.sin(np.radians(a))))
    return pts


def circle2d(r, segments=None, center=(0, 0)):
    """Circle as 2D points, CCW."""
    n = _seg(segments)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(center[0] + r * np.cos(a), center[1] + r * np.sin(a)) for a in t]


def ellipse2d(rx, ry, segments=None, center=(0, 0)):
    n = _seg(segments)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(center[0] + rx * np.cos(a), center[1] + ry * np.sin(a)) for a in t]


def ngon2d(r, n, center=(0, 0), rot=90.0):
    """Regular polygon with n sides (first vertex at angle rot degrees)."""
    t = np.radians(rot) + np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(center[0] + r * np.cos(a), center[1] + r * np.sin(a)) for a in t]


def star2d(r_out, r_in, points=5, center=(0, 0)):
    t = np.pi / 2 + np.linspace(0, 2 * np.pi, points * 2, endpoint=False)
    rr = np.where(np.arange(points * 2) % 2 == 0, r_out, r_in)
    return [(center[0] + r * np.cos(a), center[1] + r * np.sin(a)) for r, a in zip(rr, t)]


def arc2d(r, start_deg, end_deg, segments=None, center=(0, 0)):
    """Points along an arc (open polyline), use inside bigger profiles."""
    n = max(2, int(_seg(segments) * abs(end_deg - start_deg) / 360) + 1)
    t = np.radians(np.linspace(start_deg, end_deg, n))
    return [(center[0] + r * np.cos(a), center[1] + r * np.sin(a)) for a in t]


def bezier(points, n=32):
    """Bezier curve through control points (2D or 3D). Returns n points."""
    P = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    from math import comb
    k = len(P) - 1
    out = sum(comb(k, i) * (t ** i) * ((1 - t) ** (k - i)) * P[i] for i in range(k + 1))
    return [tuple(p) for p in out]


def spline(points, n=None, closed=False):
    """Smooth Catmull-Rom curve passing through every point (2D or 3D). n = total output points."""
    P = np.asarray(points, float)
    m = len(P)
    if m < 3:
        return [tuple(p) for p in P]
    n = n or m * 8
    if closed:
        ext = np.vstack([P[-1:], P, P[:2]])
        segs = m
    else:
        ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        segs = m - 1
    out = []
    per = max(2, n // segs)
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for t in np.linspace(0, 1, per, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(P[-1])
    return [tuple(p) for p in out]


def offset2d(profile, d, round=True):
    """Grow (d>0) or shrink (d<0) a 2D profile. Returns list of polygons."""
    cs = _cs(_polys(profile)).offset(d, mf.JoinType.Round if round else mf.JoinType.Miter)
    return [np.asarray(p).tolist() for p in cs.to_polygons()]


# ---------------------------------------------------------------- primitives


def box(name, size=(1, 1, 1), bevel=0.0, at=None, mat="default", bevel_segments=4):
    """Box with exact size (x, y, z) meters. bevel = rounded edge radius."""
    s = vec3(size)
    if np.any(s <= 0):
        raise ModelzError(f"box '{name}': all sizes must be > 0, got {tuple(s)}.")
    if bevel > 0:
        b = min(bevel, s.min() / 2 - 1e-6)
        sp = mf.Manifold.sphere(b, max(8, bevel_segments * 4))
        h = s / 2 - b
        corners = [sp.translate((x * h[0], y * h[1], z * h[2])) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        m = mf.Manifold.batch_hull(corners)
    else:
        m = mf.Manifold.cube(tuple(s), True)
    return _finish(name, m, at, mat)


def cylinder(name, r=0.5, h=1.0, r2=None, axis="y", segments=None, bevel=0.0, at=None, mat="default"):
    """Cylinder of radius r and length h along axis. r2 = top radius (cone/frustum). bevel rounds rims."""
    n = _seg(segments)
    if bevel > 0:
        if r2 is not None and r2 != r:
            raise ModelzError("bevel only works on straight cylinders; for cones use revolve() with a custom profile.")
        b = min(bevel, r - 1e-6, h / 2 - 1e-6)
        prof = [(0, -h / 2)] + arc2d(b, -90, 0, n, (r - b, -h / 2 + b)) + arc2d(b, 0, 90, n, (r - b, h / 2 - b)) + [(0, h / 2)]
        return revolve(name, prof, segments=n, axis=axis, at=at, mat=mat)
    m = mf.Manifold.cylinder(h, r, r if r2 is None else r2, n, True)
    return _finish(name, _axis(m, axis), at, mat)


def cone(name, r=0.5, h=1.0, r2=0.0, axis="y", segments=None, at=None, mat="default"):
    """Cone (r2=0) or frustum, base radius r at the low end of axis."""
    return cylinder(name, r, h, r2=max(r2, 0.0), axis=axis, segments=segments, at=at, mat=mat)


def sphere(name, r=0.5, size=None, segments=None, at=None, mat="default"):
    """Sphere of radius r, or an ellipsoid if size=(x, y, z) is given."""
    m = mf.Manifold.sphere(r if size is None else 0.5, _seg(segments))
    if size is not None:
        m = m.scale(tuple(vec3(size)))
    return _finish(name, m, at, mat)


def hemisphere(name, r=0.5, segments=None, at=None, mat="default"):
    """Dome: half sphere with flat side down."""
    m = mf.Manifold.sphere(r, _seg(segments)).trim_by_plane((0, 0, 1), 0)
    return _finish(name, _axis(m, "y"), at, mat)


def torus(name, R=0.5, r=0.1, axis="y", segments=None, ring_segments=None, at=None, mat="default"):
    """Donut: ring radius R, tube radius r, ring lies flat around axis."""
    prof = circle2d(r, ring_segments or max(12, _seg(segments) // 2), center=(R, 0))
    return revolve(name, prof, segments=segments, axis=axis, at=at, mat=mat)


def capsule(name, r=0.1, h=0.5, axis="y", segments=None, at=None, mat="default"):
    """Pill shape, total length h along axis."""
    n = _seg(segments)
    half = max(h / 2 - r, 0)
    s = mf.Manifold.sphere(r, n)
    m = mf.Manifold.batch_hull([s.translate((0, 0, -half)), s.translate((0, 0, half))])
    return _finish(name, _axis(m, axis), at, mat)


def tube(name, r=0.5, h=1.0, thickness=0.05, axis="y", segments=None, at=None, mat="default"):
    """Hollow pipe: outer radius r, wall thickness, length h."""
    ri = r - thickness
    if ri <= 0:
        raise ModelzError(f"tube '{name}': thickness {thickness} must be smaller than r {r}.")
    prof = [(ri, -h / 2), (r, -h / 2), (r, h / 2), (ri, h / 2)]
    return revolve(name, prof, segments=segments, axis=axis, at=at, mat=mat)


def wedge(name, size=(1, 1, 1), at=None, mat="default"):
    """Ramp: full height at the back (-z), zero height at the front (+z)."""
    x, y, z = vec3(size)
    return extrude(name, [(-z / 2, 0), (z / 2, 0), (-z / 2, y)], depth=x, plane="zy", at=at, mat=mat, center=True)


def stairs(name, steps=10, size=(1.0, 2.5, 3.0), at=None, mat="default"):
    """Solid staircase rising toward the back (-z): size = (width x, total rise y, total run z)."""
    w, H, D = vec3(size)
    rise, run = H / steps, D / steps
    pts = [(D / 2, 0)]
    for i in range(steps):
        z = D / 2 - i * run
        pts += [(z, (i + 1) * rise), (z - run, (i + 1) * rise)]
    pts.append((-D / 2, 0))
    return extrude(name, pts, depth=w, plane="zy", at=at, mat=mat, center=True)


# ---------------------------------------------------------------- profile shapes

_PLANES = {  # columns map local (u, v, extrude-dir) to world
    "xy": np.eye(3), "front": np.eye(3),
    "xz": np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float), "floor": np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float),
    "zy": np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], float), "side": np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], float),
}


def extrude(name, profile, depth=0.1, plane="xy", holes=(), twist=0.0, scale_top=1.0, divisions=0,
            center=False, at=None, mat="default"):
    """Extrude a 2D profile into a solid.
    plane='xy': profile is (x, y), extrudes toward +z (front-facing shapes, text, signs).
    plane='xz': profile is (x, z) floor plan, extrudes UP +y (walls, floors, rooms).
    plane='zy': profile is (z, y) side view, extrudes toward +x.
    holes = list of polygons to cut out. center=True centers the result; default keeps the profile
    coordinates and starts the extrusion at 0."""
    if plane not in _PLANES:
        raise ModelzError(f"plane must be one of xy, xz, zy (got '{plane}').")
    cs = _cs(_polys(profile, holes))
    st = scale_top if np.ndim(scale_top) else (scale_top, scale_top)
    m = mf.Manifold.extrude(cs, depth, divisions, twist, tuple(st))
    m = _xf(m, _PLANES[plane])
    return _finish(name, m, at, mat, center=center)


def revolve(name, profile, segments=None, degrees=360.0, axis="y", at=None, mat="default", center=False):
    """Spin a 2D profile [(radius, height), ...] around the axis (lathe): vases, bottles, wheels, columns.
    Radius must be >= 0. Height maps to the axis. Keeps profile heights unless center=True."""
    pts = [(max(float(u), 0.0), float(v)) for u, v in profile]
    m = mf.Manifold.revolve(_cs([pts]), _seg(segments), degrees)
    m = _axis(m, axis)
    return _finish(name, m, at, mat, center=center)


def _resample(poly, n):
    P = np.asarray(poly, float)
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(P.shape[1])], 1)


def _ccw(P):
    P = np.asarray(P, float)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if area > 0 else P[::-1]


def _rings_mesh(rings, profile2d, closed=False):
    """rings: (K, N, 3). Builds side walls plus end caps (triangulated from profile2d)."""
    K, N, _ = rings.shape
    V = rings.reshape(-1, 3)
    i = np.arange(N)
    j = (i + 1) % N
    F = []
    kmax = K if closed else K - 1
    for k in range(kmax):
        k2 = (k + 1) % K
        a, b, c, d = k * N + i, k * N + j, k2 * N + j, k2 * N + i
        F.append(np.stack([a, b, c], 1))
        F.append(np.stack([a, c, d], 1))
    if not closed:
        tri = np.asarray(mf.triangulate([np.asarray(profile2d, float)]), np.int64)
        F.append(tri[:, ::-1])
        F.append(tri + (K - 1) * N)
    return V, np.vstack(F)


def sweep(name, profile, path, twist=0.0, scale=(1.0, 1.0), closed=False, at=None, mat="default"):
    """Sweep a 2D profile along a 3D path (list of points): pipes, rails, cables, handles, frames.
    Use spline(points) or bezier(points) for smooth paths. closed=True joins the ends into a loop."""
    P = np.asarray(path, float)
    if len(P) < 2:
        raise ModelzError("sweep path needs at least 2 points.")
    prof = _ccw(profile)
    if closed and np.allclose(P[0], P[-1]):
        P = P[:-1]
    n = len(P)
    T = np.zeros_like(P)
    if closed:
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    else:
        T[1:-1] = P[2:] - P[:-2]
        T[0], T[-1] = P[1] - P[0], P[-1] - P[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-15
    ref = np.array([0, 1, 0.0]) if abs(T[0][1]) < 0.9 else np.array([1, 0, 0.0])
    Nn = np.zeros_like(P)
    Nn[0] = np.cross(T[0], np.cross(ref, T[0]))
    Nn[0] /= np.linalg.norm(Nn[0])
    for k in range(1, n):
        v = Nn[k - 1] - np.dot(Nn[k - 1], T[k]) * T[k]
        nv = np.linalg.norm(v)
        Nn[k] = v / nv if nv > 1e-12 else Nn[k - 1]
    B = np.cross(T, Nn)
    tw = np.radians(np.linspace(0, twist, n))
    if closed:  # remove frame mismatch at the seam
        v = Nn[-1] - np.dot(Nn[-1], T[0]) * T[0]
        ang = np.arctan2(np.dot(np.cross(v, Nn[0]), T[0]), np.dot(v, Nn[0]))
        tw = tw + np.linspace(0, ang, n, endpoint=False)
    sc = np.linspace(scale[0], scale[1], n)
    rings = np.empty((n, len(prof), 3))
    for k in range(n):
        c, s = np.cos(tw[k]), np.sin(tw[k])
        u = (prof[:, 0] * c - prof[:, 1] * s) * sc[k]
        v = (prof[:, 0] * s + prof[:, 1] * c) * sc[k]
        rings[k] = P[k] + u[:, None] * Nn[k] + v[:, None] * B[k]
    V, F = _rings_mesh(rings, prof, closed=closed)
    return _solid(name, V, F, at, mat)


def loft(name, sections, points=64, at=None, mat="default"):
    """Blend between 2D cross-sections stacked up the Y axis: [(y, profile_xz), ...].
    Great for organic hulls, bottles, boats, tree trunks, car bodies. Profiles can differ in shape
    and point count; each is resampled to `points` points."""
    secs = sorted(sections, key=lambda s: s[0])
    if len(secs) < 2:
        raise ModelzError("loft needs at least 2 sections [(y, profile), ...].")
    rings, first = [], None
    for y, prof in secs:
        P = _resample(_ccw(prof), points)
        c = P.mean(0)
        start = np.argmin(np.abs(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])))
        P = np.roll(P, -start, 0)
        if first is None:
            first = P
        rings.append(np.stack([P[:, 0], np.full(points, float(y)), P[:, 1]], 1))
    rings = np.asarray(rings)
    K, N, _ = rings.shape
    V = rings.reshape(-1, 3)
    i = np.arange(N)
    j = (i + 1) % N
    F = []
    for k in range(K - 1):
        a, b, c, d = k * N + i, k * N + j, (k + 1) * N + j, (k + 1) * N + i
        F += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    for k, flip in ((0, True), (K - 1, False)):
        prof2 = rings[k][:, [0, 2]]
        tri = np.asarray(mf.triangulate([prof2]), np.int64) + k * N
        F.append(tri[:, ::-1] if flip else tri)
    return _solid(name, V, np.vstack(F), at, mat)


def heightmap(name, heights, size=(10.0, 10.0), res=128, thickness=0.2, at=None, mat="default"):
    """Terrain: heights = function f(x, z) -> y (numpy arrays) or a 2D array. size = (x, z) meters,
    centered on origin. Solid with a flat bottom `thickness` below the lowest point."""
    sx, sz = size
    if callable(heights):
        xs = np.linspace(-sx / 2, sx / 2, res)
        zs = np.linspace(-sz / 2, sz / 2, res)
        X, Z = np.meshgrid(xs, zs, indexing="xy")
        H = np.asarray(heights(X, Z), float) * np.ones_like(X)
    else:
        H = np.asarray(heights, float)
        Z_, X_ = H.shape
        X, Z = np.meshgrid(np.linspace(-sx / 2, sx / 2, X_), np.linspace(-sz / 2, sz / 2, Z_), indexing="xy")
    R, C = H.shape
    bottom = H.min() - thickness
    top = np.stack([X, H, Z], -1).reshape(-1, 3)
    bot = np.stack([X, np.full_like(H, bottom), Z], -1).reshape(-1, 3)
    V = np.vstack([top, bot])
    off = R * C
    idx = np.arange(off).reshape(R, C)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = [np.stack([a, c, b], 1), np.stack([a, d, c], 1), np.stack([a, b, c], 1) + off, np.stack([a, c, d], 1) + off]
    ring = np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]])
    r2 = np.roll(ring, -1)
    F += [np.stack([ring, r2, r2 + off], 1), np.stack([ring, r2 + off, ring + off], 1)]
    return _solid(name, V, np.vstack(F), at, mat)


def text(name, s, height=0.1, depth=0.02, font=None, plane="xy", at=None, mat="default"):
    """3D text. height = cap height in meters, depth = extrusion. plane='xy' reads from the front (+z).
    font = path to a .ttf/.otf (default: system bold sans)."""
    from PIL import Image, ImageDraw, ImageFont
    from skimage import measure
    px = 256
    cands = [font] if font else ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                                 "/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf",
                                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
    f = None
    for c in cands:
        if c and os.path.exists(c):
            f = ImageFont.truetype(c, px)
            break
    f = f or ImageFont.load_default(px)
    l, t, r, b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), s, font=f)
    img = Image.new("L", (r - l + 40, b - t + 40), 0)
    ImageDraw.Draw(img).text((20 - l, 20 - t), s, font=f, fill=255)
    a = np.asarray(img, float) / 255
    cont = [measure.approximate_polygon(c, 0.4) for c in measure.find_contours(a, 0.5)]
    cont = [np.stack([c[:, 1], -c[:, 0]], 1) for c in cont if len(c) >= 4]
    if not cont:
        raise ModelzError(f"text '{name}': nothing to draw for {s!r}.")
    allp = np.vstack(cont)
    k = height / (allp[:, 1].max() - allp[:, 1].min())
    cont = [c * k for c in cont]
    return extrude(name, cont, depth=depth, plane=plane, center=True, at=at, mat=mat)


def mesh(name, vertices, faces, at=None, mat="default"):
    """Part from raw vertices (Nx3) and triangles (Mx3). Closed meshes become solids; open ones stay meshes."""
    V, F = np.asarray(vertices, float), np.asarray(faces, np.int64)
    m = to_manifold(V, F) if len(F) else None
    if m is not None:
        return _finish(name, m, at, mat, center=False)
    p = Part(name, None, mat=mat)
    p.set_mesh(V, F)
    p.notes.append("open mesh (not solid)")
    if at is not None:
        p.move(*(vec3(at) - p.center))
    return p


def load(name, path, scale=1.0, at=None, mat="default"):
    """Import a model file (glb/gltf/obj/stl/ply/off/3mf) as one part. scale converts units (cm -> 0.01)."""
    import trimesh
    if not os.path.exists(path):
        raise ModelzError(f"load: file not found: {os.path.abspath(path)}")
    t = trimesh.load(path, force="mesh")
    t.merge_vertices()
    p = mesh(name, np.asarray(t.vertices) * scale, np.asarray(t.faces), mat=mat)
    if at is not None:
        p.move(*(vec3(at) - p.center))
    return p
