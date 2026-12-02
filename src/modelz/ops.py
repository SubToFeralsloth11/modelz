"""Operations on parts: booleans, copies, patterns, deformers, refinement, queries."""
from __future__ import annotations

import builtins
import fnmatch

import manifold3d as mf
import numpy as np

from .core import Group, ModelzError, Part, _resolve, scene, vec3
from .shapes import _finish, to_manifold


def parts_of(*items) -> list[Part]:
    """Flatten names / glob patterns / groups / lists into a list of Parts."""
    out: list[Part] = []
    for it in items:
        if isinstance(it, (list, tuple, Group)):
            out += parts_of(*it)
        elif isinstance(it, Part):
            out.append(it)
        elif isinstance(it, str) and it in scene().groups:
            out += scene().groups[it].parts
        elif isinstance(it, str) and any(c in it for c in "*?["):
            names = [n for n in scene().parts if fnmatch.fnmatch(n, it)]
            if not names:
                raise ModelzError(f"No parts match '{it}'.")
            out += [scene().parts[n] for n in names]
        else:
            out.append(scene().get(it))
    return list({id(p): p for p in out}.values())


def _target(x) -> Part:
    p = _resolve(x)
    if not isinstance(p, Part):
        raise ModelzError(f"'{getattr(p, 'name', x)}' is a group; this operation needs a single part. "
                          f"Use join() first to merge parts.")
    return p


# ---------------------------------------------------------------- booleans


def cut(target, *tools, keep=False):
    """Subtract tools from target (holes, windows, doors, grooves). Tools are deleted unless keep=True."""
    t = _target(target)
    ts = parts_of(*tools)
    if not ts:
        raise ModelzError("cut() needs at least one tool part.")
    before = t.volume
    t.manifold = t.manifold - mf.Manifold.batch_boolean([p.manifold for p in ts], mf.OpType.Add)
    if not keep:
        for p in ts:
            p.delete()
    if t.empty:
        scene().warnings.append(f"cut({t.name}) removed EVERYTHING: the tools fully covered it.")
    elif abs(t.volume - before) < 1e-12:
        scene().warnings.append(f"cut({t.name}, {', '.join(p.name for p in ts)}) removed nothing: tools don't overlap it.")
    return t


def join(target, *others, keep=False):
    """Merge others into target (one solid). Others are deleted unless keep=True."""
    t = _target(target)
    os_ = [p for p in parts_of(*others) if p is not t]
    t.manifold = mf.Manifold.batch_boolean([t.manifold] + [p.manifold for p in os_], mf.OpType.Add)
    if not keep:
        for p in os_:
            p.delete()
    return t


def intersect(target, *others, keep=False):
    """Keep only the volume shared by target and others."""
    t = _target(target)
    os_ = parts_of(*others)
    t.manifold = mf.Manifold.batch_boolean([t.manifold] + [p.manifold for p in os_], mf.OpType.Intersect)
    if not keep:
        for p in os_:
            p.delete()
    if t.empty:
        scene().warnings.append(f"intersect({t.name}) is EMPTY: the parts don't overlap.")
    return t


def hull(name, *items, mat=None, keep=True):
    """Convex hull around parts and/or points: hull('blob', 'a', 'b', (0, 1, 0)). Sources kept by default."""
    ms, pts = [], []
    srcs = []
    for it in items:
        if isinstance(it, (tuple, list, np.ndarray)) and np.size(it) == 3 and np.isscalar(np.asarray(it).ravel()[0]):
            pts.append(vec3(it))
        else:
            srcs += parts_of(it)
    ms += [p.manifold for p in srcs]
    if pts:
        ms.append(mf.Manifold.hull_points(np.asarray(pts, float)))
    m = mf.Manifold.batch_hull(ms)
    p = _finish(name, m, None, mat or (srcs[0].mat if srcs else "default"), center=False)
    if not keep:
        for s in srcs:
            s.delete()
    return p


# ---------------------------------------------------------------- copies & patterns

_AXES = {"x": 0, "y": 1, "z": 2}


def _ax(axis) -> int:
    a = str(axis).lower().lstrip("+-")
    if a not in _AXES:
        raise ModelzError(f"axis must be x, y or z (got {axis!r}).")
    return _AXES[a]


_SWAP = {0: {"left": "right", "right": "left", "l": "r", "r": "l"},
         1: {"top": "bottom", "bottom": "top", "upper": "lower", "lower": "upper"},
         2: {"front": "back", "back": "front", "f": "b", "b": "f"}}


def _mirror_name(n: str, axis: int, suffix: str) -> str:
    """leg_fl --x--> leg_fr, --z--> leg_bl; arm_left --x--> arm_right; otherwise name+suffix."""
    sw = _SWAP[axis]
    toks = n.split("_")
    out = []
    for t in toks:
        if t in sw:
            t = sw[t]
        elif len(t) == 2 and t[0] in "fb" and t[1] in "lr":  # fl/fr/bl/br corner codes
            t = "".join(sw.get(ch, ch) for ch in t)
        out.append(t)
    cand = "_".join(out)
    if cand != n and cand not in scene().parts:
        return cand
    return n + suffix


def mirror(target, axis="x", about=0.0, name=None, suffix="_m", merge=False):
    """Mirror copy across the plane axis=about (default x=0). Names: 'leg_l'->'leg_r', else name+suffix.
    Works on a part, group, pattern ('leg_*') or list. merge=True joins the copy into the original instead."""
    src = parts_of(target)
    a = _ax(axis)
    n = np.zeros(3)
    n[a] = 1
    out = []
    for p in src:
        m = p.manifold.translate(tuple(-n * about)).mirror(tuple(n)).translate(tuple(n * about))
        if merge:
            p.manifold = p.manifold + m
            out.append(p)
        else:
            nm = name if (name and len(src) == 1) else _mirror_name(p.name, a, suffix)
            q = Part(nm, m, mat=p.mat)
            Mi = np.eye(4)
            Mi[a, a] = -1
            Mi[a, 3] = 2 * about
            q.frame = Mi @ p.frame
            if p.group:
                scene().groups[p.group].add(q)
            out.append(q)
    return out[0] if len(out) == 1 else out


def copy(target, name, move=None):
    """Duplicate a part under a new name, optionally moved by (dx, dy, dz)."""
    return _target(target).copy(name, move)


def array(target, count, step=(1, 0, 0), name=None):
    """Repeat a part `count` times, each shifted by step (dx, dy, dz). Copies are named name_1, name_2...
    Returns [original, copy1, ...]."""
    p = _target(target)
    base = name or p.name
    out = [p]
    for i in range(1, int(count)):
        out.append(p.copy(f"{base}_{i}", move=vec3(step) * i))
    if p.group:
        scene().groups[p.group].add(*out[1:])
    return out


def radial(target, count, axis="y", center=(0, 0, 0), degrees=360.0, name=None):
    """Repeat a part around an axis through center: spokes, chair legs, petals, columns."""
    p = _target(target)
    base = name or p.name
    out = [p]
    full = abs(degrees - 360) < 1e-9
    step = degrees / (count if full else max(count - 1, 1))
    for i in range(1, int(count)):
        r = [0.0, 0.0, 0.0]
        r[_ax(axis)] = step * i
        out.append(p.copy(f"{base}_{i}").rotate(*r, about=vec3(center)))
    if p.group:
        scene().groups[p.group].add(*out[1:])
    return out


# ---------------------------------------------------------------- refinement & shaping


def smooth(target, levels=3, sharp=60.0):
    """Subdivision smoothing: rounds a blocky solid into a smooth organic one.
    levels = splits per edge (tris grow ~levels^2). Edges sharper than `sharp` degrees stay crisp."""
    for p in parts_of(target):
        p.manifold = p.manifold.smooth_out(sharp, 0).refine(int(levels))
    return target


def subdivide(target, n=2):
    """Split every edge into n (more triangles, same shape). Do this before warp/bend/twist."""
    for p in parts_of(target):
        p.manifold = p.manifold.refine(int(n))
    return target


def detail(target, edge=0.01):
    """Refine until no edge is longer than `edge` meters (for smooth deformation)."""
    for p in parts_of(target):
        p.manifold = p.manifold.refine_to_length(edge)
    return target


def decimate(target, tris=None, ratio=None):
    """Reduce triangle count to `tris` (or keep `ratio` 0..1). Keeps shape as well as possible."""
    import fast_simplification
    for p in parts_of(target):
        V, F = p.mesh
        if ratio is not None:
            r = 1 - ratio
        elif tris:
            r = 1 - min(1.0, tris / max(len(F), 1))
        else:
            r = 0.5
        V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=float(r))
        m = to_manifold(V2, F2)
        if m is None:
            p.set_mesh(V2, F2)
            scene().warnings.append(f"decimate({p.name}) made it non-solid; try a higher tris target.")
        else:
            p.manifold = m
    return target


def _sphere(r, segments):
    return mf.Manifold.sphere(r, segments)


def round_edges(target, r=0.01, segments=12):
    """Round every convex edge with radius r, keeping overall size. Slow on big/complex meshes."""
    for p in parts_of(target):
        s = _sphere(r, segments)
        p.manifold = p.manifold.minkowski_difference(s).minkowski_sum(s)
        if p.empty:
            raise ModelzError(f"round_edges({p.name}, r={r}): radius too big for the thinnest part of the shape.")
    return target


def offset(target, d=0.01, segments=12):
    """Grow (d>0) or shrink (d<0) the solid surface by d meters, rounding corners."""
    for p in parts_of(target):
        s = _sphere(abs(d), segments)
        p.manifold = p.manifold.minkowski_sum(s) if d > 0 else p.manifold.minkowski_difference(s)
    return target


def shell(target, thickness=0.01, open=None, segments=8):
    """Hollow out a solid leaving walls `thickness` thick. open='top' or open=('top', 'bottom') removes those
    faces: cups, boxes, rooms (open top+bottom = just the walls). Boxes stay exact; curves get rounded insides."""
    from .core import side_token
    sides = [open] if isinstance(open, str) else list(open or [])
    for p in parts_of(target):
        lo, hi = p.min, p.max
        inner = p.manifold.minkowski_difference(_sphere(thickness, segments))
        if inner.is_empty():
            raise ModelzError(f"shell({p.name}, {thickness}): walls thicker than half the part; nothing left inside.")
        for side in sides:
            s = side_token(side)
            ax = {"left": 0, "right": 0, "bottom": 1, "top": 1, "back": 2, "front": 2}[s]
            L = (hi[ax] - lo[ax]) * 2
            size = [1e-5, 1e-5, 1e-5]
            size[ax] = L
            off = [0.0, 0.0, 0.0]
            off[ax] = L / 2 if s in ("right", "top", "front") else -L / 2
            sweep_tool = mf.Manifold.cube(tuple(size), True).translate(tuple(off))
            inner = inner.minkowski_sum(sweep_tool)
        p.manifold = p.manifold - inner
    return target


def warp(target, fn, edge=None):
    """Deform with fn(points Nx3) -> Nx3 (numpy). Auto-refines to `edge` length (default size/40) first."""
    for p in parts_of(target):
        e = edge or float(max(p.size.max(), 1e-6) / 40)
        m = p.manifold.refine_to_length(e)
        p.manifold = m.warp_batch(lambda pts: np.asarray(fn(np.asarray(pts, float)), float))
    return target


def bend(target, degrees=90.0, along="x", toward="y"):
    """Bend a part along one axis so it curves toward another (arches, curved pipes, bananas).
    The part's min end along `along` stays fixed."""
    a, b = _ax(along), _ax(toward)
    for p in parts_of(target):
        lo, hi = p.min, p.max
        L = hi[a] - lo[a]
        ang = np.radians(degrees)
        if abs(ang) < 1e-9:
            continue
        R = L / ang
        cb = (lo[b] + hi[b]) / 2

        def f(P, lo=lo, R=R, cb=cb):
            t = P[:, a] - lo[a]
            th = t / R
            u = P[:, b] - cb
            Q = P.copy()
            Q[:, a] = lo[a] + (R - u) * np.sin(th)
            Q[:, b] = cb + R - (R - u) * np.cos(th)
            return Q
        warp(p, f)
    return target


def twist(target, degrees=90.0, axis="y"):
    """Twist around an axis through the part's center, 0 at the min end to `degrees` at the max end."""
    a = _ax(axis)
    o = [i for i in range(3) if i != a]
    for p in parts_of(target):
        lo, hi, c = p.min, p.max, p.center

        def f(P, lo=lo, hi=hi, c=c):
            t = (P[:, a] - lo[a]) / max(hi[a] - lo[a], 1e-12)
            th = np.radians(degrees) * t
            u, v = P[:, o[0]] - c[o[0]], P[:, o[1]] - c[o[1]]
            Q = P.copy()
            Q[:, o[0]] = c[o[0]] + u * np.cos(th) - v * np.sin(th)
            Q[:, o[1]] = c[o[1]] + u * np.sin(th) + v * np.cos(th)
            return Q
        warp(p, f)
    return target


def taper(target, scale=0.5, axis="y"):
    """Shrink cross-sections linearly along axis: 1 at the min end, `scale` at the max end."""
    a = _ax(axis)
    o = [i for i in range(3) if i != a]
    for p in parts_of(target):
        lo, hi, c = p.min, p.max, p.center

        def f(P, lo=lo, hi=hi, c=c):
            t = (P[:, a] - lo[a]) / max(hi[a] - lo[a], 1e-12)
            k = 1 + (scale - 1) * t
            Q = P.copy()
            for i in o:
                Q[:, i] = c[i] + (P[:, i] - c[i]) * k
            return Q
        warp(p, f)
    return target


def trim(target, axis="y", at=0.0, keep="below"):
    """Slice a part with a plane axis=at and keep one side ('below'/'above')."""
    a = _ax(axis)
    n = np.zeros(3)
    n[a] = 1 if keep in ("above", "+", "max", "top", "right", "front") else -1
    off = at * n[a]
    for p in parts_of(target):
        p.manifold = p.manifold.trim_by_plane(tuple(n), off)
        if p.empty:
            scene().warnings.append(f"trim({p.name}) left nothing: the whole part was on the other side.")
    return target


def split(target, axis="y", at=0.0, names=None):
    """Cut a part in two at plane axis=at. Returns (low_side_part, high_side_part)."""
    p = _target(target)
    a = _ax(axis)
    n = np.zeros(3)
    n[a] = 1
    hi_m, lo_m = p.manifold.split_by_plane(tuple(n), at)
    n1, n2 = names or (p.name + "_a", p.name + "_b")
    p2 = Part(n2, hi_m, mat=p.mat)
    p.manifold = lo_m
    p.rename(n1)
    return p, p2


def pieces(target):
    """Split a part into its disconnected pieces: name_0, name_1, ... Returns the list."""
    p = _target(target)
    comps = p.manifold.decompose()
    if len(comps) <= 1:
        return [p]
    out = []
    for i, c in enumerate(comps):
        out.append(Part(f"{p.name}_{i}", c, mat=p.mat))
    p.delete()
    return out


def repair(target):
    """Try to turn an open/imported mesh into a solid (merging duplicate vertices)."""
    import trimesh
    for p in parts_of(target):
        if p.solid:
            continue
        V, F = p.mesh
        t = trimesh.Trimesh(V, F, process=True)
        t.merge_vertices()
        trimesh.repair.fill_holes(t)
        trimesh.repair.fix_normals(t)
        m = to_manifold(t.vertices, t.faces)
        if m is None:
            raise ModelzError(f"repair({p.name}) failed: mesh has holes or overlapping faces that can't be fixed "
                              f"automatically. Use hull() or rebuild it from primitives.")
        p.manifold = m
    return target


# ---------------------------------------------------------------- queries (return numbers you can print)


def gap(a, b) -> float:
    """Shortest distance between two parts in meters (0 if they touch or overlap)."""
    pa, pb = _target(a), _target(b)
    d = float(np.linalg.norm(np.maximum(0, np.maximum(pa.min - pb.max, pb.min - pa.max))))
    search = max(d * 2 + 1e-3, 1e-3)
    if pa.solid and pb.solid:
        return float(pa.manifold.min_gap(pb.manifold, search))
    return d


def overlap(a, b) -> float:
    """Volume (m^3) where two parts overlap (0 = no interpenetration)."""
    pa, pb = _target(a), _target(b)
    if np.any(pa.max < pb.min) or np.any(pb.max < pa.min):
        return 0.0
    return float((pa.manifold ^ pb.manifold).volume())


def distance(p, q) -> float:
    """Distance between two points, or between anchors: distance(get('a').anchor('top'), (0,1,0))."""
    return float(np.linalg.norm(vec3(p) - vec3(q)))


def section(target, axis="y", at=0.0) -> dict:
    """Cross-section of a part at plane axis=at: {'area': m^2, 'polygons': [...], 'bounds': (min2d, max2d)}."""
    p = _target(target)
    a = _ax(axis)
    R = {2: np.eye(3), 1: np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
         0: np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)}[a]
    M = np.zeros((3, 4))
    M[:, :3] = R
    cs = p.manifold.transform(M).slice(at)
    polys = [np.asarray(x).tolist() for x in cs.to_polygons()]
    b = cs.bounds()
    return {"area": float(cs.area()), "polygons": polys, "bounds": b}


def raycast(origin, direction, parts=None):
    """First hit of a ray: returns (point, part_name, distance) or None."""
    o = vec3(origin)
    d = vec3(direction)
    d = d / np.linalg.norm(d)
    lo, hi = scene().bounds()
    far = float(np.linalg.norm(hi - lo) + np.linalg.norm(o - (lo + hi) / 2) + 1)
    best = None
    for p in parts_of(parts) if parts else list(scene().parts.values()):
        if not p.solid:
            continue
        hits = p.manifold.ray_cast(tuple(o), tuple(o + d * far))
        for h in hits:
            pos = np.asarray(h.position if hasattr(h, "position") else h.pos, float)
            dist = float(np.linalg.norm(pos - o))
            if best is None or dist < best[2]:
                best = (tuple(round(float(v), 6) for v in pos), p.name, round(dist, 6))
    return best


def info(target=None) -> str:
    """One-line summary per part (size, center, tris, material). Print it."""
    ps = parts_of(target) if target else list(scene().parts.values())
    lines = []
    for p in ps:
        s, c = p.size, p.center
        lines.append(f"{p.name}: size {s[0]:.4f} x {s[1]:.4f} x {s[2]:.4f}  center ({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f})"
                     f"  min ({p.min[0]:.4f}, {p.min[1]:.4f}, {p.min[2]:.4f})  tris {p.tris}  mat {p.mat}")
    return "\n".join(lines)


# ---------------------------------------------------------------- intent checks, views, references, export


def expect(target, size=None, min=None, max=None, center=None, touching=None, no_overlap=None,
           on_ground=None, max_tris=None, tol=0.002):
    """Write down what you intend; the report marks each PASS/FAIL so mistakes show up immediately.
    expect('seat', size=(0.45, 0.04, 0.45)); expect('lamp', touching='table'); expect('chair', on_ground=True).
    Use None inside tuples to skip an axis: size=(None, 0.9, None)."""
    sc = scene()
    p = _resolve(target)
    label = getattr(p, "name", str(target))

    def rec(what, ok, detail):
        sc.expects.append((f"{label} {what}", bool(ok), detail))

    def cmp3(want, got):
        bad = [f"{'xyz'[i]} want {w:.4f} got {g:.4f}" for i, (w, g) in enumerate(zip(want, got))
               if w is not None and abs(w - g) > tol]
        return not bad, "; ".join(bad) or "ok"

    if size is not None:
        rec("size", *cmp3(size, p.size))
    if min is not None:
        rec("min", *cmp3(min, p.min))
    if max is not None:
        rec("max", *cmp3(max, p.max))
    if center is not None:
        rec("center", *cmp3(center, p.center))
    if on_ground is not None:
        y = p.min[1]
        rec("on_ground", (abs(y) <= tol) == on_ground, f"bottom y = {y:.4f}")
    if max_tris is not None:
        t = sum(q.tris for q in parts_of(p)) if isinstance(p, Group) else p.tris
        rec("max_tris", t <= max_tris, f"{t} tris")
    for other in ([touching] if isinstance(touching, (str, Part)) else (touching or [])):
        g = builtins.min(gap(a, b) for a in parts_of(p) for b in parts_of(other))
        rec(f"touching {getattr(other, 'name', other)}", g <= tol, f"gap {g * 1000:.1f} mm")
    for other in ([no_overlap] if isinstance(no_overlap, (str, Part)) else (no_overlap or [])):
        v = sum(overlap(a, b) for a in parts_of(p) for b in parts_of(other))
        rec(f"no_overlap {getattr(other, 'name', other)}", v <= 1e-9, f"overlap {v * 1e6:.2f} cm^3")


def view(target=None, mode="shaded", views=("iso", "front", "right", "top"), size=512, name=None):
    """Ask for an extra image in the report: close-up of some parts, or another render mode.
    mode: shaded | parts (colored+labeled) | normals | wire | xray. views: front back left right top bottom iso iso_back."""
    names = [p.name for p in parts_of(target)] if target else None
    scene().views.append(dict(parts=names, mode=mode, views=tuple(views), size=int(size),
                              name=name or f"view{len(scene().views) + 1}"))


def reference(view, path, width=None, height=None, center=(0.0, None), opacity=0.35):
    """Overlay a reference image in an orthographic view (front/back/left/right/top) and score how well
    the model's silhouette matches it. width/height = real size the image covers (meters).
    center = image center in that view's (horizontal, vertical) world coords; vertical None = sits on ground."""
    import os
    if not os.path.exists(path):
        raise ModelzError(f"reference image not found: {os.path.abspath(path)}")
    if width is None and height is None:
        raise ModelzError("reference(): give the real-world width= or height= the image covers (meters).")
    scene().references.append(dict(view=view, path=os.path.abspath(path), width=width, height=height,
                                   center=center, opacity=opacity))


def export(path):
    """Also export to this file when building (.glb .gltf .obj .stl .ply .off .3mf). model.glb is always written."""
    import os
    scene().exports.append(os.path.abspath(path))


def ground_plane(enabled=True):
    """Ground plane at y=0 is assumed (parts should sit on it). ground_plane(False) for floating things (planes, space)."""
    scene().settings["ground"] = bool(enabled)
