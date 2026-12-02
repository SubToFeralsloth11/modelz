"""Scene, parts, anchors, materials. Units: meters. +Y up, front = +Z, right = +X."""
from __future__ import annotations

import difflib
import fnmatch

import manifold3d as mf
import numpy as np
from PIL import ImageColor


class ModelzError(Exception):
    """Errors meant to be read by the AI: always say what went wrong and how to fix it."""


# ---------------------------------------------------------------- materials

PRESETS: dict[str, dict] = {
    "default": dict(color="#b8b8b8", rough=0.6),
    "clay": dict(color="#c9b8a6", rough=0.9),
    "oak": dict(color="#b07a45", rough=0.6),
    "walnut": dict(color="#5c3a21", rough=0.55),
    "pine": dict(color="#d9b27c", rough=0.65),
    "plywood": dict(color="#d4b48a", rough=0.7),
    "steel": dict(color="#9aa0a6", metal=1, rough=0.35),
    "aluminum": dict(color="#c8ccd0", metal=1, rough=0.3),
    "chrome": dict(color="#e8e8e8", metal=1, rough=0.05),
    "iron": dict(color="#55575a", metal=1, rough=0.6),
    "rust": dict(color="#8a4a28", metal=0.6, rough=0.85),
    "brass": dict(color="#c9a54b", metal=1, rough=0.3),
    "copper": dict(color="#c0714a", metal=1, rough=0.35),
    "gold": dict(color="#e6b84a", metal=1, rough=0.2),
    "concrete": dict(color="#9e9b95", rough=0.95),
    "brick": dict(color="#9c4a35", rough=0.9),
    "stone": dict(color="#7d7a73", rough=0.9),
    "marble": dict(color="#e9e6e0", rough=0.2),
    "plaster": dict(color="#ece8df", rough=0.9),
    "tile": dict(color="#dfe3e6", rough=0.3),
    "ceramic": dict(color="#f2f0ea", rough=0.15),
    "glass": dict(color="#cfe8f0", rough=0.05, opacity=0.3),
    "water": dict(color="#3a7ca5", rough=0.05, opacity=0.6),
    "rubber": dict(color="#262626", rough=0.9),
    "plastic_white": dict(color="#f0f0f0", rough=0.4),
    "plastic_black": dict(color="#1e1e1e", rough=0.4),
    "plastic_red": dict(color="#c62828", rough=0.4),
    "plastic_blue": dict(color="#1e5bc6", rough=0.4),
    "plastic_yellow": dict(color="#f2c230", rough=0.4),
    "plastic_green": dict(color="#2e9e4f", rough=0.4),
    "fabric": dict(color="#5a6b7d", rough=1.0),
    "leather": dict(color="#6b3e26", rough=0.6),
    "paint_white": dict(color="#f4f4f2", rough=0.5),
    "paint_black": dict(color="#151515", rough=0.5),
    "grass": dict(color="#4f7a32", rough=1.0),
    "dirt": dict(color="#6b4f35", rough=1.0),
    "sand": dict(color="#d8c391", rough=1.0),
    "snow": dict(color="#f5f7fa", rough=0.8),
    "leaf": dict(color="#3f6e2a", rough=0.8),
    "bark": dict(color="#4e3b2a", rough=1.0),
    "skin": dict(color="#e0ac8a", rough=0.6),
    "light": dict(color="#fff6d8", emissive="#fff6d8", rough=0.5),
}


def to_rgb(c) -> tuple[float, float, float]:
    """'#ff8800', 'orange', (1, .5, 0) or (255, 128, 0) -> floats 0..1."""
    if isinstance(c, str):
        r, g, b = ImageColor.getrgb(c)[:3]
        return (r / 255, g / 255, b / 255)
    c = tuple(float(v) for v in c)[:3]
    if max(c) > 1.0:
        c = tuple(v / 255 for v in c)
    return c  # type: ignore[return-value]


class Material:
    def __init__(self, name, color="#b8b8b8", metal=0.0, rough=0.5, emissive=None, opacity=1.0,
                 texture=None, uv_scale=1.0):
        self.name, self.color, self.metal, self.rough = name, to_rgb(color), float(metal), float(rough)
        self.emissive = to_rgb(emissive) if emissive is not None else None
        self.opacity, self.texture, self.uv_scale = float(opacity), texture, float(uv_scale)


# ---------------------------------------------------------------- anchors

_AXIS_TOKENS = {
    "left": (0, 0.0), "right": (0, 1.0),
    "bottom": (1, 0.0), "top": (1, 1.0),
    "back": (2, 0.0), "front": (2, 1.0),
}
_SIGN_TOKENS = {"-x": "left", "+x": "right", "x": "right", "-y": "bottom", "+y": "top", "y": "top",
                "-z": "back", "+z": "front", "z": "front"}
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top", "front": "back", "back": "front"}


def parse_anchor(spec: str) -> list[float | None]:
    """'top_front_left' -> per-axis fraction of the bbox (0=min, 1=max, 0.5=center)."""
    frac: list[float | None] = [None, None, None]
    for tok in str(spec).lower().replace("-", "_").replace(" ", "_").split("_") if spec else []:
        tok = _SIGN_TOKENS.get(tok, tok)
        if tok in ("center", "middle", "c", ""):
            continue
        if tok not in _AXIS_TOKENS:
            raise ModelzError(f"Unknown anchor word '{tok}' in '{spec}'. Use words from: top bottom left right "
                              f"front back center (joined by _), e.g. 'top_front_left'.")
        ax, f = _AXIS_TOKENS[tok]
        frac[ax] = f
    return frac


def side_token(side: str) -> str:
    s = _SIGN_TOKENS.get(side.lower(), side.lower())
    if s not in OPPOSITE:
        raise ModelzError(f"Unknown side '{side}'. Use top/bottom/left/right/front/back (or +y/-y/+x/-x/+z/-z).")
    return s


def bbox_point(lo, hi, spec: str) -> np.ndarray:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    p = (lo + hi) / 2
    for i, f in enumerate(parse_anchor(spec)):
        if f is not None:
            p[i] = lo[i] + (hi[i] - lo[i]) * f
    return p


def vec3(v=None, x=0.0, y=0.0, z=0.0) -> np.ndarray:
    if v is None:
        return np.array([x, y, z], float)
    if np.isscalar(v):
        return np.array([v, v, v], float)
    return np.asarray(v, float).reshape(3)


def _about_point(obj, about) -> np.ndarray:
    if about is None or isinstance(about, str):
        return obj.anchor(about or "center")
    return vec3(about)


# ---------------------------------------------------------------- scene

class Scene:
    def __init__(self):
        self.parts: dict[str, Part] = {}
        self.groups: dict[str, Group] = {}
        self.materials: dict[str, Material] = {}
        self.references: list[dict] = []
        self.expects: list[tuple[str, bool, str]] = []
        self.views: list[dict] = []
        self.exports: list[str] = []
        self.warnings: list[str] = []
        self.settings = dict(ground=True)

    def material(self, name) -> Material:
        if isinstance(name, Material):
            return name
        if name not in self.materials:
            if name in PRESETS:
                self.materials[name] = Material(name, **PRESETS[name])
            else:
                try:
                    to_rgb(name)
                except ValueError:
                    raise ModelzError(f"Unknown material '{name}'. Presets: {', '.join(PRESETS)}. "
                                      f"Or define one: material('{name}', color='#aa8844', rough=0.5). "
                                      f"Or pass a color: mat='#aa8844'.") from None
                self.materials[name] = Material(name, color=name)
        return self.materials[name]

    def add(self, part: Part):
        if part.name in self.parts:
            raise ModelzError(f"Part name '{part.name}' already exists. Every part needs a unique name.")
        self.parts[part.name] = part

    def get(self, name) -> Part:
        if isinstance(name, Part):
            return name
        if name in self.parts:
            return self.parts[name]
        close = difflib.get_close_matches(str(name), list(self.parts), n=3)
        raise ModelzError(f"No part named '{name}'." + (f" Did you mean: {', '.join(close)}?" if close else
                                                         f" Parts: {', '.join(self.parts) or '(none)'}"))

    def bounds(self, parts=None):
        ps = [p for p in (parts or self.parts.values()) if not p.empty]
        if not ps:
            return np.zeros(3), np.zeros(3)
        return (np.min([p.min for p in ps], axis=0), np.max([p.max for p in ps], axis=0))


SCENE = Scene()


def reset():
    """Start a new empty scene (the build runner calls this for you)."""
    global SCENE
    SCENE = Scene()
    return SCENE


def scene() -> Scene:
    return SCENE


# ---------------------------------------------------------------- transform mixin

class _Placeable:
    """Shared positioning API for Part and Group. All methods return self so calls chain."""

    @property
    def min(self) -> np.ndarray: raise NotImplementedError
    @property
    def max(self) -> np.ndarray: raise NotImplementedError

    def _apply(self, mat34: np.ndarray): raise NotImplementedError

    @property
    def size(self) -> np.ndarray:
        return self.max - self.min

    @property
    def center(self) -> np.ndarray:
        return (self.min + self.max) / 2

    def anchor(self, spec="center") -> np.ndarray:
        """World point on the bounding box: 'center', 'top', 'bottom_front_left', '+x', ..."""
        return bbox_point(self.min, self.max, spec)

    def point(self, spec="center", offset=(0, 0, 0)) -> np.ndarray:
        """Anchor on the object's own box (same as anchor() for groups) + offset."""
        return self.anchor(spec) + vec3(offset)

    def move(self, x=0.0, y=0.0, z=0.0):
        """Move by an offset. move(y=0.1) or move((dx, dy, dz))."""
        d = vec3(x) if not np.isscalar(x) else vec3(x=x, y=y, z=z)
        m = np.eye(4)[:3]
        m[:, 3] = d
        self._apply(m)
        return self

    def to(self, x=None, y=None, z=None, anchor="center"):
        """Put the anchor point at absolute coordinates; omitted axes stay put.
        to(y=0, anchor='bottom') sets the bottom on the ground."""
        p = self.anchor(anchor)
        d = [0.0 if v is None else v - p[i] for i, v in enumerate((x, y, z))]
        return self.move(*d)

    def rotate(self, x=0.0, y=0.0, z=0.0, about="center"):
        """Rotate in degrees around X, then Y, then Z, pivoting on an anchor name or a point."""
        c = _about_point(self, about)
        rx, ry, rz = np.radians([x, y, z])
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        m = np.zeros((3, 4))
        m[:, :3] = R
        m[:, 3] = c - R @ c
        self._apply(m)
        return self

    def scale(self, s=1.0, about="center"):
        """Scale uniformly (number) or per axis (sx, sy, sz) around an anchor."""
        c = _about_point(self, about)
        S = np.diag(vec3(s))
        m = np.zeros((3, 4))
        m[:, :3] = S
        m[:, 3] = c - S @ c
        self._apply(m)
        return self

    def resize(self, x=None, y=None, z=None, keep_ratio=False, about="center"):
        """Scale so the bounding box gets these exact sizes (meters). keep_ratio scales all axes alike."""
        cur = self.size
        want = [x, y, z]
        f = [1.0 if w is None or cur[i] < 1e-12 else w / cur[i] for i, w in enumerate(want)]
        if keep_ratio:
            given = [f[i] for i, w in enumerate(want) if w is not None]
            f = [given[0]] * 3 if given else f
        return self.scale(tuple(f), about=about)

    def snap(self, anchor, to, at=None, offset=(0, 0, 0), axes="xyz"):
        """Move so my `anchor` point lands on `to`'s `at` point (+ offset).
        to = part/group/name or a point (x, y, z). at defaults to the same anchor name.
        axes = which axes may move, e.g. axes='z' slides only along z (keeps height and x)."""
        if isinstance(to, (tuple, list, np.ndarray)) and np.size(to) == 3:
            target = vec3(to)
        else:
            target = _resolve(to).anchor(at if at is not None else anchor)
        d = target + vec3(offset) - self.anchor(anchor)
        for i, a in enumerate("xyz"):
            if a not in axes.lower():
                d[i] = 0.0
        return self.move(*d)

    def on(self, other, side="top", at="center", inset=0.0, gap=0.0, offset=(0, 0, 0)):
        """Rest against `other`'s face: lamp.on(table) puts lamp's bottom on table's top, centered.
        side: which face of `other` (top/bottom/left/right/front/back).
        at: where on that face, e.g. 'front_left' corner; inset pushes inward from those edges (m).
        gap: distance off the face (m, negative = sink in)."""
        o = _resolve(other)
        s = side_token(side)
        ax, f = _AXIS_TOKENS[s]
        frac = parse_anchor(at)
        frac[ax] = f
        lo, hi = o.min.copy(), o.max.copy()
        target = bbox_point(lo, hi, "")
        mine = self.anchor(OPPOSITE[s])
        for i, fr in enumerate(frac):
            if fr is None:
                continue
            target[i] = lo[i] + (hi[i] - lo[i]) * fr
            if i != ax and fr in (0.0, 1.0):
                # align my matching edge with the face edge, then inset
                sign = 1 if fr == 0.0 else -1
                mine[i] = self.min[i] if fr == 0.0 else self.max[i]
                target[i] += sign * inset
        n = 1 if f == 1.0 else -1
        target[ax] += n * gap
        return self.move(*(target + vec3(offset) - mine))

    def ground(self, y=0.0):
        """Drop so the lowest point sits at y (default 0 = ground)."""
        return self.to(y=y, anchor="bottom")


def _resolve(x):
    if isinstance(x, _Placeable):
        return x
    if isinstance(x, str):
        sc = scene()
        if x in sc.groups:
            return sc.groups[x]
        if any(ch in x for ch in "*?["):
            return select(x)
        return sc.get(x)
    raise ModelzError(f"Expected a part, group or name, got {type(x).__name__}.")


# ---------------------------------------------------------------- parts

class Part(_Placeable):
    """A named solid. Geometry lives in world space (transforms are applied immediately)."""

    def __init__(self, name: str, m: mf.Manifold | None = None, mesh=None, mat="default", register=True):
        if not name or not isinstance(name, str):
            raise ModelzError("Every part needs a name string as the first argument, e.g. box('seat', ...).")
        self.name = name
        self._m = m
        self._raw = mesh  # (V, F) for non-solid imports; None when solid
        self._cache = None
        self.frame = np.eye(4)  # local -> world; follows move/rotate/scale so point() tracks the part's own box
        self.mat = scene().material(mat).name
        self.group: str | None = None
        self.notes: list[str] = []
        if register:
            scene().add(self)

    # --- geometry access
    @property
    def solid(self) -> bool:
        return self._m is not None

    @property
    def manifold(self) -> mf.Manifold:
        if self._m is None:
            raise ModelzError(f"Part '{self.name}' is an open (non-solid) mesh, so booleans and solid ops "
                              f"can't run on it. Rebuild it from solids, or use repair('{self.name}').")
        return self._m

    @manifold.setter
    def manifold(self, m):
        self._m, self._raw, self._cache = m, None, None

    def set_mesh(self, V, F):
        self._m, self._raw, self._cache = None, (np.asarray(V, np.float64), np.asarray(F, np.int64)), None

    @property
    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """(vertices Nx3 float64, faces Mx3 int64)."""
        if self._cache is None:
            if self._m is not None:
                mm = self._m.to_mesh64()
                V = np.asarray(mm.vert_properties, np.float64)[:, :3]
                F = np.asarray(mm.tri_verts, np.int64).reshape(-1, 3)
            else:
                V, F = self._raw
            lo = V.min(axis=0) if len(V) else np.zeros(3)
            hi = V.max(axis=0) if len(V) else np.zeros(3)
            self._cache = (V, F, lo, hi)
        return self._cache[0], self._cache[1]

    @property
    def empty(self) -> bool:
        return len(self.mesh[1]) == 0

    @property
    def min(self):
        self.mesh
        return self._cache[2].copy()

    @property
    def max(self):
        self.mesh
        return self._cache[3].copy()

    @property
    def tris(self) -> int:
        return len(self.mesh[1])

    @property
    def volume(self) -> float:
        if self._m is not None:
            return float(self._m.volume())
        V, F = self.mesh
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)

    def _apply(self, m34):
        m34 = np.asarray(m34, float)
        M = np.eye(4)
        M[:3] = m34
        self.frame = M @ self.frame
        if self._m is not None:
            self.manifold = self._m.transform(m34)
        else:
            V, F = self._raw
            V2 = V @ m34[:, :3].T + m34[:, 3]
            if np.linalg.det(m34[:, :3]) < 0:
                F = F[:, ::-1]
            self.set_mesh(V2, F)

    def point(self, spec="center", offset=(0, 0, 0)) -> np.ndarray:
        """Like anchor(), but on the part's OWN box, which turns with it: after door.rotate(y=70),
        door.point('right_front') is still the door's outer right corner (anchor() uses the world box).
        offset is in the part's own axes too: door.point('right_front', offset=(-0.07, 0, 0)) = 7 cm in from the edge."""
        V, _ = self.mesh
        inv = np.linalg.inv(self.frame)
        L = V @ inv[:3, :3].T + inv[:3, 3]
        p = bbox_point(L.min(0), L.max(0), spec) + vec3(offset)
        return self.frame[:3, :3] @ p + self.frame[:3, 3]

    # --- conveniences
    def material(self, mat):
        """Set material: preset name, your material() name, or a color like '#aa3322'."""
        self.mat = scene().material(mat).name
        return self

    def copy(self, name, move=None):
        """Duplicate under a new name (optionally moved by an offset)."""
        p = Part(name, self._m, mat=self.mat)
        p.frame = self.frame.copy()
        if self._raw is not None:
            p.set_mesh(*self._raw)
        if move is not None:
            p.move(*vec3(move))
        return p

    def delete(self):
        """Remove this part from the scene."""
        sc = scene()
        sc.parts.pop(self.name, None)
        if self.group and self.group in sc.groups:
            sc.groups[self.group].members = [m for m in sc.groups[self.group].members if m != self.name]
        return None

    def rename(self, new):
        sc = scene()
        if new in sc.parts:
            raise ModelzError(f"Can't rename to '{new}': name taken.")
        sc.parts[new] = sc.parts.pop(self.name)
        if self.group:
            g = sc.groups[self.group]
            g.members = [new if m == self.name else m for m in g.members]
        self.name = new
        return self

    def __repr__(self):
        s = self.size
        return f"<Part {self.name} {s[0]:.3f}x{s[1]:.3f}x{s[2]:.3f}m tris={self.tris}>"


# ---------------------------------------------------------------- groups & selections

class Group(_Placeable):
    """Several parts moved/rotated/scaled together. Exported as one parent node."""

    def __init__(self, name, members, register=True):
        self.name = name
        self.members = [(_resolve(m).name) for m in members]
        if register:
            sc = scene()
            if name in sc.groups or name in sc.parts:
                raise ModelzError(f"Name '{name}' already used. Group names must be unique and differ from parts.")
            for m in self.members:
                p = sc.get(m)
                if p.group and p.group != name:
                    sc.groups[p.group].members.remove(m)
                p.group = name
            sc.groups[name] = self

    @property
    def parts(self) -> list[Part]:
        sc = scene()
        return [sc.parts[m] for m in self.members if m in sc.parts]

    @property
    def min(self):
        return scene().bounds(self.parts)[0]

    @property
    def max(self):
        return scene().bounds(self.parts)[1]

    def _apply(self, m34):
        for p in self.parts:
            p._apply(m34)

    def material(self, mat):
        for p in self.parts:
            p.material(mat)
        return self

    def add(self, *parts):
        for x in parts:
            p = _resolve(x)
            if p.name not in self.members:
                self.members.append(p.name)
                p.group = self.name
        return self

    def __iter__(self):
        return iter(self.parts)

    def __len__(self):
        return len(self.members)

    def __repr__(self):
        return f"<Group {self.name}: {', '.join(self.members)}>"


def select(pattern="*") -> Group:
    """Temporary selection of parts by glob pattern ('leg_*') to move/rotate/material together."""
    names = [n for n in scene().parts if fnmatch.fnmatch(n, pattern)]
    if not names:
        raise ModelzError(f"No parts match '{pattern}'. Parts: {', '.join(scene().parts) or '(none)'}")
    g = Group(f"<{pattern}>", names, register=False)
    return g


def group(name, *parts) -> Group:
    """Name a set of parts so they move together: group('chair', 'seat', 'leg_*')."""
    members = []
    for p in parts:
        if isinstance(p, (list, tuple, Group)):
            members += [_resolve(x).name for x in p]
        elif isinstance(p, str) and any(ch in p for ch in "*?["):
            members += select(p).members
        else:
            members.append(_resolve(p).name)
    return Group(name, list(dict.fromkeys(members)))


def get(name) -> Part:
    """Fetch a part (or group) by name."""
    sc = scene()
    if isinstance(name, str) and name in sc.groups:
        return sc.groups[name]  # type: ignore[return-value]
    return sc.get(name)


def material(name, color="#b8b8b8", metal=0.0, rough=0.5, emissive=None, opacity=1.0, texture=None, uv_scale=1.0):
    """Define a PBR material. texture = image path (box-projected UVs, uv_scale tiles per meter)."""
    m = Material(name, color, metal, rough, emissive, opacity, texture, uv_scale)
    scene().materials[name] = m
    return m
