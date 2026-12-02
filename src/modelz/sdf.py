"""Signed distance fields: organic shapes from math. Negative = inside. All functions are numpy-vectorized."""
from __future__ import annotations

import numpy as np

from .core import ModelzError
from .shapes import _finish, to_manifold


def _p(p, c):
    x, y, z = p
    return x - c[0], y - c[1], z - c[2]


def sd_sphere(p, center=(0, 0, 0), r=0.5):
    """Sphere distance."""
    x, y, z = _p(p, center)
    return np.sqrt(x * x + y * y + z * z) - r


def sd_ellipsoid(p, center=(0, 0, 0), radii=(0.5, 0.3, 0.3)):
    """Ellipsoid (approximate distance, good for blending)."""
    x, y, z = _p(p, center)
    rx, ry, rz = radii
    k0 = np.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
    k1 = np.sqrt((x / rx ** 2) ** 2 + (y / ry ** 2) ** 2 + (z / rz ** 2) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)


def sd_box(p, center=(0, 0, 0), size=(1, 1, 1), round=0.0):
    """Box of full size (x, y, z) with optional rounded edges."""
    x, y, z = _p(p, center)
    hx, hy, hz = (np.asarray(size, float) / 2) - round
    qx, qy, qz = np.abs(x) - hx, np.abs(y) - hy, np.abs(z) - hz
    out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - round


def sd_capsule(p, a=(0, 0, 0), b=(0, 1, 0), r=0.1, r2=None):
    """Capsule from point a to b, radius r (r2 = radius at b for tapered limbs)."""
    x, y, z = p
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    px, py, pz = x - a[0], y - a[1], z - a[2]
    h = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / ba.dot(ba), 0, 1)
    dx, dy, dz = px - ba[0] * h, py - ba[1] * h, pz - ba[2] * h
    rr = r if r2 is None else r + (r2 - r) * h
    return np.sqrt(dx * dx + dy * dy + dz * dz) - rr


def sd_cylinder(p, center=(0, 0, 0), r=0.5, h=1.0, axis="y", round=0.0):
    """Capped cylinder along axis, total height h."""
    x, y, z = _p(p, center)
    a = {"x": (y, z, x), "y": (x, z, y), "z": (x, y, z)}[axis]
    d0 = np.sqrt(a[0] ** 2 + a[1] ** 2) - (r - round)
    d1 = np.abs(a[2]) - (h / 2 - round)
    return np.minimum(np.maximum(d0, d1), 0) + np.sqrt(np.maximum(d0, 0) ** 2 + np.maximum(d1, 0) ** 2) - round


def sd_torus(p, center=(0, 0, 0), R=0.5, r=0.1, axis="y"):
    """Torus lying flat around axis."""
    x, y, z = _p(p, center)
    a = {"x": (y, z, x), "y": (x, z, y), "z": (x, y, z)}[axis]
    q = np.sqrt(a[0] ** 2 + a[1] ** 2) - R
    return np.sqrt(q * q + a[2] ** 2) - r


def smin(a, b, k=0.05):
    """Smooth union: blends shapes with a fillet of size ~k meters."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k=0.05):
    """Smooth intersection; smooth subtraction = smax(a, -b, k)."""
    return -smin(-a, -b, k)


def sdf(name, fn, bounds, voxel=None, at=None, mat="default", max_cells=280):
    """Solid from a signed distance function fn(x, y, z) -> distance (numpy arrays, negative inside).
    bounds = ((xmin, ymin, zmin), (xmax, ymax, zmax)) must enclose the shape. voxel = cell size in meters
    (default: longest side / 160; max `max_cells` cells per axis). Keeps world coordinates."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    if np.any(hi <= lo):
        raise ModelzError("sdf bounds must be ((xmin, ymin, zmin), (xmax, ymax, zmax)) with max > min.")
    ext = hi - lo
    v = voxel or ext.max() / 160
    v = max(v, ext.max() / max_cells)
    pad = 2 * v
    lo, hi = lo - pad, hi + pad
    n = np.ceil((hi - lo) / v).astype(int) + 1
    xs, ys, zs = (np.linspace(lo[i], lo[i] + v * (n[i] - 1), n[i]) for i in range(3))
    vol = np.empty((n[0], n[1], n[2]), np.float32)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    for k0 in range(0, n[2], 16):  # slabs keep memory low
        zz = zs[k0:k0 + 16]
        Xs = np.repeat(X[..., None], len(zz), 2)
        Ys = np.repeat(Y[..., None], len(zz), 2)
        Zs = np.broadcast_to(zz, Xs.shape)
        vol[:, :, k0:k0 + 16] = np.asarray(fn(Xs, Ys, Zs), np.float32) * np.ones(Xs.shape, np.float32)
    border = np.concatenate([vol[0].ravel(), vol[-1].ravel(), vol[:, 0].ravel(), vol[:, -1].ravel(),
                             vol[:, :, 0].ravel(), vol[:, :, -1].ravel()])
    if border.min() < 0:
        raise ModelzError(f"sdf '{name}': the shape touches the bounds; enlarge bounds.")
    if vol.min() >= 0:
        raise ModelzError(f"sdf '{name}': nothing inside (fn is never negative within bounds).")
    V, F, _, _ = marching_cubes(vol, 0.0, spacing=(v, v, v))
    V = V + lo
    F = F[:, ::-1]
    m = to_manifold(V, F)
    if m is None:
        raise ModelzError(f"sdf '{name}' produced a non-closed surface; try a different voxel size.")
    if m.volume() < 0:
        m = to_manifold(V, F[:, ::-1])
    return _finish(name, m, at, mat, center=False)
