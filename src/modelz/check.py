"""Scene analysis: everything an AI needs to know about the model, as numbers and plain warnings."""
from __future__ import annotations

import os

import numpy as np

TOL = 1e-3  # 1 mm contact tolerance
MAX_PAIRS = 2000
MAX_OVERLAP_BOOLS = 400


def _centroid(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    tot = v.sum()
    if abs(tot) < 1e-15:
        return V.mean(0) if len(V) else np.zeros(3), 0.0
    return ((a + b + c) / 4 * v[:, None]).sum(0) / tot, tot


def _bbox_gap(alo, ahi, blo, bhi):
    return float(np.linalg.norm(np.maximum(0, np.maximum(alo - bhi, blo - ahi))))


def analyze(sc) -> dict:
    parts = [p for p in sc.parts.values()]
    ground = sc.settings.get("ground", True)
    warnings = list(sc.warnings)
    rows = []
    live = []
    for p in parts:
        r = dict(name=p.name, mat=p.mat, group=p.group, tris=p.tris, flags=list(p.notes))
        if p.empty:
            r.update(size=np.zeros(3), center=np.zeros(3), min=np.zeros(3), max=np.zeros(3), volume=0.0, pieces=0)
            warnings.append(f"{p.name} is EMPTY (no geometry). Remove it or fix the operation that emptied it.")
            rows.append(r)
            continue
        live.append(p)
        r.update(size=p.size, center=p.center, min=p.min, max=p.max)
        if p.solid:
            r["volume"] = p.volume
            n = len(p.manifold.decompose()) if p.tris < 400_000 else 1
            r["pieces"] = n
            if n > 1:
                r["flags"].append(f"{n} separate pieces")
        else:
            r["volume"] = None
            r["pieces"] = None
            warnings.append(f"{p.name} is an OPEN mesh (not watertight): booleans won't work on it; try repair('{p.name}').")
        mind = float(np.min(p.size))
        if mind < 0.0005:
            warnings.append(f"{p.name} is paper-thin ({mind * 1000:.2f} mm on {'xyz'[int(np.argmin(p.size))]}). "
                            f"Intended? Real objects are rarely < 0.5 mm.")
        if ground and p.min[1] < -TOL:
            warnings.append(f"{p.name} goes {(-p.min[1]) * 100:.1f} cm below the ground (y=0). Use .ground() or move it up.")
        rows.append(r)

    lo, hi = sc.bounds(live)
    span = float(np.max(hi - lo)) if live else 0.0
    if live and span > 2000:
        warnings.append(f"Scene is {span:.0f} m across. Units are METERS; did you use cm or mm by mistake?")
    if live and span < 0.005:
        warnings.append(f"Scene is only {span * 1000:.1f} mm across. Units are METERS (a chair is ~0.9 m tall).")

    # ---- pairwise contacts / overlaps (bbox broad phase, exact narrow phase)
    n = len(live)
    contacts, overlaps = [], []
    adj = {p.name: set() for p in live}
    capped = False
    if n > 1:
        LO = np.array([p.min for p in live])
        HI = np.array([p.max for p in live])
        near = np.all((LO[:, None, :] - TOL <= HI[None, :, :]) & (LO[None, :, :] - TOL <= HI[:, None, :]), axis=2)
        ii, jj = np.nonzero(np.triu(near, 1))
        if len(ii) > MAX_PAIRS:
            capped = True
            ii, jj = ii[:MAX_PAIRS], jj[:MAX_PAIRS]
        bools = 0
        for i, j in zip(ii, jj):
            a, b = live[i], live[j]
            if a.solid and b.solid:
                g = float(a.manifold.min_gap(b.manifold, TOL * 2))
            else:
                g = _bbox_gap(a.min, a.max, b.min, b.max)
            if g > TOL:
                continue
            adj[a.name].add(b.name)
            adj[b.name].add(a.name)
            vol = 0.0
            strict = np.all((LO[i] + 1e-6 < HI[j]) & (LO[j] + 1e-6 < HI[i]))
            if strict and a.solid and b.solid and bools < MAX_OVERLAP_BOOLS:
                bools += 1
                vol = float((a.manifold ^ b.manifold).volume())
            if vol > 1e-10:
                small = min(a.volume, b.volume) or 1e-12
                frac = vol / small
                overlaps.append((a.name, b.name, vol, frac))
                if frac > 0.98 and abs(a.volume - b.volume) / max(a.volume, b.volume) < 0.02:
                    warnings.append(f"{a.name} and {b.name} are DUPLICATES in the same spot (same shape overlapping 100%).")
                elif frac > 0.6:
                    warnings.append(f"{a.name} and {b.name} overlap a lot ({frac:.0%} of the smaller one is inside the other). "
                                    f"Misplaced? (fine if intended, e.g. a part sunk into another)")
            else:
                contacts.append((a.name, b.name))

    # ---- islands and support
    on_ground = {p.name for p in live if abs(p.min[1]) <= TOL or p.min[1] < 0}
    seen, islands = set(), []
    for p in live:
        if p.name in seen:
            continue
        stack, comp = [p.name], []
        seen.add(p.name)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        islands.append(comp)
    byname = {p.name: p for p in live}
    floating = []
    for comp in islands:
        supported = bool(set(comp) & on_ground)
        if (ground and not supported) or (not ground and len(islands) > 1):
            cl, ch = sc.bounds([byname[c] for c in comp])
            others = [q for q in live if q.name not in comp]
            near_txt = ""
            if others:
                q = min(others, key=lambda q: _bbox_gap(cl, ch, q.min, q.max))
                gg = min(_gap(byname[c], q) for c in comp[:20])
                near_txt = f"; nearest part '{q.name}' is {gg * 1000:.1f} mm away"
            what = "floats in the air" if ground else "is disconnected from the rest"
            label = comp[0] if len(comp) == 1 else f"[{', '.join(comp[:6])}{'...' if len(comp) > 6 else ''}]"
            floating.append(label)
            warnings.append(f"{label} {what} (lowest point y={cl[1]:.4f}{near_txt}). "
                            f"Snap it with .on(...)/.snap(...)/.ground(), or call ground_plane(False) if floating is intended.")

    # ---- mass and stability
    stab = None
    solids = [p for p in live if p.solid]
    if solids:
        cs = [_centroid(*p.mesh) for p in solids]
        tv = sum(v for _, v in cs)
        com = sum(c * v for c, v in cs) / tv if tv > 0 else (lo + hi) / 2
        if ground and on_ground:
            pts = np.vstack([p.mesh[0][p.mesh[0][:, 1] <= TOL * 2][:, [0, 2]] for p in live if p.name in on_ground])
            stab = dict(com=com, volume=tv)
            if len(pts) >= 3:
                try:
                    from scipy.spatial import ConvexHull, Delaunay
                    h = ConvexHull(pts)
                    hp = pts[h.vertices]
                    inside = Delaunay(hp).find_simplex(com[[0, 2]]) >= 0
                    stab["stable"] = bool(inside)
                    if not inside:
                        c2 = hp.mean(0)
                        d = com[[0, 2]] - c2
                        dirn = ("+x" if d[0] > 0 else "-x") if abs(d[0]) > abs(d[1]) else ("+z" if d[1] > 0 else "-z")
                        warnings.append(f"Would TIP OVER toward {dirn}: center of mass ({com[0]:.3f}, {com[2]:.3f}) is outside "
                                        f"the ground footprint. Widen the base or move weight.")
                except Exception:
                    stab["stable"] = None
            else:
                stab["stable"] = None
        else:
            stab = dict(com=com, volume=tv, stable=None)

    for m in sc.materials.values():
        if m.texture and not os.path.exists(m.texture):
            warnings.append(f"material '{m.name}' texture not found: {m.texture}")

    return dict(rows=rows, warnings=warnings, contacts=contacts, overlaps=overlaps, islands=islands,
                floating=floating, lo=lo, hi=hi, tris=sum(p.tris for p in parts), stab=stab, capped=capped,
                expects=list(sc.expects), groups={g.name: list(g.members) for g in sc.groups.values()})


def _gap(a, b):
    if a.solid and b.solid:
        d = _bbox_gap(a.min, a.max, b.min, b.max)
        return float(a.manifold.min_gap(b.manifold, d * 2 + 1e-3))
    return _bbox_gap(a.min, a.max, b.min, b.max)


def summary(an) -> dict:
    return {r["name"]: dict(size=[round(float(x), 5) for x in r["size"]], center=[round(float(x), 5) for x in r["center"]],
                            tris=int(r["tris"]), mat=r["mat"]) for r in an["rows"]}


def diff(prev: dict | None, cur: dict) -> list[str]:
    if not prev:
        return []
    out = []
    added = [k for k in cur if k not in prev]
    removed = [k for k in prev if k not in cur]
    if added:
        out.append("added: " + ", ".join(added))
    if removed:
        out.append("removed: " + ", ".join(removed))
    for k in cur:
        if k not in prev:
            continue
        a, b = prev[k], cur[k]
        bits = []
        for key, lab in (("size", "size"), ("center", "center")):
            if np.max(np.abs(np.subtract(a[key], b[key]))) > 5e-4:
                bits.append(f"{lab} {_v(a[key])} -> {_v(b[key])}")
        if a["mat"] != b["mat"]:
            bits.append(f"mat {a['mat']} -> {b['mat']}")
        if a["tris"] != b["tris"] and not bits:
            bits.append(f"tris {a['tris']} -> {b['tris']}")
        if bits:
            out.append(f"{k}: " + "; ".join(bits))
    return out


def _v(v):
    return "(" + ", ".join(f"{x:.4g}" for x in v) + ")"
