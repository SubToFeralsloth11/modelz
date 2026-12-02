"""The complete reference an AI needs, printed by `modelz api` (generated from the code, so it never drifts)."""
from __future__ import annotations

import inspect

GUIDE = """\
# modelz: 3D modeling for AI agents (use this instead of Blender)

You write ONE Python script. `modelz build model.py` runs it and gives you, in one go:
  report (printed + <name>.modelz/report.md): every part's exact size/center/min/max, tris, contacts,
          overlaps, floating parts, tip-over check, your expect() PASS/FAIL, changes since last build
  sheet.png: 8 views (front right back left top bottom + two 3/4) at ONE shared scale, meter grid with tick labels
  parts.png: every part in its own color, labeled with its name
  model.glb: export with named nodes, groups, PBR materials (plus anything passed to export())
Loop: write script -> build -> read report + look at sheet.png/parts.png -> fix -> build again.
Never hand-place vertices; build from named primitives, profiles, booleans and placement helpers.

## Conventions (fixed, no exceptions)
- Units: meters. Real sizes: door 0.9 x 2.1 m, chair seat height 0.45 m, table 0.75 m, mug 0.1 m tall.
- Axes: +Y up, front faces +Z (the "front" view looks at it from +Z), right = +X. Ground is y=0.
- Every shape is created CENTERED on the origin unless you pass at=(x, y, z) (= its center).
  Exceptions that keep your coordinates: extrude/revolve (unless center=True), sweep/loft/heightmap/mesh.
- Every part has a unique name (first argument). Refer to parts by object or by name string.
- Anchors = bounding-box points named by words joined with _: center, top, bottom, left, right, front,
  back, e.g. 'bottom', 'top_front_left'. Also '+y', '-x', etc.
- Angles in degrees. rotate(x, y, z) applies X then Y then Z.
- All Part methods return the part, so chain: box('a', (1, 1, 1)).on('table').rotate(y=30)

## Minimal example (a chair)
    from modelz import *
    seat = box('seat', (0.45, 0.04, 0.45), bevel=0.004, mat='oak').to(y=0.45, anchor='top')
    leg = box('leg_fl', (0.04, 0.41, 0.04), mat='oak').on(seat, side='bottom', at='front_left', inset=0.02)
    mirror(leg, 'x')                    # -> leg_fr   (names swap l/r, f/b, left/right, front/back)
    mirror(['leg_fl', 'leg_fr'], 'z')   # -> leg_bl, leg_br
    back = box('backrest', (0.45, 0.45, 0.03), mat='oak').on(seat, side='top', at='back')
    group('chair', 'seat', 'leg_*', 'backrest')
    expect('chair', on_ground=True); expect('seat', size=(0.45, 0.04, 0.45))

## Placement cheat sheet
    p.move(x, y, z)                     relative offset
    p.to(x=.., y=.., z=.., anchor=..)   put an anchor at absolute coords (omitted axes unchanged)
    p.ground()                          bottom on y=0
    p.on(other, side='top', at='center', inset=0, gap=0)   sit on a face of other (most useful!)
    p.snap('left', to=other, at='right', offset=(0, 0, 0), axes='xyz')  glue anchor to anchor (or to a point);
                                        axes='z' moves only along z (keeps height and x)
    p.rotate(y=45, about='center'|'bottom'|(x, y, z));  p.scale(2) / p.scale((1, 2, 1));  p.resize(y=0.9)
    p.anchor('top_front_left') -> world point on the WORLD box;  p.size, p.center, p.min, p.max -> numpy (x, y, z)
    p.point('right_front', offset=(-0.07, 0, 0)) -> point on the part's OWN box, follows its rotations
                                        (offset in the part's own axes): knob.snap('center', to=door.point('right_front'))

## Modeling recipes
- Holes/windows/doors: make a box tool where the hole goes, then cut(wall, tool).
- Rooms/buildings: extrude(floor_plan, depth=height, plane='xz') then shell(room, 0.2, open='top'),
  or build walls as boxes; cut door/window openings; floors with box; stairs('st', steps, size).
- Turned objects (vase, bottle, lamp, wheel, column): revolve('vase', [(r, y), ...]) with spline() profile.
- Pipes, rails, cables, handles, frames: sweep('rail', circle2d(0.01), spline(points)).
- Organic (creatures, rocks, blobs, characters): sdf('blob', lambda x, y, z: smin(sd_sphere(...), ...), bounds)
  or build blocky then smooth(part, levels, sharp=180) (smooth interpolates the corners, so the shape
  bulges outward between them; check the new size in the report). loft() for hulls/bodies from cross-sections.
- Terrain: heightmap('land', lambda x, z: 0.3*np.sin(x)*np.cos(z), size=(20, 20)).
- Rounded edges: bevel= on box/cylinder (cheap) or round_edges(part, r) (any solid, slower).
- Repetition: array(part, n, step), radial(part, n), mirror(part, 'x').
- High detail is fine: quality(128) for smoother round shapes; detail()/subdivide() before bend/twist/taper/warp.
- Write intent as expect(...) so the report tells you immediately when something is off.
- Use print(info()) / print(gap('a','b')) / print(section('a', 'y', 0.5)) for any extra numbers.
- view('handle', mode='normals') adds a close-up image; reference('front', 'ref.png', height=2.0) overlays
  a reference image and scores silhouette match (IoU) in the report.

## Commands
    modelz new model.py            starter script
    modelz build model.py          run + report + images + model.glb   (--no-render for numbers only)
    modelz view model.py --parts handle,door --mode wire --views iso,front
    modelz snap model.py "label" / modelz history model.py / modelz restore model.py 3
    modelz api                     this reference
    modelz mcp                     MCP stdio server (tools: modelz_build, modelz_view, modelz_api)
Render modes: shaded | parts | normals (magenta = back faces) | wire | xray.
Views: front back left right top bottom iso iso_back iso_left iso_low.
"""

SECTIONS = [
    ("Shapes (name first; return Part)", ["box", "cylinder", "cone", "sphere", "hemisphere", "torus", "capsule",
                                          "tube", "wedge", "stairs", "extrude", "revolve", "sweep", "loft",
                                          "heightmap", "sdf", "text", "mesh", "load"]),
    ("2D profiles and curves (return point lists)", ["rect2d", "circle2d", "ellipse2d", "ngon2d", "star2d", "arc2d",
                                                     "bezier", "spline", "offset2d"]),
    ("SDF building blocks (for sdf(); p = (x, y, z) numpy arrays)", ["sd_sphere", "sd_box", "sd_capsule",
                                                                     "sd_cylinder", "sd_torus", "sd_ellipsoid",
                                                                     "smin", "smax"]),
    ("Booleans", ["cut", "join", "intersect", "hull"]),
    ("Copies and patterns", ["copy", "mirror", "array", "radial"]),
    ("Shaping and detail", ["smooth", "subdivide", "detail", "decimate", "round_edges", "offset", "shell", "bend",
                            "twist", "taper", "warp", "trim", "split", "pieces", "repair"]),
    ("Organization and materials", ["group", "select", "get", "material", "quality", "ground_plane"]),
    ("Queries (return values; print them)", ["info", "gap", "overlap", "distance", "section", "raycast",
                                             "parts_of"]),
    ("Intent, images, export", ["expect", "view", "reference", "export"]),
]

PART_METHODS = ["move", "to", "ground", "on", "snap", "rotate", "scale", "resize", "anchor", "point", "material",
                "copy", "rename", "delete"]


def _sig(fn, name=None):
    s = str(inspect.signature(fn)).replace("self, ", "").replace("(self)", "()")
    doc = inspect.getdoc(fn) or ""
    return f"{name or fn.__name__}{s}\n      " + doc.replace("\n", "\n      ")


def reference() -> str:
    import modelz
    from modelz.core import Part
    out = [GUIDE, "## Full API"]
    for title, names in SECTIONS:
        out.append(f"\n### {title}")
        for n in names:
            out.append("  " + _sig(getattr(modelz, n)))
    out.append("\n### Part / Group methods (chainable)")
    for n in PART_METHODS:
        out.append("  ." + _sig(getattr(Part, n)))
    out.append("  properties: .name .size .center .min .max .tris .volume .mat .solid .mesh (V, F) .manifold")
    from modelz.core import PRESETS
    out.append("\n### Material presets\n  " + ", ".join(PRESETS) + "\n  (or any color: mat='#aa5533', or define material(...))")
    return "\n".join(out) + "\n"
