# modelz

3D modeling built for AI agents. Use it instead of Blender.

The agent writes **one Python script**. A single command builds it and returns everything at once:

- **The report**: printed to the terminal and saved as `report.md`. It lists every part's exact size, center, min and max in meters, plus triangle counts, contacts and overlaps between parts, parts floating in the air or below the ground, a tip-over check, `expect()` PASS/FAIL results, and what changed since the last build.
- **`sheet.png`**: 8 views (front, right, back, left, top, bottom and two 3/4 views) at one shared scale, with a meter grid and tick labels.
- **`parts.png`**: each part drawn in its own color and labeled with its name.
- **`model.glb`**: named nodes, groups, PBR materials, crease-aware normals and box-projected UVs. Add `export('x.obj')` for other formats (`.gltf`, `.obj`, `.stl`, `.ply`, `.off`, `.3mf`).

The agent never places vertices by hand. It works with named primitives, 2D profiles (extrude, revolve, sweep, loft), signed distance fields (SDF), booleans, and placement helpers like `on()` and `snap()` that use words such as `'top_front_left'`.

```bash
modelz api                 # the complete guide + API reference (one read is enough)
modelz new chair.py        # starter script
modelz build chair.py      # report + images + model.glb in chair.modelz/
modelz view chair.py --parts seat,leg_* --mode wire --views iso,front
modelz snap chair.py "v1" && modelz history chair.py && modelz restore chair.py 1
modelz mcp                 # MCP stdio server: modelz_build / modelz_view / modelz_api (images inline)
```

```python
from modelz import *
seat = box('seat', (0.45, 0.04, 0.45), bevel=0.004, mat='oak').to(y=0.45, anchor='top')
leg = box('leg_fl', (0.04, 0.41, 0.04), mat='oak').on(seat, side='bottom', at='front_left', inset=0.02)
mirror(leg, 'x'); mirror(['leg_fl', 'leg_fr'], 'z')
box('backrest', (0.45, 0.45, 0.03), mat='oak').on(seat, at='back')
group('chair', 'seat', 'leg_*', 'backrest')
expect('chair', on_ground=True)
```

**Conventions:** sizes are in meters. +Y is up, the front faces +Z, and right is +X. The ground is at y=0.

**Examples:** `examples/house.py` (a furnished house with an interior) and `examples/showcase.py` (every feature in one scene).

## Install

```bash
uv tool install --editable ~/Code/modelz      # puts `modelz` on PATH
```

Requires Python 3.12 or newer. The geometry engine is `manifold3d` (watertight booleans). Rendering uses `moderngl`, a headless OpenGL renderer. `trimesh` handles export, and `scikit-image` provides marching cubes for SDFs and outlines for text.

## Modelz.app (macOS)

```bash
app/build.sh --install     # builds dist/Modelz.app and copies it to /Applications
```

The app has its own Python 3.12 and modelz, pinned to `uv.lock`, so it needs nothing else installed. Its window shows:

- how many coding agents are running (omp, Claude Code, Codex, Gemini CLI, opencode, Cursor Agent, Aider, Goose, Amp), and what each one is working on: the session title or first prompt, plus the project folder;
- what each agent is doing with modelz: which script it is building now, and the last result (status, parts, triangles, errors) with a thumbnail of the sheet and links to the report, sheet, `model.glb` and script;
- modelz activity from the last 24 hours by agents that have since exited.

Every `modelz build/view/snap/restore` call, from the CLI or over MCP, writes a small record to `~/.modelz/activity/` (change the folder with `MODELZ_ACTIVITY_DIR`). Records older than 24 hours are deleted. **File → Build Script…** (⌘B) builds a script with the bundled modelz. **Modelz → Install Command Line Tool…** points `~/.local/bin/modelz` at the bundled copy; the old one is kept as `modelz.before-app`.

## MCP

```json
{"mcpServers": {"modelz": {"command": "modelz", "args": ["mcp"]}}}
```

## Tests

```bash
uv run pytest -q
```
