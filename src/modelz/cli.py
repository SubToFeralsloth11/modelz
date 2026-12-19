"""modelz command line. Every command prints everything you need; no extra files to hunt for."""
from __future__ import annotations

import argparse
import os
import sys

TEMPLATE = '''from modelz import *
# modelz script. Units: meters | +Y up | front = +Z | right = +X | ground y = 0.
# Build:  modelz build {name}    Reference: modelz api

table_top = box("table_top", (1.2, 0.04, 0.7), bevel=0.005, mat="oak").to(y=0.75, anchor="top")
leg = box("leg_fl", (0.05, 0.71, 0.05), mat="oak").on(table_top, side="bottom", at="front_left", inset=0.04)
mirror(leg, "x")                      # leg_fr
mirror(["leg_fl", "leg_fr"], "z")     # leg_bl, leg_br
group("table", "table_top", "leg_*")

expect("table", on_ground=True, size=(1.2, 0.75, 0.7))
'''


def main(argv=None):
    ap = argparse.ArgumentParser(prog="modelz", description="3D modeling for AI agents. Start with: modelz api")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="run script -> report + images + model.glb")
    b.add_argument("file")
    b.add_argument("--no-render", action="store_true", help="numbers only (faster)")
    b.add_argument("--no-export", action="store_true")
    v = sub.add_parser("view", help="extra render of some parts / modes / views")
    v.add_argument("file")
    v.add_argument("--parts", default="", help="comma list of part names or patterns")
    v.add_argument("--mode", default="shaded", choices=["shaded", "parts", "normals", "wire", "xray"])
    v.add_argument("--views", default="iso,front,right,top")
    v.add_argument("--size", type=int, default=512)
    v.add_argument("--name", default="focus")
    n = sub.add_parser("new", help="create a starter script")
    n.add_argument("file")
    sub.add_parser("api", help="print the complete guide + API reference")
    s = sub.add_parser("snap", help="save a snapshot of the script (+ sheet image)")
    s.add_argument("file")
    s.add_argument("label", nargs="?", default="")
    h = sub.add_parser("history", help="list snapshots")
    h.add_argument("file")
    r = sub.add_parser("restore", help="restore snapshot N over the script")
    r.add_argument("file")
    r.add_argument("n", type=int)
    sub.add_parser("mcp", help="run the MCP stdio server")
    a = ap.parse_args(argv)

    if a.cmd == "api":
        from .api import reference
        print(reference())
        return 0
    if a.cmd == "mcp":
        from .mcp import serve
        serve()
        return 0
    if a.cmd == "new":
        if os.path.exists(a.file):
            print(f"{a.file} already exists; not overwriting.")
            return 1
        with open(a.file, "w") as f:
            f.write(TEMPLATE.format(name=a.file))
        print(f"created {os.path.abspath(a.file)}\nnext: modelz build {a.file}")
        return 0
    from . import runner
    from .activity import record_build, track
    if not os.path.exists(a.file):
        print(f"No such file: {os.path.abspath(a.file)}. Create one with: modelz new {a.file}")
        return 1
    if a.cmd == "history":
        print("\n".join(runner.history(a.file)) or "no snapshots yet")
        return 0
    with track(a.cmd, a.file) as rec:
        if a.cmd == "build":
            res = runner.build(a.file, render=not a.no_render, export=not a.no_export)
            record_build(rec, res)
            print(res["report"], end="")
            return 0 if res["ok"] else 1
        if a.cmd == "view":
            parts = [p for p in a.parts.split(",") if p] or None
            imgs, err = runner.render_focus(a.file, parts, a.mode, tuple(a.views.split(",")), a.size, a.name)
            rec.update(ok=err is None, error=err, images=imgs)
            if err:
                print("script error:", err)
            print("\n".join(imgs))
            return 0
        if a.cmd == "snap":
            print(runner.snapshot(a.file, a.label))
            rec["ok"] = True
            return 0
        if a.cmd == "restore":
            print("restored", runner.restore(a.file, a.n))
            rec["ok"] = True
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
