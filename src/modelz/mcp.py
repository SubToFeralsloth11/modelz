"""Minimal MCP (Model Context Protocol) stdio server: build/view return the report AND the images inline."""
from __future__ import annotations

import base64
import json
import os
import sys
import traceback

TOOLS = [
    {
        "name": "modelz_build",
        "description": ("Build a modelz 3D model script and get everything back at once: the full report (exact sizes, "
                        "positions, contacts, floating/overlap/tip-over warnings, expect() results, changes since last "
                        "build) plus images (8-view sheet with meter grid, labeled parts view). Pass `code` to write "
                        "the whole script to `path` first. Call modelz_api once for the API reference."),
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Script path, e.g. /abs/path/chair.py"},
            "code": {"type": "string", "description": "Optional full script; written to path before building."},
            "images": {"type": "string", "enum": ["all", "sheet", "parts", "none"], "default": "all"},
        }, "required": ["path"]},
    },
    {
        "name": "modelz_view",
        "description": "Render a close-up of some parts (or everything) in a chosen mode and views.",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string"},
            "parts": {"type": "array", "items": {"type": "string"}, "description": "Part names/patterns; empty = all"},
            "mode": {"type": "string", "enum": ["shaded", "parts", "normals", "wire", "xray"], "default": "shaded"},
            "views": {"type": "array", "items": {"type": "string"},
                      "description": "front back left right top bottom iso iso_back iso_left iso_low"},
            "size": {"type": "integer", "default": 512},
        }, "required": ["path"]},
    },
    {
        "name": "modelz_api",
        "description": "The complete modelz guide + API reference (conventions, recipes, every function). Read once.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _img(path):
    with open(path, "rb") as f:
        return {"type": "image", "data": base64.b64encode(f.read()).decode(), "mimeType": "image/png"}


def call(name, args):
    from . import runner
    from .activity import record_build, track
    from .api import reference
    if name == "modelz_api":
        return [{"type": "text", "text": reference()}], False
    path = os.path.abspath(os.path.expanduser(args["path"]))
    if name == "modelz_build":
        if args.get("code"):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(args["code"])
        if not os.path.exists(path):
            return [{"type": "text", "text": f"No such script: {path}. Pass `code` to create it."}], True
        with track("build", path) as rec:
            res = runner.build(path)
            record_build(rec, res)
        content = [{"type": "text", "text": res["report"]}]
        want = args.get("images", "all")
        for p in res["images"]:
            k = os.path.splitext(os.path.basename(p))[0]
            if want == "all" or want == k:
                content.append(_img(p))
        return content, not res["ok"]
    if name == "modelz_view":
        views = args.get("views") or ["iso", "front", "right", "top"]
        with track("view", path) as rec:
            imgs, err = runner.render_focus(path, parts=args.get("parts") or None, mode=args.get("mode", "shaded"),
                                            views=views, size=int(args.get("size", 512)))
            rec.update(ok=err is None, error=err, images=imgs)
        content = [{"type": "text", "text": ("script error: " + err + "\n" if err else "") + "\n".join(imgs)}]
        content += [_img(p) for p in imgs]
        return content, False
    return [{"type": "text", "text": f"unknown tool {name}"}], True


def serve():
    out = sys.stdout
    sys.stdout = sys.stderr  # keep stray prints off the protocol stream

    def send(msg):
        out.write(json.dumps(msg) + "\n")
        out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:
            continue  # notification
        try:
            if method == "initialize":
                from .api import GUIDE
                res = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                       "capabilities": {"tools": {}},
                       "serverInfo": {"name": "modelz", "version": "0.1.0"},
                       "instructions": GUIDE}
            elif method == "tools/list":
                res = {"tools": TOOLS}
            elif method == "tools/call":
                content, is_err = call(params["name"], params.get("arguments") or {})
                res = {"content": content, "isError": is_err}
            elif method == "ping":
                res = {}
            else:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}})
                continue
            send({"jsonrpc": "2.0", "id": mid, "result": res})
        except Exception as e:
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"}],
                "isError": True}})
