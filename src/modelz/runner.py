"""Build a model script: run it, analyze, render, export, write one report."""
from __future__ import annotations

import contextlib
import io
import json
import os
import time
import traceback

import numpy as np

from . import core

SHEET_VIEWS = ("front", "right", "back", "left", "top", "bottom", "iso", "iso_back")
PARTS_VIEWS = ("iso", "front", "right", "top")


def out_dir_for(path: str) -> str:
    base = os.path.splitext(os.path.abspath(path))[0]
    return base + ".modelz"


def _cap(items, n, sep="; "):
    return sep.join(items[:n]) + (f"{sep}... and {len(items) - n} more" if len(items) > n else "")


def run_script(path: str):
    """Execute a model script in a fresh scene. Returns (scene, printed_output, error_text|None, seconds)."""
    import modelz
    path = os.path.abspath(path)
    sc = core.reset()
    ns = {k: getattr(modelz, k) for k in modelz.__all__}
    ns.update(__name__="__modelz__", __file__=path)
    buf = io.StringIO()
    err = None
    t0 = time.time()
    cwd = os.getcwd()
    try:
        with open(path) as f:
            src = f.read()
        os.chdir(os.path.dirname(path))
        with contextlib.redirect_stdout(buf):
            exec(compile(src, path, "exec"), ns)
    except SyntaxError as e:
        err = f"SyntaxError at line {e.lineno}: {e.msg}\n    {(e.text or '').rstrip()}"
    except Exception as e:  # report the script line that failed, not modelz internals
        tb = traceback.extract_tb(e.__traceback__)
        mine = [fr for fr in tb if os.path.abspath(fr.filename) == path]
        where = f"line {mine[-1].lineno}: {mine[-1].line}" if mine else "(inside modelz)"
        kind = "" if isinstance(e, core.ModelzError) else f"{type(e).__name__}: "
        err = f"{where}\n  {kind}{e}"
        if not isinstance(e, core.ModelzError):
            last = tb[-1]
            if os.path.abspath(last.filename) != path:  # raised below the script: say where
                err += f"\n  (raised in {os.path.basename(last.filename)}:{last.lineno} {last.name}: {last.line})"
    finally:
        os.chdir(cwd)
    return sc, buf.getvalue(), err, time.time() - t0


def _f(v, n=4):
    return "(" + ", ".join(f"{x:.{n}f}" for x in v) + ")"


def _dims(v):
    return " x ".join(f"{x:.4f}" for x in v)


def render_views(sc, out, spec_list):
    from .render import GPUScene, sheet
    paths = []
    gs_all = GPUScene(list(sc.parts.values()), sc.materials)
    try:
        for spec in spec_list:
            parts = spec.get("parts")
            gs = gs_all if not parts else GPUScene([sc.parts[n] for n in parts if n in sc.parts], sc.materials)
            if not gs.n:
                continue
            views = spec["views"]
            cols = min(len(views), spec.get("cols") or (4 if len(views) >= 4 and len(views) != 6 else (3 if len(views) == 6 else len(views))))
            img = sheet(gs, views, cols, spec.get("size", 400), mode=spec.get("mode", "shaded"),
                        labels=spec.get("labels", spec.get("mode") == "parts"), ground=sc.settings.get("ground", True),
                        refs=spec.get("refs", ()), shared=spec.get("shared", False))
            p = os.path.join(out, spec["name"] + ".png")
            img.save(p, optimize=True)
            paths.append(p)
            if gs is not gs_all:
                gs.release()
    finally:
        gs_all.release()
    return paths


def build(path: str, render=True, export=True, extra_views=()):
    """Full build. Returns dict(ok, report, report_path, images, out)."""
    from .check import analyze, diff, summary
    path = os.path.abspath(path)
    out = out_dir_for(path)
    os.makedirs(out, exist_ok=True)
    sc, printed, err, t_run = run_script(path)
    t1 = time.time()
    an = analyze(sc)
    t_an = time.time() - t1
    images, exported = [], []
    t2 = time.time()
    has_geo = any(not p.empty for p in sc.parts.values())
    if render and has_geo:
        specs = [dict(name="sheet", views=SHEET_VIEWS, mode="shaded", size=400, cols=4, refs=sc.references, shared=True),
                 dict(name="parts", views=PARTS_VIEWS, mode="parts", size=480, cols=2, labels=True)]
        specs += [dict(name=v["name"], views=v["views"], mode=v["mode"], size=v["size"], parts=v["parts"],
                       labels=v["mode"] == "parts") for v in sc.views]
        specs += list(extra_views)
        try:
            images = render_views(sc, out, specs)
        except Exception as e:
            an["warnings"].append(f"Rendering failed: {type(e).__name__}: {e}")
    t_render = time.time() - t2
    if export and has_geo:
        from .export import export_scene
        for target in [os.path.join(out, "model.glb")] + sc.exports:
            try:
                exported.append(export_scene(sc, target))
            except Exception as e:
                an["warnings"].append(f"Export to {target} failed: {type(e).__name__}: {e}")
    cur = summary(an)
    last_path = os.path.join(out, "last.json")
    prev = None
    if os.path.exists(last_path):
        try:
            prev = json.load(open(last_path))
        except Exception:
            prev = None
    changes = diff(prev, cur)
    if not err:
        json.dump(cur, open(last_path, "w"))
    report = format_report(path, sc, an, printed, err, changes, images, exported,
                           dict(run=t_run, check=t_an, render=t_render))
    rp = os.path.join(out, "report.md")
    with open(rp, "w") as f:
        f.write(report)
    return dict(ok=err is None, report=report, report_path=rp, images=images, out=out, exported=exported,
                warnings=len(an["warnings"]), failed=sum(1 for e in an["expects"] if not e[1]),
                status=report.split("STATUS: ", 1)[1].split("\n", 1)[0], parts=len(an["rows"]), tris=int(an["tris"]),
                error=err)


def format_report(path, sc, an, printed, err, changes, images, exported, times) -> str:
    L = []
    nw = len(an["warnings"])
    nf = sum(1 for e in an["expects"] if not e[1])
    status = "ERROR" if err else ("OK" if not nw and not nf else f"{nw} WARNING(S)" + (f", {nf} EXPECT FAILED" if nf else ""))
    L.append(f"# modelz: {os.path.basename(path)}   STATUS: {status}")
    L.append(f"units m | +Y up | front=+Z | right=+X | ground y=0 {'on' if sc.settings.get('ground', True) else 'off'}"
             f" | built in {times['run']:.2f}s, checks {times['check']:.2f}s, render {times['render']:.2f}s")
    if err:
        L += ["", "## ERROR (script stopped here; everything below is the scene up to this point)", err]
    if images:
        L += ["", "## Images (open these to see the model)"]
        desc = {"sheet": "8 views, same scale, grid + tick labels in meters, red = inside/back faces visible",
                "parts": "every part in its own color with its name"}
        for p in images:
            k = os.path.splitext(os.path.basename(p))[0]
            L.append(f"- {p}  ({desc.get(k, 'extra view')})")
    if exported:
        L.append("exported: " + ", ".join(exported))
    if changes:
        L += ["", "## Changes since last build"] + [f"- {c}" for c in changes]
    if an["warnings"]:
        L += ["", "## Warnings (fix these)"] + [f"- {w}" for w in an["warnings"]]
    if an["expects"]:
        L += ["", "## Expectations"] + [f"- {'PASS' if ok else 'FAIL'} {lab}: {det}" for lab, ok, det in an["expects"]]
    lo, hi = an["lo"], an["hi"]
    L += ["", "## Scene",
          f"parts {len(an['rows'])} | tris {an['tris']:,} | bbox min {_f(lo)} max {_f(hi)} | size {_dims(hi - lo)}"]
    st = an["stab"]
    if st:
        s = {True: "stable on ground", False: "TIPS OVER", None: "n/a"}[st.get("stable")]
        L.append(f"solid volume {st['volume'] * 1000:.3f} L | center of mass {_f(st['com'], 3)} | {s}")
    if an["groups"]:
        L.append("groups: " + "; ".join(f"{g}=[{', '.join(m)}]" for g, m in an["groups"].items()))
    L += ["", "## Parts", "name | mat | size x*y*z (m) | center | min | max | tris | notes", "---|---|---|---|---|---|---|---"]
    for r in an["rows"]:
        notes = list(r["flags"])
        if r.get("volume") is None and r["tris"]:
            notes.append("open mesh")
        L.append(f"{r['name']} | {r['mat']} | {_dims(r['size'])} | {_f(r['center'])} | {_f(r['min'])} | {_f(r['max'])} | "
                 f"{r['tris']} | {', '.join(notes)}")
    if an["contacts"] or an["overlaps"]:
        L += ["", "## Contacts"]
        if an["contacts"]:
            L.append("touching: " + _cap([f"{a}-{b}" for a, b in an["contacts"]], 60))
        if an["overlaps"]:
            ov = sorted(an["overlaps"], key=lambda o: -o[3])
            L.append("interpenetrating (biggest first): " + _cap([f"{a}-{b} {v * 1e6:.2f} cm^3 ({fr:.0%})" for a, b, v, fr in ov], 30))
    if len(an["islands"]) > 1:
        multi = [c for c in an["islands"] if len(c) > 1]
        single = len(an["islands"]) - len(multi)
        L.append(f"connected islands: {len(an['islands'])} ({single} standalone parts)" +
                 ("; multi-part: " + " | ".join(_cap(c, 8, ", ") for c in multi[:20]) if multi else ""))
    if an["capped"]:
        L.append("(contact check limited to the first 2000 nearby pairs)")
    if sc.references:
        L += ["", "## Reference match"]
        for r in sc.references:
            if "iou" in r:
                L.append(f"- {r['view']}: silhouette IoU {r['iou']:.3f} (1.0 = perfect) | reference not covered by model "
                         f"{r['ref_only']:.0%} | model outside reference {r['model_only']:.0%}")
            else:
                L.append(f"- {r['view']}: not scored (that view isn't an orthographic sheet tile)")
    if printed.strip():
        out = printed.strip()
        if len(out) > 6000:
            out = out[:6000] + "\n...(print output truncated)"
        L += ["", "## Script output", out]
    return "\n".join(L) + "\n"


def render_focus(path, parts=None, mode="shaded", views=("iso", "front", "right", "top"), size=512, name="focus"):
    """Rebuild then render extra images of some parts. Returns (image paths, error)."""
    sc, _, err, _ = run_script(path)
    out = out_dir_for(path)
    os.makedirs(out, exist_ok=True)
    names = None
    if parts:
        from .ops import parts_of
        names = [p.name for p in parts_of(*parts)]
    imgs = render_views(sc, out, [dict(name=name, views=tuple(views), mode=mode, size=size, parts=names,
                                       labels=mode == "parts")])
    return imgs, err


def snapshot(path, label=""):
    import shutil
    out = out_dir_for(path)
    hist = os.path.join(out, "history")
    os.makedirs(hist, exist_ok=True)
    n = len([f for f in os.listdir(hist) if f.endswith(".py")]) + 1
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in label)[:40]
    dst = os.path.join(hist, f"{n:03d}{'-' + safe if safe else ''}.py")
    shutil.copy(path, dst)
    sheet = os.path.join(out, "sheet.png")
    if os.path.exists(sheet):
        shutil.copy(sheet, dst[:-3] + ".png")
    return dst


def history(path):
    hist = os.path.join(out_dir_for(path), "history")
    if not os.path.isdir(hist):
        return []
    return sorted(os.path.join(hist, f) for f in os.listdir(hist) if f.endswith(".py"))


def restore(path, n):
    import shutil
    for h in history(path):
        if os.path.basename(h).startswith(f"{int(n):03d}"):
            shutil.copy(h, path)
            return h
    raise SystemExit(f"No snapshot {n}. Use: modelz history {path}")


