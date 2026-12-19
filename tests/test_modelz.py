import json
import os
import subprocess
import sys
import tempfile
import textwrap

os.environ["MODELZ_ACTIVITY_DIR"] = tempfile.mkdtemp(prefix="modelz-activity-")  # keep tests out of ~/.modelz

import numpy as np
import pytest
import trimesh

import modelz as mz
from modelz import activity, cli, runner
from modelz.check import analyze


@pytest.fixture(autouse=True)
def fresh():
    mz.reset()
    yield


def close(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol)


# ---------------------------------------------------------------- placement


def test_on_corner_inset_puts_leg_under_corner():
    seat = mz.box("seat", (0.4, 0.04, 0.4)).to(y=0.45, anchor="top")
    leg = mz.box("leg", (0.04, 0.41, 0.04)).on(seat, side="bottom", at="front_left", inset=0.02)
    assert close(leg.max[1], seat.min[1])
    assert close(leg.min[0], seat.min[0] + 0.02)
    assert close(leg.max[2], seat.max[2] - 0.02)


def test_snap_axes_restricts_motion():
    a = mz.box("a", (1, 1, 1)).to(x=5, y=3, z=0)
    b = mz.box("b", (1, 1, 1))
    b.snap("front", to=a, at="back", axes="z")
    assert close(b.center[:2], (0, 0))
    assert close(b.max[2], a.min[2])


def test_point_follows_rotation_but_anchor_does_not():
    door = mz.box("door", (1.0, 2.0, 0.05)).ground()
    door.rotate(y=90, about="left_back")
    p = door.point("right")
    # after 90 deg about +Y the door's own +x edge points to world -z
    assert close(p[0], door.point("left")[0], 1e-6)
    assert p[2] < door.point("left")[2] - 0.9
    assert not close(door.anchor("right"), p)


def test_mirror_names_swap_side_tokens():
    mz.box("leg_fl", (0.1, 0.1, 0.1)).to(x=-1, z=1)
    r = mz.mirror("leg_fl", "x")
    assert r.name == "leg_fr" and close(r.center[0], 1)
    back = mz.mirror(["leg_fl", "leg_fr"], "z")
    assert sorted(p.name for p in back) == ["leg_bl", "leg_br"]
    mz.box("thing", (0.1, 0.1, 0.1)).to(x=1)
    assert mz.mirror("thing", "x").name == "thing_m"


def test_duplicate_name_is_an_error():
    mz.box("a")
    with pytest.raises(mz.ModelzError, match="already exists"):
        mz.box("a")


def test_unknown_name_suggests_close_match():
    mz.box("table_top")
    with pytest.raises(mz.ModelzError, match="Did you mean: table_top"):
        mz.get("tabel_top")


# ---------------------------------------------------------------- geometry ops


def test_cut_removes_volume_and_consumes_tools():
    wall = mz.box("wall", (2, 2, 0.2))
    mz.box("hole", (1, 1, 1))
    mz.cut(wall, "hole")
    assert "hole" not in mz.scene().parts
    assert wall.volume == pytest.approx(2 * 2 * 0.2 - 1 * 1 * 0.2, rel=1e-6)


def test_cut_that_misses_warns():
    wall = mz.box("wall", (1, 1, 1))
    mz.box("far", (0.1, 0.1, 0.1)).to(x=10)
    mz.cut(wall, "far")
    assert any("removed nothing" in w for w in mz.scene().warnings)


def test_shell_open_top_and_bottom_leaves_only_walls():
    w = mz.box("walls", (4, 3, 2))
    mz.shell(w, 0.1, open=("top", "bottom"))
    assert w.volume == pytest.approx(3 * (4 * 2 - 3.8 * 1.8), rel=1e-4)
    assert close(w.size, (4, 3, 2), 1e-4)


@pytest.mark.parametrize("make", [
    lambda: mz.sweep("s", mz.circle2d(0.02, 12), mz.spline([(0, 0, 0), (0.3, 0.2, 0), (0.5, 0.2, 0.3)], 30)),
    lambda: mz.sweep("ring", mz.circle2d(0.02, 12), [(0.3 * np.cos(t), 0, 0.3 * np.sin(t))
                                                     for t in np.linspace(0, 2 * np.pi, 40, endpoint=False)], closed=True),
    lambda: mz.loft("l", [(0, mz.rect2d(0.4, 0.4)), (0.5, mz.circle2d(0.1)), (0.8, mz.circle2d(0.15))]),
    lambda: mz.sdf("b", lambda x, y, z: mz.smin(mz.sd_sphere((x, y, z), (0, 0, 0), 0.2),
                                                mz.sd_sphere((x, y, z), (0.25, 0, 0), 0.15), 0.05),
                   ((-0.3, -0.3, -0.3), (0.5, 0.3, 0.3))),
    lambda: mz.text("t", "Hi", height=0.1, depth=0.02),
    lambda: mz.heightmap("h", lambda x, z: 0.1 * np.sin(x * 3), size=(2, 2), res=20),
    lambda: mz.revolve("v", [(0, 0), (0.1, 0), (0.12, 0.2), (0, 0.2)]),
    lambda: mz.stairs("st", 5, (1, 1, 1.5)),
])
def test_constructors_make_watertight_solids(make):
    p = make()
    assert p.solid and p.volume > 0 and not p.empty


def test_sdf_touching_bounds_is_reported():
    with pytest.raises(mz.ModelzError, match="enlarge bounds"):
        mz.sdf("b", lambda x, y, z: mz.sd_sphere((x, y, z), (0, 0, 0), 1.0), ((-0.5,) * 3, (0.5,) * 3))


def test_bend_keeps_solid_and_curves_upward():
    bar = mz.box("bar", (1, 0.05, 0.05))
    mz.bend(bar, 90, along="x", toward="y")
    assert bar.solid and bar.size[1] > 0.5


# ---------------------------------------------------------------- analysis


def test_floating_part_is_flagged_with_gap():
    mz.box("table", (1, 0.8, 1)).ground()
    mz.box("cup", (0.1, 0.1, 0.1)).on("table", gap=0.002)
    an = analyze(mz.scene())
    msg = [w for w in an["warnings"] if w.startswith("cup floats")]
    assert msg and "2.0 mm" in msg[0]


def test_resting_part_is_not_flagged():
    mz.box("table", (1, 0.8, 1)).ground()
    mz.box("cup", (0.1, 0.1, 0.1)).on("table")
    an = analyze(mz.scene())
    assert not [w for w in an["warnings"] if "floats" in w]
    assert ("table", "cup") in an["contacts"]


def test_below_ground_and_duplicate_and_tipping():
    mz.box("a", (1, 1, 1)).to(y=0.4)
    mz.box("b", (1, 1, 1)).to(y=0.4)
    an = analyze(mz.scene())
    txt = "\n".join(an["warnings"])
    assert "below the ground" in txt and "DUPLICATES" in txt
    mz.reset()
    mz.box("post", (0.05, 1, 0.05)).ground()
    mz.box("arm", (2, 0.05, 0.05)).on("post", at="left")
    an = analyze(mz.scene())
    assert an["stab"]["stable"] is False


def test_expect_records_pass_and_fail():
    mz.box("seat", (0.45, 0.04, 0.45)).ground()
    mz.expect("seat", size=(0.45, 0.04, 0.45), on_ground=True)
    mz.expect("seat", size=(None, 0.9, None))
    res = [ok for _, ok, _ in mz.scene().expects]
    assert res == [True, True, False]


# ---------------------------------------------------------------- end to end


def _script(tmp_path, body):
    p = tmp_path / "m.py"
    p.write_text("from modelz import *\n" + textwrap.dedent(body))
    return str(p)


def test_build_writes_report_images_and_named_glb(tmp_path):
    path = _script(tmp_path, """
        seat = box('seat', (0.45, 0.04, 0.45), mat='oak').to(y=0.45, anchor='top')
        box('leg_fl', (0.04, 0.41, 0.04), mat='oak').on(seat, side='bottom', at='front_left')
        mirror('leg_fl', 'x')
        mirror(['leg_fl', 'leg_fr'], 'z')
        group('chair', 'seat', 'leg_*')
        print('hello from script')
        export('chair.obj')
    """)
    res = runner.build(path)
    assert res["ok"]
    rep = res["report"]
    assert "STATUS: OK" in rep and "hello from script" in rep and "| oak |" in rep
    for name in ("sheet.png", "parts.png", "model.glb", "report.md"):
        assert os.path.exists(os.path.join(res["out"], name))
    assert os.path.exists(tmp_path / "chair.obj")
    sc = trimesh.load(os.path.join(res["out"], "model.glb"))
    assert {"seat", "leg_fl"} <= set(sc.graph.nodes)
    assert sc.graph.transforms.parents["seat"] == "chair"


def test_glb_color_factors_are_linear(tmp_path):
    """Hex colors are sRGB; glTF baseColorFactor must be linear or viewers show them washed out."""
    import struct
    from modelz.export import export_scene
    from modelz.core import scene
    mz.material('wood', color='#6b4226', emissive='#808080')
    mz.box('a', (1, 1, 1), mat='wood')
    out = export_scene(scene(), str(tmp_path / "m.glb"))
    blob = open(out, "rb").read()
    gltf = json.loads(blob[20:20 + struct.unpack("<I", blob[12:16])[0]])
    m = next(m for m in gltf["materials"] if m["name"] == "wood")
    assert m["pbrMetallicRoughness"]["baseColorFactor"][:3] == pytest.approx([0.147, 0.054, 0.019], abs=0.004)
    assert m["emissiveFactor"] == pytest.approx([0.216] * 3, abs=0.004)


def test_build_reports_script_error_line(tmp_path):
    path = _script(tmp_path, """
        box('a', (1, 1, 1))
        box('b', (1, 1, 1)).on('nope')
    """)
    res = runner.build(path, render=False)
    assert not res["ok"]
    assert "STATUS: ERROR" in res["report"] and "line 4: box('b'" in res["report"]
    assert "No part named 'nope'" in res["report"]


def test_second_build_lists_changes(tmp_path):
    path = _script(tmp_path, "box('a', (1, 1, 1)).ground()\n")
    runner.build(path, render=False, export=False)
    with open(path, "a") as f:
        f.write("get('a').resize(y=2).ground()\nbox('b', (1, 1, 1)).on('a')\n")
    rep = runner.build(path, render=False, export=False)["report"]
    assert "added: b" in rep and "a: size (1, 1, 1) -> (1, 2, 1)" in rep


def test_reference_overlay_scores_iou(tmp_path):
    from PIL import Image
    img = Image.new("RGB", (100, 200), "white")
    img.paste((0, 0, 0), (0, 0, 100, 200))  # solid 0.5 x 1.0 m rectangle
    img.save(tmp_path / "ref.png")
    path = _script(tmp_path, """
        box('slab', (0.5, 1.0, 0.2)).ground()
        reference('front', 'ref.png', height=1.0)
    """)
    rep = runner.build(path, export=False)["report"]
    iou = float(rep.split("silhouette IoU ")[1].split()[0])
    assert iou > 0.95


def test_mcp_server_build_returns_report_and_images(tmp_path):
    path = _script(tmp_path, "box('a', (1, 1, 1)).ground()\n")
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "modelz_build", "arguments": {"path": path}}},
    ]
    out = subprocess.run([sys.executable, "-m", "modelz.cli", "mcp"], input="\n".join(json.dumps(m) for m in msgs) + "\n",
                         capture_output=True, text=True, timeout=120).stdout
    replies = {r["id"]: r for r in map(json.loads, out.splitlines())}
    assert replies[1]["result"]["serverInfo"]["name"] == "modelz"
    assert {t["name"] for t in replies[2]["result"]["tools"]} == {"modelz_build", "modelz_view", "modelz_api"}
    content = replies[3]["result"]["content"]
    assert "STATUS: OK" in content[0]["text"]
    assert [c["type"] for c in content[1:]] == ["image", "image"]


# ---------------------------------------------------------------- activity log (read by Modelz.app)


@pytest.mark.parametrize("args,kind", [
    ("omp", "omp"), ("/opt/homebrew/bin/claude --resume", "claude"),
    ("node /usr/local/lib/node_modules/@anthropic-ai/claude-code/cli.js", "claude"),
    ("node /usr/local/bin/codex exec", "codex"), ("/usr/bin/python3 /usr/local/bin/aider", "aider"),
    ("/bin/zsh -l", None), ("node server.js", None), ("vim claude.txt", None),
])
def test_agent_kind_from_command_line(args, kind):
    assert activity.agent_kind(args) == kind


def test_cli_build_records_finished_activity(tmp_path, monkeypatch):
    monkeypatch.setattr(activity, "ACTIVITY_DIR", str(tmp_path / "act"))
    path = _script(tmp_path, "box('a', (1, 1, 1)).ground()\nbox('b', (1, 1, 1)).to(y=3)\n")
    assert cli.main(["build", path, "--no-render", "--no-export"]) == 0
    [rec] = [json.load(open(tmp_path / "act" / f)) for f in os.listdir(tmp_path / "act")]
    assert rec["state"] == "finished" and rec["cmd"] == "build" and rec["script"] == os.path.realpath(path)
    assert rec["ok"] is True and rec["parts"] == 2 and rec["warnings"] >= 1 and "WARNING" in rec["status"]
    assert rec["finished"] >= rec["started"]


def test_cli_build_script_error_records_not_ok(tmp_path, monkeypatch):
    monkeypatch.setattr(activity, "ACTIVITY_DIR", str(tmp_path / "act"))
    path = _script(tmp_path, "box('a', (1, 1, 1))\nundefined_name\n")
    assert cli.main(["build", path, "--no-render", "--no-export"]) == 1
    [rec] = [json.load(open(tmp_path / "act" / f)) for f in os.listdir(tmp_path / "act")]
    assert rec["ok"] is False and "line 3" in rec["error"]
