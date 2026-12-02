"""Offscreen GPU renderer producing labeled images designed for an AI to read."""
from __future__ import annotations

import colorsys

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# camera direction (toward camera), screen-right, screen-up
VIEWS = {
    "front": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "back": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "top": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "bottom": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    "iso": ((1, 0.8, 1.25), None, None),
    "iso_back": ((-1, 0.8, -1.25), None, None),
    "iso_left": ((-1.25, 0.8, 1), None, None),
    "iso_low": ((1, -0.35, 1.25), None, None),
}
TITLES = {
    "front": "FRONT (from +Z)", "back": "BACK (from -Z)", "right": "RIGHT (from +X)", "left": "LEFT (from -X)",
    "top": "TOP (from +Y, front at bottom)", "bottom": "BOTTOM (from -Y)", "iso": "3/4 front-right-top",
    "iso_back": "3/4 back-left-top", "iso_left": "3/4 front-left-top", "iso_low": "3/4 front-right-below",
}
AXN = "XYZ"

VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_nrm; in float in_pid; in float in_hide;
out vec3 v_nrm; out vec3 v_bary; flat out int v_pid; flat out int v_hide;
void main(){
  gl_Position = mvp*vec4(in_pos,1.0); v_nrm=in_nrm;
  int k = gl_VertexID % 3;
  v_bary = vec3(k==0, k==1, k==2);
  v_pid = int(in_pid + 0.5); v_hide = int(in_hide + 0.5);
}
"""
FS = """
#version 330
uniform int mode;          // 0 shaded, 1 normals, 2 unlit color, 3 xray
uniform int palette_row;   // 0 material, 1 part colors, 2 id
uniform int rows;
uniform sampler2D pal;
uniform vec3 view_dir;
uniform int wire;          // 0 none, 1 feature edges, 2 all triangle edges
in vec3 v_nrm; in vec3 v_bary; flat in int v_pid; flat in int v_hide;
out vec4 f;
void main(){
  vec3 col = texelFetch(pal, ivec2(v_pid % 4096, palette_row * rows + v_pid / 4096), 0).rgb;
  vec3 n = normalize(v_nrm);
  bool back = !gl_FrontFacing;
  if (back) n = -n;
  if (mode == 2) { f = vec4(col, 1.0); return; }
  if (mode == 1) { f = vec4(back ? vec3(1.0,0.0,1.0) : n*0.5+0.5, 1.0); return; }
  vec3 L = normalize(vec3(0.45, 0.85, 0.6));
  vec3 L2 = normalize(vec3(-0.7, 0.3, -0.5));
  float d = max(dot(n, L), 0.0);
  float d2 = max(dot(n, L2), 0.0);
  float hl = max(dot(n, view_dir), 0.0);
  float hemi = 0.5 + 0.5*n.y;
  vec3 c = col * (0.12 + 0.16*hemi + 0.50*d + 0.14*d2 + 0.28*hl);
  vec3 h = normalize(L + view_dir);
  c += vec3(0.10) * pow(max(dot(n, h), 0.0), 24.0);
  if (back) c = mix(c, vec3(0.95, 0.05, 0.05), 0.75);
  if (wire > 0) {
    vec3 b = v_bary;
    if (wire == 1) b += 1e4 * vec3(float(v_hide & 1), float((v_hide >> 1) & 1), float((v_hide >> 2) & 1));
    vec3 bw = fwidth(v_bary);
    vec3 a = smoothstep(bw * 0.2, bw * 1.3, b);
    float e = min(min(a.x, a.y), a.z);
    c = mix(c * (wire == 1 ? 0.25 : 0.4), c, e);
  }
  if (mode == 3) { f = vec4(c, 0.35); return; }
  f = vec4(c, 1.0);
}
"""

_CTX = None


def _ctx():
    global _CTX
    if _CTX is None:
        _CTX = moderngl.create_standalone_context()
        prog = _CTX.program(vertex_shader=VS, fragment_shader=FS)
        _CTX.extra = {"prog": prog}
    return _CTX


def font(size=13):
    for path in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def part_color(i: int) -> tuple[float, float, float]:
    h = (i * 0.618033988749895) % 1.0
    s = 0.55 + 0.35 * ((i // 7) % 2)
    v = 0.95 - 0.25 * ((i // 3) % 2)
    return colorsys.hsv_to_rgb(h, s, v)


def crease_normals(V, F, angle=35.0):
    """Per-corner normals: each corner averages only the faces around its vertex that are within `angle`
    of its own face, so flat walls stay flat next to openings and curved surfaces stay smooth. (M,3,3)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    fnu = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    cos = np.cos(np.radians(angle))
    flat = F.ravel()
    vn = np.zeros_like(V)
    fn3 = np.repeat(fn, 3, axis=0)
    for ax in range(3):
        vn[:, ax] = np.bincount(flat, weights=fn3[:, ax], minlength=len(V))
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
    # a vertex is smooth when every face around it is within `angle` of its average normal
    d = np.einsum("ij,ij->i", vn[flat], np.repeat(fnu, 3, axis=0))
    vmin = np.full(len(V), 2.0)
    np.minimum.at(vmin, flat, d)
    N = vn[flat].copy()
    sharp = vmin <= cos
    if sharp.any():
        order = np.argsort(flat, kind="stable")
        vs = flat[order]
        m = sharp[vs]
        co, vv = order[m], vs[m]  # corners at sharp vertices, grouped by vertex
        starts = np.flatnonzero(np.r_[True, vv[1:] != vv[:-1]])
        sizes = np.diff(np.r_[starts, len(vv)])
        per = np.repeat(sizes, sizes)                    # group size for each corner
        i_idx = np.repeat(np.arange(len(vv)), per)       # corner i, paired with every j in its group
        offs = np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)
        j_idx = np.repeat(np.repeat(starts, sizes), per) + offs
        fi, fj = co[i_idx] // 3, co[j_idx] // 3
        w = np.einsum("ij,ij->i", fnu[fi], fnu[fj]) > cos
        acc = np.zeros((len(vv), 3))
        for ax in range(3):
            acc[:, ax] = np.bincount(i_idx, weights=fn[fj, ax] * w, minlength=len(vv))
        N[co] = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-20)
    return N.reshape(-1, 3, 3)


def hidden_edges(V, F, angle=25.0):
    """(M,3) bool: True where triangle edge k (opposite vertex k) is a smooth/flat interior edge (not drawn)."""
    e = np.stack([F[:, [1, 2]], F[:, [2, 0]], F[:, [0, 1]]], 1).reshape(-1, 2)
    es = np.sort(e, 1)
    key = es[:, 0] * (len(V) + 1) + es[:, 1]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = ks[1:] == ks[:-1]
    a, b = order[:-1][same], order[1:][same]
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    smooth = np.einsum("ij,ij->i", fn[a // 3], fn[b // 3]) > np.cos(np.radians(angle))
    hide = np.zeros(len(e), bool)
    hide[a[smooth]] = True
    hide[b[smooth]] = True
    return hide.reshape(-1, 3).astype(np.float32)


class GPUScene:
    """All parts uploaded once; rendered from many views/modes."""

    def __init__(self, parts, materials):
        ctx = _ctx()
        self.ctx = ctx
        self.prog = ctx.extra["prog"]
        self.parts = [p for p in parts if not p.empty]
        self.tris = sum(p.tris for p in self.parts)
        self.n = 3 * self.tris
        if not self.parts:
            return
        geo = np.empty((self.n, 8), np.float32)  # pos3 nrm3 pid hide
        o = 0
        for i, p in enumerate(self.parts):
            V, F = p.mesh
            k = 3 * len(F)
            geo[o:o + k, 0:3] = V[F].reshape(-1, 3)
            geo[o:o + k, 3:6] = crease_normals(V, F).reshape(-1, 3)
            geo[o:o + k, 6] = i
            hide = hidden_edges(V, F)
            geo[o:o + k, 7] = np.repeat(hide[:, 0] + 2 * hide[:, 1] + 4 * hide[:, 2], 3)
            o += k
        self.vbo = ctx.buffer(geo.tobytes())
        del geo
        n = len(self.parts)
        self.rows = (n + 4095) // 4096
        pal = np.zeros((3 * self.rows, 4096, 4), np.float32)
        for i, p in enumerate(self.parts):
            m = materials[p.mat]
            col = np.array(m.color, np.float32)
            if m.metal > 0.5:
                col = col * 0.85 + 0.1
            enc = i + 1
            y, x = divmod(i, 4096)
            pal[y, x, :3] = col
            pal[self.rows + y, x, :3] = part_color(i)
            pal[2 * self.rows + y, x, :3] = [(enc & 255) / 255, ((enc >> 8) & 255) / 255, ((enc >> 16) & 255) / 255]
        self.pal = ctx.texture((4096, 3 * self.rows), 4, pal.tobytes(), dtype="f4")
        self.pal.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 1f 1f", "in_pos", "in_nrm", "in_pid", "in_hide")])
        self.lo = np.min([p.min for p in self.parts], 0)
        self.hi = np.max([p.max for p in self.parts], 0)

    def release(self):
        if self.parts:
            self.vao.release()
            self.vbo.release()
            self.pal.release()


class Camera:
    def __init__(self, view, lo, hi, W, H, half=None):
        d, r, u = VIEWS[view]
        d = np.asarray(d, float) / np.linalg.norm(d)
        self.ortho = r is not None
        if r is None:
            r = np.cross((0, 1, 0), d)
            r /= np.linalg.norm(r)
            u = np.cross(d, r)
        self.d, self.r, self.u = d, np.asarray(r, float), np.asarray(u, float)
        self.W, self.H = W, H
        c = (lo + hi) / 2
        rad = max(np.linalg.norm(hi - lo) / 2, 1e-4)
        self.center = c
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - c
        xr, yu, zd = corners @ self.r, corners @ self.u, corners @ self.d
        sx, sy = W / max(W, H), H / max(W, H)
        if self.ortho:
            self.half = half or max(np.abs(xr).max() / sx, np.abs(yu).max() / sy, 1e-4) * 1.12
            self.eye = c + d * rad * 3
            near, far = rad * 0.5, rad * 6
            V = self._view()
            hw, hh = self.half * sx, self.half * sy
            P = np.array([[1 / hw, 0, 0, 0], [0, 1 / hh, 0, 0], [0, 0, -2 / (far - near), -(far + near) / (far - near)],
                          [0, 0, 0, 1]])
        else:
            fov = np.radians(30)
            t = np.tan(fov / 2)
            a = W / H
            dist = max(np.max(np.abs(xr) / (t * a * 0.88) + zd), np.max(np.abs(yu) / (t * 0.88) + zd), rad * 0.5)
            self.eye = c + d * dist
            depth = dist - zd
            near, far = max(depth.min() * 0.5, dist * 0.005), depth.max() * 1.5
            V = self._view()
            f = 1 / t
            P = np.array([[f / a, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                          [0, 0, -1, 0]])
        self.mvp = P @ V

    def _view(self):
        M = np.eye(4)
        M[0, :3], M[1, :3], M[2, :3] = self.r, self.u, self.d
        M[:3, 3] = -M[:3, :3] @ self.eye
        return M

    def project(self, pts):
        """World points -> pixel coords (N,2)."""
        P = np.c_[np.asarray(pts, float).reshape(-1, 3), np.ones(len(np.asarray(pts).reshape(-1, 3)))] @ self.mvp.T
        ndc = P[:, :2] / P[:, 3:4]
        return np.c_[(ndc[:, 0] * 0.5 + 0.5) * self.W, (1 - (ndc[:, 1] * 0.5 + 0.5)) * self.H]


def render_raw(gs: GPUScene, cam: Camera, mode="shaded", msaa=4):
    """Returns RGBA uint8 (H, W, 4); alpha = model coverage."""
    ctx = gs.ctx
    W, H = cam.W, cam.H
    samples = 0 if mode == "id" else msaa
    fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W, H), 4, samples=samples)],
                          depth_attachment=ctx.depth_renderbuffer((W, H), samples=samples))
    fbo.use()
    ctx.clear(0, 0, 0, 0)
    ctx.enable(moderngl.DEPTH_TEST)
    if mode == "xray":
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    else:
        ctx.disable(moderngl.BLEND)
    prog = gs.prog
    prog["mvp"].write(cam.mvp.T.astype("f4").tobytes())
    prog["view_dir"].value = tuple(cam.d)
    prog["wire"].value = 2 if mode == "wire" else (1 if mode in ("shaded", "parts", "xray") else 0)
    prog["mode"].value = {"shaded": 0, "wire": 0, "parts": 0, "normals": 1, "id": 2, "xray": 3}[mode]
    if gs.n:
        prog["palette_row"].value = {"parts": 1, "id": 2}.get(mode, 0)
        prog["rows"].value = gs.rows
        gs.pal.use(0)
        prog["pal"].value = 0
        gs.vao.render(moderngl.TRIANGLES)
    if samples:
        out = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W, H), 4)])
        ctx.copy_framebuffer(out, fbo)
        data = out.read(components=4)
        out.release()
    else:
        data = fbo.read(components=4)
    fbo.release()
    ctx.disable(moderngl.BLEND)
    return np.frombuffer(data, np.uint8).reshape(H, W, 4)[::-1].copy()


def _nice(x):
    e = 10 ** np.floor(np.log10(x))
    for m in (1, 2, 5, 10):
        if m * e >= x:
            return m * e
    return 10 * e


def fmt_len(v):
    a = abs(v)
    if a >= 1 or a == 0:
        return f"{v:g} m"
    if a >= 0.01:
        return f"{v * 100:g} cm"
    return f"{v * 1000:g} mm"


def _tick(v):
    return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:.0f}"


def tile(gs: GPUScene, view, W, H, mode="shaded", half=None, labels=False, ground=True, refs=(), lo=None, hi=None):
    """One labeled view. Returns (PIL image, camera, info dict)."""
    lo = gs.lo if lo is None else lo
    hi = gs.hi if hi is None else hi
    cam = Camera(view, lo, hi, W, H, half=half)
    bg = Image.new("RGB", (W, H), (243, 243, 240))
    dr = ImageDraw.Draw(bg)
    ft = font(11)
    info = {}
    if cam.ortho:
        # grid + ticks in world units
        ha, va = int(np.argmax(np.abs(cam.r))), int(np.argmax(np.abs(cam.u)))
        hs, vs = np.sign(cam.r[ha]), np.sign(cam.u[va])
        span = 2 * cam.half * W / max(W, H)
        step = _nice(span / 9)
        info["grid"] = step

        def wx(w):  # world coord along horizontal axis -> pixel x
            return (hs * (w - cam.center[ha]) / (cam.half * W / max(W, H)) * 0.5 + 0.5) * W

        def wy(w):
            return (1 - (vs * (w - cam.center[va]) / (cam.half * H / max(W, H)) * 0.5 + 0.5)) * H

        hmin, hmax = sorted([cam.center[ha] - span / 2, cam.center[ha] + span / 2])
        vspan = 2 * cam.half * H / max(W, H)
        vmin, vmax = sorted([cam.center[va] - vspan / 2, cam.center[va] + vspan / 2])
        k0, k1 = int(np.floor(hmin / step)), int(np.ceil(hmax / step))
        for k in range(k0, k1 + 1):
            x = wx(k * step)
            dr.line([(x, 0), (x, H)], fill=(200, 200, 196) if k else (150, 150, 200), width=1)
            if (k % 2 == 0 or (k1 - k0) < 10) and 4 < x < W - 36:
                dr.text((x + 2, H - 14), _tick(k * step), fill=(110, 110, 110), font=ft)
        k0, k1 = int(np.floor(vmin / step)), int(np.ceil(vmax / step))
        for k in range(k0, k1 + 1):
            y = wy(k * step)
            ground_line = ground and va == 1 and k == 0
            dr.line([(0, y), (W, y)], fill=(120, 110, 90) if ground_line else ((200, 200, 196) if k else (150, 150, 200)),
                    width=2 if ground_line else 1)
            if (k % 2 == 0 or (k1 - k0) < 10) and 34 < y < H - 18:
                dr.text((2, y - 13), _tick(k * step), fill=(110, 110, 110), font=ft)
        info["axes"] = (("-" if hs < 0 else "+") + AXN[ha], ("-" if vs < 0 else "+") + AXN[va])
        info["wx"], info["wy"] = wx, wy
    rgba = render_raw(gs, cam, mode)
    if not cam.ortho and ground:
        _ground_grid(dr, cam, lo, hi)
    img = Image.alpha_composite(bg.convert("RGBA"), Image.fromarray(rgba, "RGBA")).convert("RGB")
    info["mask"] = rgba[..., 3] > 0
    dr = ImageDraw.Draw(img)
    for ref in refs:
        _overlay_ref(img, ref, info)
    if labels:
        _labels(img, gs, cam)
    title = TITLES.get(view, view)
    if cam.ortho:
        title += f"   right={info['axes'][0]} up={info['axes'][1]}   grid {fmt_len(info['grid'])}"
    _label_box(dr, (4, 3), title, font(12), fill=(255, 255, 255), bg=(40, 40, 48))
    if not cam.ortho:
        _gizmo(dr, cam, W, H)
    dr.rectangle([0, 0, W - 1, H - 1], outline=(170, 170, 170))
    return img, cam, info


def _ground_grid(dr, cam, lo, hi):
    ext = max(hi[0] - lo[0], hi[2] - lo[2]) * 0.8 + 1e-3
    step = _nice(ext / 5)
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    n = int(np.ceil(ext / step))
    for k in range(-n, n + 1):
        for a, b in (((cx + k * step, 0, cz - n * step), (cx + k * step, 0, cz + n * step)),
                     ((cx - n * step, 0, cz + k * step), (cx + n * step, 0, cz + k * step))):
            pa, pb = cam.project([a, b])
            if np.all(np.isfinite([pa, pb])):
                dr.line([tuple(pa), tuple(pb)], fill=(205, 205, 200), width=1)


def _gizmo(dr, cam, W, H):
    o = np.array([30, H - 30])
    f = font(11)
    for i, (ax, col) in enumerate((("X", (210, 50, 50)), ("Y", (40, 160, 40)), ("Z", (50, 90, 220)))):
        v = np.eye(3)[i]
        d = np.array([np.dot(v, cam.r), -np.dot(v, cam.u)]) * 20
        dr.line([tuple(o), tuple(o + d)], fill=col, width=2)
        dr.text(tuple(o + d * 1.25 - 4), ax, fill=col, font=f)


def _label_box(dr, xy, text, f, fill=(0, 0, 0), bg=(255, 255, 255), border=None):
    l, t, r, b = dr.textbbox(xy, text, font=f)
    dr.rectangle([l - 3, t - 2, r + 3, b + 2], fill=bg, outline=border)
    dr.text(xy, text, fill=fill, font=f)
    return (l - 3, t - 2, r + 3, b + 2)


def _labels(img, gs, cam):
    """Name every visible part at its most central visible pixel; displaced labels get a leader line."""
    ids = render_raw(gs, cam, "id")
    enc = ids[..., 0].astype(np.int64) | (ids[..., 1].astype(np.int64) << 8) | (ids[..., 2].astype(np.int64) << 16)
    enc[ids[..., 3] == 0] = 0
    dr = ImageDraw.Draw(img)
    f = font(11)
    boxes = [(0, 0, img.width, 20)]  # keep the title free
    flat = enc.ravel()
    counts = np.bincount(flat, minlength=len(gs.parts) + 1)
    order = [e for e in np.argsort(-counts) if e and counts[e] >= 4]
    nz = np.flatnonzero(flat)
    srt = nz[np.argsort(flat[nz], kind="stable")]
    cs = np.concatenate([[0], np.cumsum(counts[1:])])
    skipped = []
    for e in order:
        ys, xs = np.divmod(srt[cs[e - 1]:cs[e]], img.width)
        cx, cy = xs.mean(), ys.mean()
        k = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
        ax, ay = float(xs[k]), float(ys[k])
        name = gs.parts[e - 1].name
        tw = dr.textlength(name, font=f)
        placed = None
        for dy in (0, -16, 16, -32, 32, -48, 48, -64, 64, -80, 80, -96, 96):
            for dx in (0, -tw * 0.6, tw * 0.6):
                x = min(max(ax - tw / 2 + dx, 2), img.width - tw - 4)
                y = min(max(ay - 7 + dy, 22), img.height - 16)
                bb = (x - 3, y - 2, x + tw + 3, y + 14)
                if not any(bb[0] < o[2] and bb[2] > o[0] and bb[1] < o[3] and bb[3] > o[1] for o in boxes):
                    placed = (x, y, bb)
                    break
            if placed:
                break
        if not placed:
            skipped.append(name)
            continue
        x, y, bb = placed
        col = tuple(int(c * 255) for c in part_color(e - 1))
        if abs(y + 7 - ay) > 9 or abs(x + tw / 2 - ax) > tw / 2 + 4:
            ly = bb[1] if ay < bb[1] else (bb[3] if ay > bb[3] else y + 7)
            dr.line([(ax, ay), (min(max(ax, bb[0]), bb[2]), ly)], fill=col, width=1)
            dr.ellipse([ax - 2, ay - 2, ax + 2, ay + 2], fill=col)
        boxes.append(_label_box(dr, (x, y), name, f, fill=(0, 0, 0), bg=(255, 255, 255), border=col))
    if skipped:
        txt = f"no room to label: {', '.join(skipped[:8])}{'...' if len(skipped) > 8 else ''}"
        _label_box(dr, (4, img.height - 16), txt, f, fill=(90, 0, 0), bg=(255, 240, 240))


def _overlay_ref(img, ref, info):
    """Draw reference image into an ortho tile at its real-world rect; store silhouette IoU in ref."""
    wx, wy = info.get("wx"), info.get("wy")
    if wx is None:
        return
    im = Image.open(ref["path"]).convert("RGBA")
    a = np.asarray(im).astype(float)
    if a[..., 3].min() < 250:
        fg = a[..., 3] > 128
    else:
        fg = a[..., :3].mean(-1) < 235
    aspect = im.height / im.width
    w = ref["width"] or ref["height"] / aspect
    h = ref["height"] or ref["width"] * aspect
    ch, cv = ref["center"]
    cv = h / 2 if cv is None else cv
    x0, x1 = sorted([wx(ch - w / 2), wx(ch + w / 2)])
    y0, y1 = sorted([wy(cv + h / 2), wy(cv - h / 2)])
    W, H = int(round(x1 - x0)), int(round(y1 - y0))
    if W < 2 or H < 2:
        return
    flip_h = wx(ch + w / 2) < wx(ch - w / 2)
    sm = Image.fromarray(fg.astype(np.uint8) * 255).resize((W, H))
    rim = im.resize((W, H))
    if flip_h:
        sm, rim = sm.transpose(Image.FLIP_LEFT_RIGHT), rim.transpose(Image.FLIP_LEFT_RIGHT)
    full = np.zeros((img.height, img.width), bool)
    xs, ys = int(round(x0)), int(round(y0))
    sub = np.asarray(sm) > 127
    X0, Y0 = max(xs, 0), max(ys, 0)
    X1, Y1 = min(xs + W, img.width), min(ys + H, img.height)
    if X1 > X0 and Y1 > Y0:
        full[Y0:Y1, X0:X1] = sub[Y0 - ys:Y1 - ys, X0 - xs:X1 - xs]
    mask = info["mask"]
    inter, union = np.logical_and(full, mask).sum(), np.logical_or(full, mask).sum()
    ref["iou"] = float(inter / union) if union else 0.0
    ref["ref_only"] = float(np.logical_and(full, ~mask).sum() / max(full.sum(), 1))
    ref["model_only"] = float(np.logical_and(mask, ~full).sum() / max(mask.sum(), 1))
    tint = rim.copy()
    alpha = (np.asarray(sm, float) * ref["opacity"]).astype(np.uint8)
    tint.putalpha(Image.fromarray(alpha))
    img.paste(tint, (xs, ys), tint)
    d = ImageDraw.Draw(img)
    edge = full ^ np.roll(full, 1, 0) | full ^ np.roll(full, 1, 1)
    yy, xx = np.nonzero(edge)
    for x, y in zip(xx[::2], yy[::2]):
        d.point((int(x), int(y)), fill=(230, 40, 180))


def sheet(gs: GPUScene, views, cols, tile_px, mode="shaded", labels=False, ground=True, refs=(), lo=None, hi=None,
          shared=True):
    """Grid of views. shared=True: one ortho scale for all tiles so sizes compare; False: each view zoomed to fit."""
    lo = gs.lo if lo is None else lo
    hi = gs.hi if hi is None else hi
    half = max(float(np.max(hi - lo)) * 0.6, 1e-4) if shared else None
    rows = int(np.ceil(len(views) / cols))
    out = Image.new("RGB", (cols * tile_px, rows * tile_px), (255, 255, 255))
    for i, v in enumerate(views):
        rv = [r for r in refs if r["view"] == v]
        im, _, _ = tile(gs, v, tile_px, tile_px, mode=mode, half=half, labels=labels, ground=ground, refs=rv,
                        lo=lo, hi=hi)
        out.paste(im, ((i % cols) * tile_px, (i // cols) * tile_px))
    return out
