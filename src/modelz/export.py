"""Export to glb/gltf/obj/stl/ply/off/3mf with named nodes, groups, PBR materials, crease normals, box UVs."""
from __future__ import annotations

import os

import numpy as np
import trimesh
from PIL import Image

from .render import crease_normals


def _box_uv(P, N, scale):
    ax = np.argmax(np.abs(N), axis=1)
    uv = np.empty((len(P), 2))
    uv[ax == 0] = P[ax == 0][:, [2, 1]]
    uv[ax == 1] = P[ax == 1][:, [0, 2]]
    uv[ax == 2] = P[ax == 2][:, [0, 1]]
    return uv * scale


def part_trimesh(p, mat) -> trimesh.Trimesh:
    V, F = p.mesh
    P = V[F].reshape(-1, 3)
    N = crease_normals(V, F).reshape(-1, 3)
    uv = _box_uv(P, N, mat.uv_scale)
    key = np.hstack([np.round(P, 7), np.round(N, 4), np.round(uv, 6)])
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    first = np.full(len(uniq), -1)
    first[inv[::-1]] = np.arange(len(inv))[::-1]
    pm = trimesh.visual.material.PBRMaterial(
        name=mat.name,
        baseColorFactor=[*mat.color, mat.opacity],
        metallicFactor=mat.metal, roughnessFactor=mat.rough,
        emissiveFactor=list(mat.emissive) if mat.emissive else None,
        alphaMode="BLEND" if mat.opacity < 1 else None,
        baseColorTexture=Image.open(mat.texture) if mat.texture and os.path.exists(mat.texture) else None,
        doubleSided=not p.solid,
    )
    vis = trimesh.visual.TextureVisuals(uv=uv[first], material=pm)
    return trimesh.Trimesh(vertices=P[first], faces=inv.reshape(-1, 3), vertex_normals=N[first], visual=vis,
                           process=False)


def build_scene(sc) -> trimesh.Scene:
    ts = trimesh.Scene(base_frame="world")
    for g in sc.groups.values():
        ts.graph.update(frame_from="world", frame_to=g.name, matrix=np.eye(4))
    for p in sc.parts.values():
        if p.empty:
            continue
        tm = part_trimesh(p, sc.materials[p.mat])
        ts.add_geometry(tm, node_name=p.name, geom_name=p.name,
                        parent_node_name=p.group if p.group in sc.groups else "world")
    return ts


def export_scene(sc, path):
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ts = build_scene(sc)
    if ext in (".glb", ".gltf"):
        extra = {"embed_buffers": True} if ext == ".gltf" else {}
        data = ts.export(file_type=ext[1:], include_normals=True, **extra)
    elif ext in (".stl", ".ply", ".off", ".3mf"):
        data = ts.to_mesh().export(file_type=ext[1:]) if hasattr(ts, "to_mesh") else ts.dump(concatenate=True).export(file_type=ext[1:])
    elif ext == ".obj":
        data = ts.export(file_type="obj", include_normals=True)
    else:
        raise ValueError(f"Unsupported export format '{ext}'. Use .glb .gltf .obj .stl .ply .off .3mf")
    if isinstance(data, dict):  # gltf with side files
        for name, blob in data.items():
            with open(os.path.join(os.path.dirname(path), name) if name != "model.gltf" else path, "wb") as f:
                f.write(blob)
        return path
    mode = "w" if isinstance(data, str) else "wb"
    with open(path, mode) as f:
        f.write(data)
    return path
