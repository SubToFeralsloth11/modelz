"""modelz: 3D modeling built for AI agents. `from modelz import *`, then `modelz build model.py`.
Run `modelz api` for the complete reference."""
import numpy as np

from .core import Group, Material, ModelzError, Part, PRESETS, get, group, material, reset, scene, select
from .ops import (array, copy, cut, decimate, detail, distance, bend, expect, export, gap, ground_plane, hull, info,
                  intersect, join, mirror, offset, overlap, parts_of, pieces, radial, raycast, reference, repair,
                  round_edges, section, shell, smooth, split, subdivide, taper, trim, twist, view, warp)
from .sdf import sd_box, sd_capsule, sd_cylinder, sd_ellipsoid, sd_sphere, sd_torus, sdf, smax, smin
from .shapes import (arc2d, bezier, box, capsule, circle2d, cone, cylinder, ellipse2d, extrude, hemisphere, heightmap,
                     load, loft, mesh, ngon2d, offset2d, quality, rect2d, revolve, sphere, spline, stairs, star2d, sweep,
                     text, torus, tube, wedge)

__all__ = [
    "np", "Group", "Material", "ModelzError", "Part", "PRESETS", "get", "group", "material", "reset", "scene", "select",
    "array", "copy", "cut", "decimate", "detail", "distance", "bend", "expect", "export", "gap", "ground_plane", "hull",
    "info", "intersect", "join", "mirror", "offset", "overlap", "parts_of", "pieces", "radial", "raycast", "reference",
    "repair", "round_edges", "section", "shell", "smooth", "split", "subdivide", "taper", "trim", "twist", "view",
    "warp", "sd_box", "sd_capsule", "sd_cylinder", "sd_ellipsoid", "sd_sphere", "sd_torus", "sdf", "smax", "smin",
    "arc2d", "bezier", "box", "capsule", "circle2d", "cone", "cylinder", "ellipse2d", "extrude", "hemisphere",
    "heightmap", "load", "loft", "mesh", "ngon2d", "offset2d", "quality", "rect2d", "revolve", "sphere", "spline",
    "stairs", "star2d", "sweep", "text", "torus", "tube", "wedge",
]
