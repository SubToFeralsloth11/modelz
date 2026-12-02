from modelz import *
# Small furnished house with a real interior: walls with door/window openings, gable roof,
# living room + bedroom, furniture. Footprint 8 x 6 m, front door faces +Z.
quality(48)
W, D, H, T = 8.0, 6.0, 2.8, 0.2          # outer width (x), depth (z), wall height, wall thickness

# ---- structure
floor = box("floor", (W, 0.2, D), mat="concrete").ground()
walls = box("walls", (W, H, D), mat="plaster").on(floor)
shell(walls, T, open=("top", "bottom"))

# openings: tools are boxes deeper than the wall, cut() deletes them
door_tool = box("door_hole", (1.0, 2.1, 1.0)).on(floor, at="front").move(x=-1.5).to(z=D / 2)
for i, x in enumerate((1.6, 3.0)):
    box(f"win_front_{i}", (1.0, 1.2, 1.0)).to(x=x - 1.6 + 0.6, y=1.5, z=D / 2)
box("win_back", (1.6, 1.2, 1.0)).to(x=-1.5, y=1.5, z=-D / 2)
box("win_side", (1.0, 1.2, 1.0)).to(x=W / 2, y=1.5, z=0)
cut(walls, "door_hole", "win_*")

# interior wall splitting living room (x < 1.2) from bedroom, with a doorway
inner = box("inner_wall", (0.12, H, D - 2 * T), mat="plaster").on(floor).to(x=1.2)
cut(inner, box("inner_door", (1.0, 2.1, 0.9)).on(floor).to(x=1.2, z=-1.6))

# glass panes in every window: thin box in the middle of the wall opening
for name, (x, z, w, rot) in {"glass_f0": (0.6, D / 2 - T / 2, 1.0, 0), "glass_f1": (2.0, D / 2 - T / 2, 1.0, 0),
                             "glass_b": (-1.5, -D / 2 + T / 2, 1.6, 0), "glass_s": (W / 2 - T / 2, 0, 1.0, 90)}.items():
    box(name, (w, 1.2, 0.02), mat="glass").to(x=x, y=1.5, z=z).rotate(y=rot)

# door leaf, opened 70 degrees inward around its left hinge
door = box("door", (0.96, 2.08, 0.05), mat="walnut").on(floor, at="front").to(x=-1.5, z=D / 2 - T / 2)
door.rotate(y=70, about="left_back")
knob = sphere("door_knob", 0.03, mat="brass").snap("center", to=door.point("right_front", offset=(-0.07, -0.24, 0.02)))

# gable roof: chevron profile in the side (z, y) plane, extruded along x
rp = [(-D / 2 - 0.4, 0), (0, 2.0), (D / 2 + 0.4, 0), (D / 2 + 0.1, 0), (0, 1.72), (-D / 2 - 0.1, 0)]
roof = extrude("roof", rp, depth=W + 0.6, plane="zy", center=True, mat="brick").on(walls, gap=-0.05)
gable = [(-D / 2, 0), (D / 2, 0), (0, 1.75)]
extrude("gable_l", gable, depth=T, plane="zy", center=True, mat="plaster").on(walls).to(x=-W / 2 + T / 2)
mirror("gable_l", "x")
group("house", "floor", "walls", "inner_wall", "roof", "gable_*", "glass_*", "door", "door_knob")

# ---- living room (x from -3.8 to 1.14)
rug = box("rug", (2.4, 0.01, 1.7), mat="fabric").on(floor).to(x=-1.5, z=0.4)
top = box("table_top", (1.4, 0.04, 0.8), bevel=0.005, mat="oak").on(rug, gap=0.71)
leg = box("table_leg_fl", (0.05, 0.71, 0.05), mat="oak").on(top, side="bottom", at="front_left", inset=0.04)
mirror(leg, "x", about=top.center[0])
mirror(["table_leg_fl", "table_leg_fr"], "z", about=top.center[2])
group("table", "table_top", "table_leg_*")


def chair(n, x, z, turn):
    seat = box(f"chair{n}_seat", (0.44, 0.04, 0.44), bevel=0.004, mat="walnut").on(rug, gap=0.41)
    legs = []
    for corner in ("front_left", "front_right", "back_left", "back_right"):
        legs.append(box(f"chair{n}_leg_{corner}", (0.035, 0.41, 0.035), mat="walnut")
                    .on(seat, side="bottom", at=corner, inset=0.02))
    box(f"chair{n}_back", (0.44, 0.45, 0.03), mat="walnut").on(seat, at="back")
    g = group(f"chair{n}", seat, *legs, f"chair{n}_back")
    g.rotate(y=turn, about="bottom").to(x=x, z=z, anchor="bottom")


chair(1, -1.5, -0.25, 0)       # back side of the table, facing +z
chair(2, -1.5, 1.05, 180)      # front side, facing -z

sofa_base = box("sofa_base", (2.0, 0.42, 0.85), mat="fabric").on(floor).to(x=-1.5, z=-D / 2 + T + 0.45)
round_edges(sofa_base, 0.04)
box("sofa_back", (2.0, 0.45, 0.2), bevel=0.04, mat="fabric").on(sofa_base, at="back")
for s in ("left", "right"):
    box(f"sofa_arm_{s}", (0.18, 0.22, 0.85), bevel=0.04, mat="fabric").on(sofa_base, at=s)

lamp_shape = spline([(0.0, 0.0), (0.14, 0.0), (0.15, 0.02), (0.03, 0.05), (0.02, 1.3), (0.0, 1.3)], 60)
revolve("lamp_stand", lamp_shape, mat="brass").on(floor).to(x=-3.4, z=-2.3)
revolve("lamp_shade", [(0.21, 0), (0.22, 0), (0.15, 0.25), (0.14, 0.25)], mat="paint_white").on("lamp_stand", gap=-0.15)
cylinder("lamp_spider", r=0.17, h=0.008, mat="brass").on("lamp_stand", gap=-0.008)

# ---- bedroom (x from 1.26 to 3.8)
bed = box("bed_frame", (1.6, 0.3, 2.1), mat="oak").on(floor).to(x=2.6, z=-D / 2 + T + 0.06 + 1.05)
box("mattress", (1.5, 0.2, 2.0), bevel=0.03, mat="paint_white").on(bed)
box("headboard", (1.6, 0.9, 0.06), mat="oak").on(floor).snap("front", to=bed, at="back", axes="xz")
box("pillow", (0.6, 0.12, 0.35), bevel=0.05, mat="fabric").on("mattress", at="back", inset=0.1)
box("nightstand", (0.45, 0.5, 0.4), bevel=0.01, mat="walnut").on(floor).snap("right", to=bed, at="left", axes="x") \
    .move(x=-0.05).to(z=-2.55)
box("wardrobe", (1.2, 2.1, 0.6), mat="pine").on(floor).to(x=3.1, z=D / 2 - T - 0.3)

expect("house", on_ground=True)
expect("table", touching="rug")
expect("mattress", touching="bed_frame")
expect("chair1", touching="rug")
