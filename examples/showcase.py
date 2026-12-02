from modelz import *
# Every modelz feature in one scene, laid out in a row along X.
quality(64)

# --- primitives
box("crate", (0.4, 0.4, 0.4), bevel=0.02, mat="pine").to(x=0, anchor="bottom").ground()
cylinder("barrel", r=0.2, h=0.5, bevel=0.02, mat="oak").to(x=0.6).ground()
cone("cone", r=0.2, h=0.4, mat="plastic_red").to(x=1.1).ground()
sphere("ball", r=0.15, mat="plastic_blue").to(x=1.5).ground()
torus("ring", R=0.18, r=0.04, mat="gold").to(x=2.0).ground()
capsule("pill", r=0.08, h=0.4, mat="plastic_white").to(x=2.45).ground()
tube("pipe", r=0.12, h=0.4, thickness=0.02, mat="steel").to(x=2.85).ground()
wedge("ramp", (0.3, 0.2, 0.4), mat="concrete").to(x=3.3).ground()
stairs("steps", 6, (0.4, 0.3, 0.45), mat="stone").to(x=3.8).ground()
hemisphere("dome", r=0.18, mat="marble").to(x=4.3).ground()

# --- profiles
revolve("vase", spline([(0.0, 0), (0.12, 0.0), (0.15, 0.1), (0.08, 0.3), (0.1, 0.4), (0.0, 0.4)], 40),
        mat="ceramic").to(x=4.8).ground()
extrude("star", star2d(0.18, 0.08, 5), depth=0.05, mat="brass", center=True).to(x=5.3).ground()
extrude("frame", rect2d(0.35, 0.35, r=0.03), holes=[rect2d(0.25, 0.25)], depth=0.03, center=True,
        mat="walnut").to(x=5.8).ground()
sweep("rail", circle2d(0.015, 16), spline([(0, 0, 0), (0.1, 0.3, 0), (0.25, 0.35, 0.1), (0.35, 0.05, 0)], 60),
      mat="chrome").to(x=6.3).ground()
loft("bottle", [(0, circle2d(0.08)), (0.2, circle2d(0.08)), (0.28, circle2d(0.03)), (0.36, circle2d(0.025))],
     mat="glass").to(x=6.8).ground()
text("sign", "modelz", height=0.08, depth=0.02, mat="plastic_black").to(x=7.4).ground()
heightmap("hill", lambda x, z: 0.06 * np.cos(x * 8) * np.cos(z * 8) + 0.08, size=(0.5, 0.5), res=48,
          thickness=0.02, mat="grass").to(x=8.1).ground()

# --- sdf organic
sdf("blob", lambda x, y, z: smin(sd_sphere((x, y, z), (0, 0.12, 0), 0.12),
                                 sd_capsule((x, y, z), (0, 0.12, 0), (0.12, 0.3, 0), 0.04), 0.05),
    bounds=((-0.2, -0.05, -0.2), (0.25, 0.4, 0.2)), mat="clay").to(x=8.7).ground()

# --- booleans
plate = box("plate", (0.4, 0.05, 0.3), mat="aluminum").to(x=9.3).ground()
for i in range(3):
    cylinder(f"hole{i}", r=0.03, h=0.2).to(x=9.18 + i * 0.12, y=0.02)
cut(plate, "hole*")
a = box("u_a", (0.2, 0.2, 0.2), mat="copper").to(x=9.8).ground()
sphere("u_b", r=0.13).to(*a.anchor("top_front_right"))
join(a, "u_b")
a.ground()
hull("hulled", sphere("h1", 0.05, at=(10.2, 0.05, 0)), sphere("h2", 0.1, at=(10.4, 0.1, 0)), mat="rubber", keep=False)

# --- deformers
bend(box("arch", (0.5, 0.05, 0.08), mat="iron").to(x=11.0).ground(), 120, along="x", toward="y")
get("arch").ground()
twist(box("twisty", (0.08, 0.4, 0.08), mat="plastic_green").to(x=11.5).ground(), 180, axis="y")
taper(cylinder("tapered", r=0.1, h=0.4, mat="plastic_yellow").to(x=11.9).ground(), 0.3)
smooth(box("smoothed", (0.25, 0.25, 0.25), mat="clay").to(x=12.3).ground(), 4, sharp=180)
get("smoothed").ground()
round_edges(box("rounded", (0.25, 0.25, 0.25), mat="rubber").to(x=12.8).ground(), 0.04)
shell(box("cup", (0.25, 0.25, 0.25), mat="ceramic").to(x=13.3).ground(), 0.02, open="top")

# --- copies and patterns
post = cylinder("post", r=0.02, h=0.3, mat="steel").to(x=13.8, z=-0.1).ground()
array(post, 4, step=(0.1, 0, 0))
spoke = box("spoke", (0.2, 0.02, 0.02), mat="steel").to(x=14.6, y=0.15, anchor="left")
radial(spoke, 6, axis="z", center=(14.6, 0.15, 0))
box("hub", (0.06, 0.06, 0.06), mat="iron").to(x=14.6, y=0.15)
box("hub_post", (0.03, 0.12, 0.03), mat="iron").to(x=14.6).ground()

# --- queries
print(info("crate"))
print("gap crate->barrel:", round(gap("crate", "barrel"), 4))
print("section of vase at y=0.1:", round(section("vase", "y", 0.1)["area"], 5), "m^2")
print("ray down at crate:", raycast((0, 2, 0), (0, -1, 0)))

expect("crate", size=(0.4, 0.4, 0.4), on_ground=True)
expect("plate", max_tris=5000)
view("blob", mode="normals", views=("iso", "front"), size=400)
export("showcase.obj")
