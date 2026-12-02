from modelz import *
# modelz script. Units: meters | +Y up | front = +Z | right = +X | ground y = 0.
# Build:  modelz build examples/table.py    Reference: modelz api

table_top = box("table_top", (1.2, 0.04, 0.7), bevel=0.005, mat="oak").to(y=0.75, anchor="top")
leg = box("leg_fl", (0.05, 0.71, 0.05), mat="oak").on(table_top, side="bottom", at="front_left", inset=0.04)
mirror(leg, "x")                      # leg_fr
mirror(["leg_fl", "leg_fr"], "z")     # leg_bl, leg_br
group("table", "table_top", "leg_*")

expect("table", on_ground=True, size=(1.2, 0.75, 0.7))
