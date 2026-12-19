"""Draw the 1024px app icon: an isometric cube on a rounded dark tile. Usage: python make_icon.py out.png"""
import math
import sys

from PIL import Image, ImageDraw

S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
m = 100  # macOS icon grid: art inside an 824px rounded square
d.rounded_rectangle((m, m, S - m, S - m), radius=185, fill=(28, 30, 40, 255))

cx, cy, r = S / 2, S / 2 + 20, 250
dx, dy = r * math.cos(math.radians(30)), r * math.sin(math.radians(30))
top, mid = (cx, cy - r), (cx, cy)
left_up, right_up = (cx - dx, cy - dy), (cx + dx, cy - dy)
left_dn, right_dn, bot = (cx - dx, cy + dy), (cx + dx, cy + dy), (cx, cy + r)
d.polygon([top, right_up, mid, left_up], fill=(255, 196, 92))     # top face
d.polygon([left_up, mid, bot, left_dn], fill=(232, 120, 64))      # left face
d.polygon([mid, right_up, right_dn, bot], fill=(176, 78, 52))     # right face
# meter grid lines on the top face, like the modelz sheet
for t in (1 / 3, 2 / 3):
    a = (left_up[0] + (top[0] - left_up[0]) * t, left_up[1] + (top[1] - left_up[1]) * t)
    b = (mid[0] + (right_up[0] - mid[0]) * t, mid[1] + (right_up[1] - mid[1]) * t)
    d.line([a, b], fill=(28, 30, 40, 110), width=6)
    a = (left_up[0] + (mid[0] - left_up[0]) * t, left_up[1] + (mid[1] - left_up[1]) * t)
    b = (top[0] + (right_up[0] - top[0]) * t, top[1] + (right_up[1] - top[1]) * t)
    d.line([a, b], fill=(28, 30, 40, 110), width=6)
img.save(sys.argv[1])
