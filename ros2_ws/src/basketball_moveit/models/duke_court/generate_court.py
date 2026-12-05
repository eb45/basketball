
from PIL import Image, ImageDraw, ImageFont
import random
from pathlib import Path

folder = Path(__file__).resolve().parent

W, H = 2400, 1200
BLUE = "#012169"
WHITE = "#FFFFFF"

random.seed(42)

img = Image.new("RGB", (W, H), BLUE)
draw = ImageDraw.Draw(img)

# Hardwood flooring
for y in range(80, H - 80, 26):
    offset = random.randint(0, 150)

    for x in range(100 - offset, W - 100, 150):
        shade = random.randint(-12, 12)
        color = (226 + shade, 199 + shade, 158 + shade)

        x0 = max(x, 100)
        x1 = min(x + 149, W - 100)
        y0 = y
        y1 = min(y + 25, H - 80)

        if x1 < x0 or y1 < y0:
            continue

        draw.rectangle(
            (x0, y0, x1, y1),
            fill=color,
            outline="#C9AA7C"
        )

# Court boundary
draw.rectangle(
    (100, 80, 2300, 1120),
    outline=WHITE,
    width=8
)

# Half-court line
draw.line((1200, 80, 1200, 1120), fill=WHITE, width=8)

# Center circle
draw.ellipse(
    (1060, 460, 1340, 740),
    fill=BLUE,
    outline=WHITE,
    width=8
)

# Painted keys
draw.rectangle(
    (100, 430, 550, 770),
    fill=BLUE,
    outline=WHITE,
    width=8
)

draw.rectangle(
    (1850, 430, 2300, 770),
    fill=BLUE,
    outline=WHITE,
    width=8
)

# Free throw circles
draw.ellipse(
    (380, 430, 720, 770),
    outline=WHITE,
    width=8
)

draw.ellipse(
    (1680, 430, 2020, 770),
    outline=WHITE,
    width=8
)

# Three-point lines
draw.arc(
    (-330, 120, 830, 1080),
    start=270,
    end=90,
    fill=WHITE,
    width=8
)

draw.arc(
    (1570, 120, 2730, 1080),
    start=90,
    end=270,
    fill=WHITE,
    width=8
)

# Fonts
font_path = (
    "/usr/share/fonts/truetype/dejavu/"
    "DejaVuSerif-Bold.ttf"
)

logo_font = ImageFont.truetype(font_path, 220)
text_font = ImageFont.truetype(font_path, 65)
small_font = ImageFont.truetype(font_path, 40)

# Center Duke D
draw.text(
    (1200, 590),
    "D",
    font=logo_font,
    fill=WHITE,
    anchor="mm"
)

# Baseline lettering
for x, angle in [(50, 90), (2350, -90)]:
    label = Image.new("RGBA", (400, 90))
    ld = ImageDraw.Draw(label)

    ld.text(
        (200, 45),
        "DUKE",
        font=text_font,
        fill=WHITE,
        anchor="mm"
    )

    label = label.rotate(angle, expand=True)

    img.paste(
        label,
        (x - label.width // 2, H // 2 - label.height // 2),
        label
    )

# Court branding
draw.text(
    (1200, 180),
    "COACH K COURT",
    font=small_font,
    fill=BLUE,
    anchor="mm"
)

draw.text(
    (1200, 1020),
    "CAMERON INDOOR STADIUM",
    font=small_font,
    fill=BLUE,
    anchor="mm"
)

img.save(folder / "court.png")

# Create flat mesh matching the table dimensions
(folder / "court.obj").write_text("""mtllib court.mtl
o DukeCourt
v -0.762 -0.381 0
v 0.762 -0.381 0
v 0.762 0.381 0
v -0.762 0.381 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
usemtl CourtMaterial
f 1/1/1 2/2/1 3/3/1
f 1/1/1 3/3/1 4/4/1
""")

# Connect the mesh to the texture
(folder / "court.mtl").write_text("""newmtl CourtMaterial
Ka 1.0 1.0 1.0
Kd 1.0 1.0 1.0
Ks 0.05 0.05 0.05
Ns 10
d 1.0
illum 2
map_Kd court.png
""")

print("court made")
