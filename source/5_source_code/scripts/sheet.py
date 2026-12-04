"""Contact sheet of annotated results: rows = conditions, columns = 3 images."""
import os, sys
from PIL import Image, ImageDraw
folder, tag, dest = sys.argv[1:4]
W, H = 528, 432
sheet = Image.new("RGB", (W * 3, H * 4), "white")
for r, cond in enumerate(["day_dry", "day_rain", "night_dry", "night_rain"]):
    names = sorted(f for f in os.listdir(folder) if f.startswith(f"{tag}__{cond}"))[:3]
    for c, n in enumerate(names):
        sheet.paste(Image.open(os.path.join(folder, n)).convert("RGB").resize((W, H)), (c * W, r * H))
    ImageDraw.Draw(sheet).text((5, r * H + 5), cond, fill="yellow")
sheet.save(dest, quality=90)
