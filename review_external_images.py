from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

root = Path("..").resolve()
csv_path = root / "real_test_results.csv"
df = pd.read_csv(csv_path)

plants = ["Aloevera", "Amla", "Amruta_Balli", "Arali", "Ashoka"]
items = df[df["actual"].isin(plants)].copy()

thumb_w, thumb_h = 220, 220
label_h = 65
cols = 4
rows = (len(items) + cols - 1) // cols

sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
draw = ImageDraw.Draw(sheet)

for i, (_, row) in enumerate(items.iterrows()):
    path = Path(row["image"])
    x = (i % cols) * thumb_w
    y = (i // cols) * (thumb_h + label_h)

    try:
        with Image.open(path) as source:
            im = ImageOps.contain(source.convert("RGB"), (thumb_w - 10, thumb_h - 10))
        sheet.paste(im, (x + (thumb_w - im.width) // 2, y + 5))
    except Exception as e:
        draw.text((x + 5, y + 10), "Could not open image", fill="red")

    lines = [
        f"Actual: {row['actual']}",
        f"Predicted: {row['predicted']}",
        f"Confidence: {row['confidence_percent']}%",
    ]
    for j, line in enumerate(lines):
        draw.text((x + 5, y + thumb_h + j * 18), line, fill="black")

out = root / "first_five_review.jpg"
sheet.save(out)
print("Images reviewed:", len(items))
print("Contact sheet saved to:", out)
