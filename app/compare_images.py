from pathlib import Path
from PIL import Image, ImageDraw
import random

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
REAL_TEST = ROOT / "real_test"

classes = [
    "Aloevera",
    "Amla",
    "Amruta_Balli",
    "Arali",
    "Ashoka",
    "Ashwagandha",
    "Hibiscus",
    "Rose"
]

random.seed(42)

cell_w = 220
cell_h = 190
columns = 4
rows = len(classes) * 2

sheet = Image.new(
    "RGB",
    (columns * cell_w, rows * cell_h),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, class_name in enumerate(classes):
    for group, folder in enumerate([
        DATASET / class_name,
        REAL_TEST / class_name
    ]):
        images = [
            p for p in folder.rglob("*")
            if p.suffix.lower() in
            [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        ]

        random.shuffle(images)

        row = i * 2 + group
        label = "TRAIN" if group == 0 else "REAL TEST"

        draw.text(
            (10, row * cell_h + 5),
            f"{class_name} - {label}",
            fill="black"
        )

        for j, path in enumerate(images[:3]):
            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail((140, 140))

                x = j * cell_w + 10
                y = row * cell_h + 35

                sheet.paste(img, (x, y))
                draw.text(
                    (x, y + 145),
                    path.name[:25],
                    fill="black"
                )
            except Exception as e:
                print("Error:", path, e)

output = ROOT / "dataset_comparison.png"
sheet.save(output)

print("Contact sheet saved:", output)
