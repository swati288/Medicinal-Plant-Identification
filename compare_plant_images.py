from pathlib import Path
from PIL import Image, ImageDraw
import math

BASE_DIR = Path(__file__).resolve().parent
CLASSES = ["Amruta_Balli", "Brahmi", "Henna", "Tulasi"]

for class_name in CLASSES:
    print(f"\nProcessing {class_name}...")

    training_images = sorted((BASE_DIR / "dataset" / class_name).glob("*"))[:5]
    real_images = sorted((BASE_DIR / "real_test" / class_name).glob("*"))[:5]

    images = (
        [("TRAINING", p) for p in training_images if p.is_file()] +
        [("REAL TEST", p) for p in real_images if p.is_file()]
    )

    if not images:
        print("No images found.")
        continue

    thumb_w, thumb_h = 220, 180
    label_h, gap, columns = 35, 15, 5
    rows = math.ceil(len(images) / columns)

    sheet = Image.new(
        "RGB",
        (columns * (thumb_w + gap) + gap,
         rows * (thumb_h + label_h + gap) + gap),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, (source, path) in enumerate(images):
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((thumb_w, thumb_h))

            x = gap + (i % columns) * (thumb_w + gap)
            y = gap + (i // columns) * (thumb_h + label_h + gap)

            px = x + (thumb_w - img.width) // 2
            py = y + (thumb_h - img.height) // 2

            sheet.paste(img, (px, py))
            draw.text(
                (x, y + thumb_h + 5),
                f"{source}: {path.name}",
                fill="black"
            )
        except Exception as error:
            print(f"Error loading {path}: {error}")

    output = BASE_DIR / f"{class_name}_comparison.jpg"
    sheet.save(output, quality=95)
    print(f"Created: {output}")

print("\nAll comparison sheets created.")
