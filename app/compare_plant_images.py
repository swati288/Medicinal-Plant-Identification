
from pathlib import Path
from PIL import Image, ImageDraw
import math

BASE_DIR = Path(__file__).resolve().parent

CLASSES = ["Amruta_Balli", "Brahmi", "Henna", "Tulasi"]

REAL_TEST_DIR = BASE_DIR / "real_test"
TRAIN_DIR = BASE_DIR / "dataset"

THUMB_WIDTH = 220
THUMB_HEIGHT = 180
LABEL_HEIGHT = 35
GAP = 15

for class_name in CLASSES:
    print(f"Creating comparison for {class_name}...")

    training_images = sorted(
        (TRAIN_DIR / class_name).glob("*")
    )[:5]

    real_images = sorted(
        (REAL_TEST_DIR / class_name).glob("*")
    )[:5]

    images = (
        [("TRAINING", path) for path in training_images] +
        [("REAL TEST", path) for path in real_images]
    )

    if not images:
        print(f"No images found for {class_name}")
        continue

    columns = 5
    rows = math.ceil(len(images) / columns)

    sheet_width = columns * (THUMB_WIDTH + GAP) + GAP
    sheet_height = rows * (THUMB_HEIGHT + LABEL_HEIGHT + GAP) + GAP

    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)

    for index, (source, image_path) in enumerate(images):
        try:
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

            col = index % columns
            row = index // columns

            x = GAP + col * (THUMB_WIDTH + GAP)
            y = GAP + row * (THUMB_HEIGHT + LABEL_HEIGHT + GAP)

            image_x = x + (THUMB_WIDTH - image.width) // 2
            image_y = y + (THUMB_HEIGHT - image.height) // 2

            sheet.paste(image, (image_x, image_y))

            draw.text(
                (x, y + THUMB_HEIGHT + 5),
                f"{source}: {image_path.name}",
                fill="black"
            )

        except Exception as error:
            print(f"Could not load {image_path}: {error}")

    output_path = BASE_DIR / f"{class_name}_comparison.jpg"
    sheet.save(output_path, quality=95)

    print(f"Saved: {output_path}")

print("\nAll comparison sheets created.")
