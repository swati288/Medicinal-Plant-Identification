from pathlib import Path
from PIL import Image
import csv
import random
from inference import predict_plant

BASE = Path(__file__).resolve().parent.parent
DATASET = BASE / "dataset"
OUT = BASE / "best_demo_images.csv"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def canonical(name):
    s = "".join(c.lower() for c in str(name) if c.isalnum())
    aliases = {
        "avacado": "avocado",
        "gauva": "guava",
        "woodsorel": "woodsorrel",
        "lemon_grass": "lemongrass",
    }
    return aliases.get(s, s)

if not DATASET.exists():
    raise SystemExit(f"Dataset folder not found: {DATASET}")

random.seed(42)
rows = []
folders = sorted(p for p in DATASET.iterdir() if p.is_dir())
print(f"Found {len(folders)} plant folders. Testing up to 5 images per folder...")

for folder in folders:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        print(f"NO IMAGES: {folder.name}")
        continue

    sample = files if len(files) <= 5 else random.sample(files, 5)
    matches = []

    for path in sample:
        try:
            with Image.open(path) as im:
                result = predict_plant(im.convert("RGB"))

            predicted = str(result.get("plant_name", ""))
            confidence = float(result.get("confidence", 0))
            if confidence <= 1:
                confidence *= 100

            correct = canonical(predicted) == canonical(folder.name)
            row = {
                "actual_folder": folder.name,
                "predicted": predicted,
                "confidence_percent": round(confidence, 2),
                "correct": correct,
                "image_path": str(path.resolve()),
            }
            rows.append(row)
            if correct:
                matches.append(row)

        except Exception as e:
            print(f"ERROR: {path.name}: {e}")

    if matches:
        best = max(matches, key=lambda r: r["confidence_percent"])
        print(f"OK  {folder.name}: {best['confidence_percent']}% - {best['image_path']}")
    else:
        print(f"NO MATCH in sampled 5: {folder.name}")

with OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "actual_folder", "predicted", "confidence_percent", "correct", "image_path"
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nTested {len(rows)} images across {len(folders)} folders.")
print(f"Full results saved to: {OUT}")
print("Filter rows where correct=True to find matching images.")
