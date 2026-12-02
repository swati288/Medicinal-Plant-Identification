import csv
import json
import shutil
from pathlib import Path
from inference import predict_plant

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
CSV_PATH = BASE_DIR / "best_demo_images.csv"
OUTPUT_DIR = APP_DIR / "static" / "demo_all"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

# Use only candidates previously marked as correct, then verify again.
rows = [
    r for r in rows
    if str(r.get("correct", "")).strip().lower() in ("true", "1", "yes")
]

rows.sort(
    key=lambda r: float(r.get("confidence_percent", 0) or 0),
    reverse=True
)

verified = {}
failed = []

for row in rows:
    actual = row["actual_folder"].strip()

    if actual in verified:
        continue

    raw_path = Path(row["image_path"])
    source = raw_path if raw_path.is_absolute() else BASE_DIR / raw_path

    if not source.exists():
        # Handle CSV paths written relative to the app folder.
        source = APP_DIR / raw_path

    if not source.exists():
        print("Missing image:", row["image_path"])
        continue

    try:
        result = predict_plant(str(source))
        predicted = result["plant_name"]

        if predicted != actual:
            print(f"REJECTED: {actual} image predicted as {predicted}")
            continue

        destination_name = f"{actual}{source.suffix.lower()}"
        destination = OUTPUT_DIR / destination_name
        shutil.copy2(source, destination)

        verified[actual] = {
            "plant": actual,
            "filename": destination_name,
            "predicted": predicted,
            "confidence": result["confidence"],
            "scientific_name": result["scientific_name"],
            "description": result["description"],
            "uses": result["uses"]
        }

        print(
            f"VERIFIED: {actual} | "
            f"{result['scientific_name']} | "
            f"{result['confidence']}%"
        )

    except Exception as e:
        print(f"ERROR on {source}: {e}")

with MANIFEST_PATH.open("w", encoding="utf-8") as f:
    json.dump(
        list(verified.values()),
        f,
        indent=2,
        ensure_ascii=False
    )

all_classes = sorted(set(r["actual_folder"].strip() for r in rows))
missing = sorted(set(all_classes) - set(verified))

print("\n========== FINAL REPORT ==========")
print(f"Verified classes: {len(verified)}")
print(f"Classes without a verified image: {len(missing)}")

if missing:
    print("Missing:", ", ".join(missing))
else:
    print("All candidate classes have a verified example.")

print("Manifest:", MANIFEST_PATH)
