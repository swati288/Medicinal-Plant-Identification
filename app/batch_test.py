import os
import csv
import json
from pathlib import Path
from PIL import Image
from inference import predict_plant
from yolo_box import annotate_plant

app_dir = Path(__file__).resolve().parent
demo_dir = app_dir / "static" / "demo_all"
output_dir = app_dir / "batch_test_results"
annotated_dir = output_dir / "annotated"
annotated_dir.mkdir(parents=True, exist_ok=True)

# Load known labels from the gallery manifest when available.
manifest_path = demo_dir / "manifest.json"
manifest = {}
if manifest_path.exists():
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            manifest = data
    except Exception as exc:
        print("Could not read manifest:", exc)

def expected_label(filename):
    item = manifest.get(filename)
    if isinstance(item, dict):
        return str(item.get("plant_name") or item.get("label") or item.get("name") or "")
    if isinstance(item, str):
        return item
    return Path(filename).stem

rows = []
images = sorted(
    p for p in demo_dir.iterdir()
    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
)

for index, image_path in enumerate(images, 1):
    print(f"[{index}/{len(images)}] Testing {image_path.name}")
    try:
        with Image.open(image_path) as im:
            im.load()
            rgb = im.convert("RGB")
            result = predict_plant(rgb)

            output_path = annotated_dir / f"{image_path.stem}_boxes.jpg"
            annotate_plant(rgb, str(output_path))

        predicted = (
            result.get("plant_name")
            or result.get("predicted_plant")
            or result.get("class_name")
            or result.get("prediction")
            or "Unknown"
        )
        confidence = (
            result.get("confidence")
            or result.get("confidence_score")
            or result.get("probability")
            or ""
        )

        rows.append({
            "filename": image_path.name,
            "expected_label_from_filename": expected_label(image_path.name),
            "predicted_plant": predicted,
            "confidence_as_returned": confidence,
            "annotated_image": str(output_path.relative_to(app_dir)),
            "status": "OK"
        })
    except Exception as exc:
        print("ERROR:", exc)
        rows.append({
            "filename": image_path.name,
            "expected_label_from_filename": expected_label(image_path.name),
            "predicted_plant": "",
            "confidence_as_returned": "",
            "annotated_image": "",
            "status": f"ERROR: {exc}"
        })

report_path = output_dir / "batch_test_report.csv"
with report_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "filename", "expected_label_from_filename", "predicted_plant",
        "confidence_as_returned", "annotated_image", "status"
    ])
    writer.writeheader()
    writer.writerows(rows)

print()
print(f"Finished. Images tested: {len(rows)}")
print("Report:", report_path)
print("Annotated images:", annotated_dir)
