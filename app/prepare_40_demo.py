from pathlib import Path
from PIL import Image
import csv
import shutil
import re

app_dir = Path(__file__).resolve().parent
project_dir = app_dir.parent
csv_path = project_dir / "best_demo_images.csv"
output_dir = app_dir / "static" / "demo_all"
output_dir.mkdir(parents=True, exist_ok=True)

with csv_path.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

best = {}
for row in rows:
    if row["correct"].strip().lower() != "true":
        continue
    name = row["actual_folder"]
    if name not in best or float(row["confidence_percent"]) > float(best[name]["confidence_percent"]):
        best[name] = row

manifest = []
for name, row in sorted(best.items()):
    source = Path(row["image_path"])
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    target_name = safe_name + source.suffix.lower()
    target = output_dir / target_name

    if not source.is_file():
        print("MISSING:", source)
        continue

    shutil.copy2(source, target)
    manifest.append({
        "plant": name,
        "filename": target_name,
        "confidence": row["confidence_percent"],
    })
    print(f"{name}: {row['confidence_percent']}% -> {target_name}")

import json
with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print(f"\nPrepared {len(manifest)} plant samples in {output_dir}")
