import os
import random
import torch
from pathlib import Path
from PIL import Image
from inference import classifier, CHECKPOINT_PATH, BASE_DIR

plants = [
    "Aloevera",
    "Amla",
    "Amruta_Balli",
    "Arali",
    "Ashoka",
]

print("\nCHECKPOINT:", CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH, map_location="cpu", weights_only=True
)
print("Epoch:", checkpoint.get("epoch", "Not recorded"))
print("Saved validation accuracy:",
      checkpoint.get("val_accuracy", "Not recorded"))

dataset = Path(BASE_DIR) / "dataset"
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
random.seed(42)

total = 0
correct = 0

for plant in plants:
    folder = dataset / plant

    if not folder.is_dir():
        print(f"\n{plant}: FOLDER NOT FOUND: {folder}")
        continue

    images = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]
    random.shuffle(images)
    samples = images[:10]

    if not samples:
        print(f"\n{plant}: NO IMAGES FOUND")
        continue

    plant_correct = 0
    print(f"\n--- {plant} ({len(samples)} images tested) ---")

    for path in samples:
        try:
            result = classifier.predict(Image.open(path).convert("RGB"))
            predicted = result["plant_name"]
            confidence = result["confidence"]
            is_correct = predicted == plant

            total += 1
            correct += int(is_correct)
            plant_correct += int(is_correct)

            print(
                f"{path.name} | predicted={predicted} "
                f"| confidence={confidence}% "
                f"| {'CORRECT' if is_correct else 'WRONG'}"
            )
        except Exception as e:
            print(f"{path.name} | ERROR: {e}")

    print(f"RESULT: {plant_correct}/{len(samples)} correct")

print("\n==============================")
print(f"OVERALL: {correct}/{total} correct")
if total:
    print(f"ACCURACY: {correct / total * 100:.2f}%")
print("==============================")
