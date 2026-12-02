from pathlib import Path
from collections import defaultdict
import hashlib
import random
import ast

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).with_name("train_improved_model.py")

# Read the exact constants from the original training script
tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))

constants = {}

for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                if target.id in ("CLASS_NAMES", "IMAGE_EXTENSIONS", "SEED"):
                    constants[target.id] = ast.literal_eval(node.value)

CLASS_NAMES = constants["CLASS_NAMES"]
IMAGE_EXTENSIONS = set(constants["IMAGE_EXTENSIONS"])
SEED = constants["SEED"]

random.seed(SEED)

hash_groups = defaultdict(list)

print("Reproducing original training-validation split...")

for label, class_name in enumerate(CLASS_NAMES):
    folder = ROOT / "dataset" / class_name

    images = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    random.shuffle(images)

    split_index = max(
        1,
        min(len(images) - 1, int(len(images) * 0.8))
    )

    train_images = images[:split_index]
    val_images = images[split_index:]

    for path in train_images:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_groups[digest].append(("TRAIN", path))

    for path in val_images:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_groups[digest].append(("VALIDATION", path))

train_only = 0
val_only = 0
leakage = 0

for digest, entries in hash_groups.items():
    locations = {split for split, path in entries}

    if len(entries) > 1:
        if locations == {"TRAIN"}:
            train_only += 1
        elif locations == {"VALIDATION"}:
            val_only += 1
        else:
            leakage += 1
            print("\nDUPLICATE LEAKAGE:")
            for split, path in entries:
                print(f"  {split}: {path.relative_to(ROOT)}")

print("\n========== RESULTS ==========")
print("Duplicate groups entirely in training:", train_only)
print("Duplicate groups entirely in validation:", val_only)
print("Duplicate groups crossing both sets:", leakage)

if leakage:
    print("\nWARNING: Exact duplicate leakage exists.")
else:
    print("\nNo exact duplicate leakage detected.")

