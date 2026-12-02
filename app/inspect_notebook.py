import json
from pathlib import Path

p = Path(r"C:\Users\m\Downloads\medicinal-plant-recognition-project-development.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))

keywords = [
    "DATASET_PATH", "class_to_idx", "ImageFolder", "train_test_split",
    "ViTForImageClassification", "Trainer(", "BEST_MODEL_PATH",
    "torch.save", "state_dict", "label2id", "id2label"
]

for i, cell in enumerate(nb.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue
    src = "".join(cell.get("source", []))
    if any(word.lower() in src.lower() for word in keywords):
        print("\n" + "=" * 70)
        print(f"CELL {i} ({len(src)} characters)")
        print("=" * 70)
        print(src[:8000])
        if len(src) > 8000:
            print("... cell shortened; remaining characters:", len(src) - 8000)
