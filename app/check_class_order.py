from pathlib import Path
import torch
import ast

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT = BASE_DIR / "models" / "vit" / "best_vit_medicinal_plants_converted.pth"
INFERENCE_FILE = Path(__file__).parent / "inference.py"

# Read class names defined in inference.py without loading the model
source = INFERENCE_FILE.read_text(encoding="utf-8")
tree = ast.parse(source)

inference_classes = None
for node in tree.body:
    if isinstance(node, ast.Assign):
        if any(isinstance(t, ast.Name) and t.id == "CLASS_NAMES" for t in node.targets):
            inference_classes = ast.literal_eval(node.value)
            break

checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
saved_classes = checkpoint.get("class_names") if isinstance(checkpoint, dict) else None

print("Checkpoint:", CHECKPOINT)
print("Checkpoint contains class names:", saved_classes is not None)
print("Inference class count:", len(inference_classes or []))

if saved_classes:
    print("Checkpoint class count:", len(saved_classes))
    print("\nClass order matches:", saved_classes == inference_classes)

    if saved_classes != inference_classes:
        print("\nDifferences by index:")
        for i, (saved, current) in enumerate(zip(saved_classes, inference_classes)):
            if saved != current:
                print(f"Index {i}: checkpoint={saved!r}, inference={current!r}")

        if len(saved_classes) != len(inference_classes):
            print("The two lists have different lengths.")
else:
    print("The converted checkpoint has no class_names metadata.")
    print("We will check the original checkpoint metadata next.")