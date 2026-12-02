import torch
from inference import CLASS_NAMES, CHECKPOINT_PATH

print("\nACTIVE CHECKPOINT:", CHECKPOINT_PATH)
checkpoint = torch.load(
    CHECKPOINT_PATH, map_location="cpu", weights_only=True
)

print("\nCheckpoint keys:", list(checkpoint.keys()))
saved_classes = checkpoint.get("class_names")

if saved_classes is None:
    print("WARNING: Checkpoint has no saved class_names.")
else:
    print("Saved class count:", len(saved_classes))
    print("Inference class count:", len(CLASS_NAMES))
    print("Class order matches:", list(saved_classes) == list(CLASS_NAMES))

    if list(saved_classes) != list(CLASS_NAMES):
        print("\nFirst differences:")
        for i, (saved, current) in enumerate(zip(saved_classes, CLASS_NAMES)):
            if saved != current:
                print(f"Index {i}: checkpoint={saved}, inference={current}")
