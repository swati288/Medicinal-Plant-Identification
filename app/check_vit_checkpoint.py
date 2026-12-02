import torch
import os

CHECKPOINT_PATH = r"C:\Users\m\Downloads\medicinal-plant-identification\models\vit\best_vit_medicinal_plants.pth"

print("=" * 60)
print("VIT CHECKPOINT DIAGNOSTIC")
print("=" * 60)

print("Checkpoint:")
print(CHECKPOINT_PATH)

print("\nExists:", os.path.exists(CHECKPOINT_PATH))

if not os.path.exists(CHECKPOINT_PATH):
    print("\nERROR: Checkpoint file does not exist.")
    exit()

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu"
)

print("\nCheckpoint type:")
print(type(checkpoint))

if isinstance(checkpoint, dict):

    print("\nTop-level keys:")
    for key in checkpoint.keys():
        print(" -", key)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        print("\nUsing: model_state_dict")

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        print("\nUsing: state_dict")

    else:
        state_dict = checkpoint
        print("\nUsing checkpoint directly")

    print("\nNumber of parameters:")
    print(len(state_dict))

    print("\nClassifier-related keys:")
    for key in state_dict.keys():
        if "classifier" in key.lower():
            value = state_dict[key]

            print(
                key,
                "shape=",
                tuple(value.shape),
                "mean=",
                value.float().mean().item(),
                "std=",
                value.float().std().item()
            )

    print("\nPooler-related keys:")
    for key in state_dict.keys():
        if "pooler" in key.lower():
            print(key, tuple(state_dict[key].shape))

else:
    print("Checkpoint is not a dictionary.")

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)