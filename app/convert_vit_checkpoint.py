import os
import torch

# ============================================================
# PATHS
# ============================================================

CHECKPOINT_PATH = r"..\models\vit\best_vit_medicinal_plants.pth"

OUTPUT_PATH = r"..\models\vit\best_vit_medicinal_plants_converted.pth"


print("=" * 70)
print("VIT CHECKPOINT CONVERSION")
print("=" * 70)

print("\nInput checkpoint:")
print(os.path.abspath(CHECKPOINT_PATH))


# ============================================================
# CHECK FILE
# ============================================================

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found:\n{os.path.abspath(CHECKPOINT_PATH)}"
    )


# ============================================================
# LOAD
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu"
)

print("\nCheckpoint loaded successfully.")

print("\nCheckpoint keys:")

for key in checkpoint.keys():
    print(" ", key)


# ============================================================
# STATE DICTIONARY
# ============================================================

state_dict = checkpoint["model_state_dict"]

print(
    "\nOriginal parameter count:",
    len(state_dict)
)


# ============================================================
# CONVERT KEYS
# ============================================================

converted_state_dict = {}

converted_count = 0
unchanged_count = 0


for old_key, value in state_dict.items():

    new_key = old_key

    # --------------------------------------------------------
    # Query
    # --------------------------------------------------------

    new_key = new_key.replace(
        ".attention.attention.query.",
        ".attention.q_proj."
    )

    # --------------------------------------------------------
    # Key
    # --------------------------------------------------------

    new_key = new_key.replace(
        ".attention.attention.key.",
        ".attention.k_proj."
    )

    # --------------------------------------------------------
    # Value
    # --------------------------------------------------------

    new_key = new_key.replace(
        ".attention.attention.value.",
        ".attention.v_proj."
    )

    # --------------------------------------------------------
    # Attention output
    # --------------------------------------------------------

    new_key = new_key.replace(
        ".attention.output.dense.",
        ".attention.o_proj."
    )

    # --------------------------------------------------------
    # MLP layer 1
    # --------------------------------------------------------

    new_key = new_key.replace(
        ".intermediate.dense.",
        ".mlp.fc1."
    )

    # --------------------------------------------------------
    # MLP layer 2
    # --------------------------------------------------------

    new_key = new_key.replace(
        ".output.dense.",
        ".mlp.fc2."
    )

    # --------------------------------------------------------
    # Encoder layer
    # --------------------------------------------------------

    if new_key.startswith("vit.encoder.layer."):

        new_key = new_key.replace(
            "vit.encoder.layer.",
            "vit.layers.",
            1
        )

    converted_state_dict[new_key] = value

    if new_key != old_key:

        converted_count += 1

    else:

        unchanged_count += 1


# ============================================================
# CREATE NEW CHECKPOINT
# ============================================================

converted_checkpoint = checkpoint.copy()

converted_checkpoint[
    "model_state_dict"
] = converted_state_dict


# ============================================================
# SAVE
# ============================================================

torch.save(
    converted_checkpoint,
    OUTPUT_PATH
)


# ============================================================
# RESULT
# ============================================================

print("\n" + "=" * 70)
print("CONVERSION COMPLETE")
print("=" * 70)

print(
    "Original parameters :",
    len(state_dict)
)

print(
    "Converted parameters:",
    converted_count
)

print(
    "Unchanged parameters:",
    unchanged_count
)

print("\nOutput:")
print(os.path.abspath(OUTPUT_PATH))

print(
    "\nOutput exists:",
    os.path.exists(OUTPUT_PATH)
)

if os.path.exists(OUTPUT_PATH):

    size_mb = (
        os.path.getsize(OUTPUT_PATH)
        / (1024 * 1024)
    )

    print(
        "Output size:",
        round(size_mb, 2),
        "MB"
    )

print("\nConversion finished.")