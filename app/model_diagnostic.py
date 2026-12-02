import os
import torch

from transformers import (
    ViTImageProcessor,
    ViTForImageClassification
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

VIT_BASE_PATH = os.path.join(
    BASE_DIR,
    "models",
    "vit",
    "vit-base-patch16-224-in21k"
)

CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "models",
    "vit",
    "best_vit_medicinal_plants_converted.pth"
)


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "Aloevera",
    "Amla",
    "Amruta_Balli",
    "Arali",
    "Ashoka",
    "Ashwagandha",
    "Avacado",
    "Bamboo",
    "Basale",
    "Betel",
    "Betel_Nut",
    "Brahmi",
    "Castor",
    "Curry_Leaf",
    "Doddapatre",
    "Ekka",
    "Ganike",
    "Gauva",
    "Geranium",
    "Henna",
    "Hibiscus",
    "Honge",
    "Insulin",
    "Jasmine",
    "Lemon",
    "Lemon_grass",
    "Mango",
    "Mint",
    "Nagadali",
    "Neem",
    "Nithyapushpa",
    "Nooni",
    "Pappaya",
    "Pepper",
    "Pomegranate",
    "Raktachandini",
    "Rose",
    "Sapota",
    "Tulasi",
    "Wood_sorel"
]


# ============================================================
# CHECK FILES
# ============================================================

print("=" * 70)
print("VIT MODEL DIAGNOSTIC")
print("=" * 70)

print("\nBase model:")
print(VIT_BASE_PATH)

print("\nBase model exists:")
print(os.path.exists(VIT_BASE_PATH))

print("\nCheckpoint:")
print(CHECKPOINT_PATH)

print("\nCheckpoint exists:")
print(os.path.exists(CHECKPOINT_PATH))


if not os.path.exists(VIT_BASE_PATH):

    raise FileNotFoundError(
        "ViT base model was not found."
    )


if not os.path.exists(CHECKPOINT_PATH):

    raise FileNotFoundError(
        "ViT trained checkpoint was not found."
    )


# ============================================================
# LOAD PROCESSOR
# ============================================================

print("\n" + "=" * 70)
print("LOADING PROCESSOR")
print("=" * 70)

processor = ViTImageProcessor.from_pretrained(
    VIT_BASE_PATH
)

print("✓ Processor loaded")

print("\nImage mean:")
print(processor.image_mean)

print("\nImage std:")
print(processor.image_std)

print("\nImage size:")
print(processor.size)


# ============================================================
# CREATE MODEL
# ============================================================

print("\n" + "=" * 70)
print("CREATING VIT MODEL")
print("=" * 70)

model = ViTForImageClassification.from_pretrained(
    VIT_BASE_PATH,
    num_labels=len(CLASS_NAMES),
    ignore_mismatched_sizes=True
)

print("✓ Model created")


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINED CHECKPOINT")
print("=" * 70)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu"
)

print("\nCheckpoint type:")
print(type(checkpoint))

print("\nCheckpoint keys:")

if isinstance(checkpoint, dict):

    for key in checkpoint.keys():

        print(
            " -",
            key
        )


# ============================================================
# GET STATE DICT
# ============================================================

if "model_state_dict" in checkpoint:

    state_dict = checkpoint[
        "model_state_dict"
    ]

else:

    state_dict = checkpoint


# ============================================================
# LOAD WEIGHTS
# ============================================================

print("\nLoading trained weights...")

missing_keys, unexpected_keys = model.load_state_dict(
    state_dict,
    strict=False
)


print("\nMissing keys:")
print(len(missing_keys))

if missing_keys:

    for key in missing_keys[:20]:

        print(
            " ",
            key
        )


print("\nUnexpected keys:")
print(len(unexpected_keys))

if unexpected_keys:

    for key in unexpected_keys[:20]:

        print(
            " ",
            key
        )


# ============================================================
# CLASSIFIER CHECK
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFIER CHECK")
print("=" * 70)

classifier_weight = (
    model.classifier.weight.detach()
)

classifier_bias = (
    model.classifier.bias.detach()
)

print(
    "Classifier weight shape:",
    tuple(
        classifier_weight.shape
    )
)

print(
    "Classifier bias shape:",
    tuple(
        classifier_bias.shape
    )
)


# ============================================================
# CHECK CLASS COUNT
# ============================================================

print("\nExpected classes:")
print(len(CLASS_NAMES))

print("\nClassifier output classes:")
print(
    model.config.num_labels
)


# ============================================================
# CHECK CLASS ORDER
# ============================================================

print("\n" + "=" * 70)
print("CLASS ORDER")
print("=" * 70)

for index, name in enumerate(
    CLASS_NAMES
):

    print(
        f"{index:02d}: {name}"
    )


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("DIAGNOSTIC RESULT")
print("=" * 70)

if len(missing_keys) == 0:

    print(
        "✓ No missing checkpoint weights"
    )

else:

    print(
        "⚠ Missing checkpoint weights"
    )


if len(unexpected_keys) == 0:

    print(
        "✓ No unexpected checkpoint weights"
    )

else:

    print(
        "⚠ Unexpected checkpoint weights"
    )


if (
    tuple(classifier_weight.shape)
    == (40, 768)
):

    print(
        "✓ Classifier shape is correct: (40, 768)"
    )

else:

    print(
        "⚠ Classifier shape is unexpected"
    )


if len(CLASS_NAMES) == 40:

    print(
        "✓ 40 class names available"
    )

else:

    print(
        "⚠ Class count is not 40"
    )


print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)