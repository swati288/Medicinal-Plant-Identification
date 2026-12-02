import os
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification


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

# Current external image
TEST_IMAGE = os.path.join(
    os.path.dirname(__file__),
    "uploads",
    "aloevera.jpg"
)


# ============================================================
# CLASSES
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
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("VIT EXTERNAL IMAGE TEST")
print("=" * 70)

print("Device:", device)
print("Image:", TEST_IMAGE)


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(TEST_IMAGE):

    raise FileNotFoundError(
        f"Image not found:\n{TEST_IMAGE}"
    )

if not os.path.exists(VIT_BASE_PATH):

    raise FileNotFoundError(
        f"ViT base model not found:\n{VIT_BASE_PATH}"
    )

if not os.path.exists(CHECKPOINT_PATH):

    raise FileNotFoundError(
        f"ViT checkpoint not found:\n{CHECKPOINT_PATH}"
    )


# ============================================================
# LOAD PROCESSOR
# ============================================================

print("\nLoading processor...")

processor = ViTImageProcessor.from_pretrained(
    VIT_BASE_PATH
)

print("✓ Processor loaded")

print("Image mean:", processor.image_mean)
print("Image std :", processor.image_std)
print("Image size:", processor.size)


# ============================================================
# CREATE MODEL
# ============================================================

print("\nLoading model...")

model = ViTForImageClassification.from_pretrained(
    VIT_BASE_PATH,
    num_labels=40,
    ignore_mismatched_sizes=True
)


# ============================================================
# LOAD TRAINED CHECKPOINT
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

if "model_state_dict" in checkpoint:

    state_dict = checkpoint[
        "model_state_dict"
    ]

else:

    state_dict = checkpoint


missing, unexpected = model.load_state_dict(
    state_dict,
    strict=False
)

print("Missing keys:", len(missing))
print("Unexpected keys:", len(unexpected))

if missing:

    print("\nFirst missing keys:")

    for key in missing[:10]:

        print(key)

if unexpected:

    print("\nFirst unexpected keys:")

    for key in unexpected[:10]:

        print(key)


model.to(device)
model.eval()

print("✓ Trained checkpoint loaded")


# ============================================================
# LOAD IMAGE
# ============================================================

print("\nLoading image...")

image = Image.open(
    TEST_IMAGE
).convert("RGB")

print("Original image size:", image.size)


# ============================================================
# PROCESS IMAGE
# ============================================================

inputs = processor(
    images=image,
    return_tensors="pt"
)

pixel_values = inputs[
    "pixel_values"
].to(device)

print(
    "Input tensor:",
    tuple(pixel_values.shape)
)

print(
    "Tensor min:",
    float(pixel_values.min())
)

print(
    "Tensor max:",
    float(pixel_values.max())
)


# ============================================================
# PREDICTION
# ============================================================

with torch.no_grad():

    outputs = model(
        pixel_values=pixel_values
    )

logits = outputs.logits

probabilities = torch.softmax(
    logits,
    dim=-1
)

top_probabilities, top_indices = torch.topk(
    probabilities,
    k=5,
    dim=-1
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TOP 5 PREDICTIONS")
print("=" * 70)

for rank in range(5):

    index = int(
        top_indices[0][rank]
    )

    probability = float(
        top_probabilities[0][rank]
    )

    print(
        f"{rank + 1}. "
        f"{CLASS_NAMES[index]:20s} "
        f"{probability * 100:.2f}%"
    )


# ============================================================
# FINAL RESULT
# ============================================================

best_index = int(
    top_indices[0][0]
)

best_probability = float(
    top_probabilities[0][0]
)

print("\n" + "=" * 70)
print("FINAL RESULT")
print("=" * 70)

print(
    "Predicted plant:",
    CLASS_NAMES[best_index]
)

print(
    f"Confidence: "
    f"{best_probability * 100:.2f}%"
)

print("=" * 70)