import os
import glob
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from transformers import (
    ViTForImageClassification,
    ViTImageProcessor
)


# ============================================================
# PATHS
# ============================================================

BASE_MODEL = r"..\models\vit\vit-base-patch16-224-in21k"

CHECKPOINT_PATH = (
    r"..\models\vit\best_vit_medicinal_plants_converted.pth"
)

UPLOAD_FOLDER = r".\uploads"


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")

print("=" * 70)
print("VIT CONVERTED CHECKPOINT TEST")
print("=" * 70)

print("Device:", device)


# ============================================================
# FIND IMAGE
# ============================================================

image_extensions = [
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.JPG",
    "*.JPEG",
    "*.PNG"
]

image_files = []

for pattern in image_extensions:
    image_files.extend(
        glob.glob(
            os.path.join(
                UPLOAD_FOLDER,
                pattern
            )
        )
    )

if len(image_files) == 0:
    raise FileNotFoundError(
        "No image found in app/uploads/"
    )

image_path = image_files[0]

print("Image:")
print(os.path.abspath(image_path))


# ============================================================
# LOAD PROCESSOR
# ============================================================

processor = ViTImageProcessor.from_pretrained(
    BASE_MODEL
)

print("\nProcessor loaded.")

print(
    "Image mean:",
    processor.image_mean
)

print(
    "Image std:",
    processor.image_std
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading ViT model...")

model = ViTForImageClassification.from_pretrained(
    BASE_MODEL,
    num_labels=40,
    ignore_mismatched_sizes=True
)

print("Base model created.")


# ============================================================
# LOAD CONVERTED CHECKPOINT
# ============================================================

print("\nLoading converted checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu"
)

print(
    "Checkpoint epoch:",
    checkpoint.get("epoch")
)

print(
    "Checkpoint validation accuracy:",
    checkpoint.get("val_accuracy")
)

checkpoint_class_names = checkpoint.get(
    "class_names",
    []
)

print(
    "Checkpoint classes:",
    len(checkpoint_class_names)
)

if checkpoint_class_names:
    print("\nCheckpoint class order:")
    for i, name in enumerate(checkpoint_class_names):
        print(f"{i:02d}: {name}")


# ============================================================
# LOAD WEIGHTS
# ============================================================

load_result = model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=False
)

print("\nCheckpoint weights loaded.")

print("\nMissing keys:")

if len(load_result.missing_keys) == 0:
    print("NONE")
else:
    for key in load_result.missing_keys:
        print(key)

print("\nUnexpected keys:")

if len(load_result.unexpected_keys) == 0:
    print("NONE")
else:
    for key in load_result.unexpected_keys:
        print(key)


# ============================================================
# IMPORTANT CHECK
# ============================================================

if len(load_result.missing_keys) > 0:
    print("\nWARNING:")
    print("Some model parameters are still missing.")

if len(load_result.unexpected_keys) > 0:
    print("\nWARNING:")
    print("Some checkpoint parameters are unexpected.")


# ============================================================
# MOVE MODEL
# ============================================================

model = model.to(device)
model.eval()


# ============================================================
# EXACT PROJECT EVALUATION TRANSFORM
# ============================================================

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=processor.image_mean,
        std=processor.image_std
    )
])


# ============================================================
# LOAD IMAGE
# ============================================================

image = Image.open(
    image_path
).convert("RGB")

print("\nOriginal image size:")
print(image.size)


input_tensor = eval_transform(image)

input_tensor = input_tensor.unsqueeze(0)

input_tensor = input_tensor.to(device)


print("\nInput tensor:")
print(input_tensor.shape)

print(
    "Tensor min:",
    float(input_tensor.min())
)

print(
    "Tensor max:",
    float(input_tensor.max())
)


# ============================================================
# INFERENCE
# ============================================================

with torch.no_grad():

    outputs = model(
        pixel_values=input_tensor
    )

    logits = outputs.logits

    probabilities = F.softmax(
        logits,
        dim=-1
    )

    confidence, predicted_index = (
        probabilities.max(dim=-1)
    )


# ============================================================
# CLASS NAMES
# ============================================================

if checkpoint_class_names:

    class_names = checkpoint_class_names

else:

    class_names = [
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
# TOP 5
# ============================================================

top_k = min(
    5,
    probabilities.shape[-1]
)

top_values, top_indices = torch.topk(
    probabilities,
    top_k,
    dim=-1
)

print("\n" + "=" * 70)
print("TOP 5 PREDICTIONS")
print("=" * 70)

for rank in range(top_k):

    index = int(
        top_indices[0][rank]
    )

    score = float(
        top_values[0][rank]
    )

    name = class_names[index]

    print(
        f"{rank + 1}. "
        f"{name:<20} "
        f"{score * 100:.2f}%"
    )


# ============================================================
# FINAL RESULT
# ============================================================

predicted_index = int(
    predicted_index.item()
)

predicted_name = class_names[
    predicted_index
]

predicted_confidence = float(
    confidence.item()
)


print("\n" + "=" * 70)
print("FINAL RESULT")
print("=" * 70)

print(
    "Predicted plant:",
    predicted_name
)

print(
    "Confidence:",
    f"{predicted_confidence * 100:.2f}%"
)

print("=" * 70)