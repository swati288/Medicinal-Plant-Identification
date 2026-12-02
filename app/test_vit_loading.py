import os
import glob
import torch

from PIL import Image
from torchvision import transforms

from transformers import (
    ViTImageProcessor,
    ViTForImageClassification
)


# ============================================================
# PATHS
# ============================================================

BASE_MODEL_PATH = (
    r"C:\Users\m\Downloads\medicinal-plant-identification"
    r"\models\vit\vit-base-patch16-224-in21k"
)

CHECKPOINT_PATH = (
    r"C:\Users\m\Downloads\medicinal-plant-identification"
    r"\models\vit\best_vit_medicinal_plants.pth"
)

UPLOAD_FOLDER = (
    r"C:\Users\m\Downloads\medicinal-plant-identification"
    r"\app\uploads"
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
# FIND IMAGE
# ============================================================

extensions = [
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.JPG",
    "*.JPEG",
    "*.PNG"
]

image_files = []

for ext in extensions:
    image_files.extend(
        glob.glob(
            os.path.join(
                UPLOAD_FOLDER,
                ext
            )
        )
    )

if not image_files:

    print("=" * 60)
    print("NO IMAGE FOUND")
    print("=" * 60)

    print("Upload an image to:")
    print(UPLOAD_FOLDER)

    raise SystemExit


IMAGE_PATH = image_files[0]


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")

print("=" * 60)
print("VIT EXACT TRAINING-PREPROCESSING TEST")
print("=" * 60)

print("Device:", device)
print("Image:", IMAGE_PATH)


# ============================================================
# LOAD PROCESSOR
# ============================================================

processor = ViTImageProcessor.from_pretrained(
    BASE_MODEL_PATH,
    local_files_only=True
)

print("\nProcessor loaded.")

print("Processor image mean:")
print(processor.image_mean)

print("Processor image std:")
print(processor.image_std)


# ============================================================
# LOAD MODEL
# ============================================================

model = ViTForImageClassification.from_pretrained(
    BASE_MODEL_PATH,
    num_labels=40,
    ignore_mismatched_sizes=True,
    local_files_only=True
)

model.to(device)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nTrained checkpoint loaded.")

print(
    "Checkpoint epoch:",
    checkpoint["epoch"]
)

print(
    "Validation accuracy:",
    checkpoint["val_accuracy"]
)

print(
    "Number of classes:",
    checkpoint["num_classes"]
)


# ============================================================
# LOAD IMAGE
# ============================================================

image = Image.open(
    IMAGE_PATH
).convert("RGB")

print("\nOriginal image size:")
print(image.size)


# ============================================================
# EXACT EVALUATION TRANSFORM
# ============================================================

# This is copied from the project's actual
# validation/test preprocessing.

eval_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=processor.image_mean,
        std=processor.image_std
    )

])


# ============================================================
# APPLY PREPROCESSING
# ============================================================

pixel_values = eval_transform(
    image
).unsqueeze(0)

pixel_values = pixel_values.to(device)

print("\nProcessed tensor shape:")
print(tuple(pixel_values.shape))

print(
    "Tensor min:",
    pixel_values.min().item()
)

print(
    "Tensor max:",
    pixel_values.max().item()
)


# ============================================================
# INFERENCE
# ============================================================

with torch.no_grad():

    outputs = model(
        pixel_values=pixel_values
    )

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]


# ============================================================
# TOP 5
# ============================================================

values, indices = torch.topk(
    probabilities,
    5
)


print("\n")
print("=" * 60)
print("EXACT PROJECT PREPROCESSING RESULT")
print("=" * 60)

for rank, (value, index) in enumerate(
    zip(values, indices),
    start=1
):

    class_name = CLASS_NAMES[
        index.item()
    ]

    confidence = value.item() * 100

    print(
        f"{rank}. "
        f"{class_name:<20} "
        f"{confidence:.2f}%"
    )


# ============================================================
# FINAL RESULT
# ============================================================

predicted_index = torch.argmax(
    probabilities
).item()

predicted_class = CLASS_NAMES[
    predicted_index
]

predicted_confidence = (
    probabilities[predicted_index].item()
    * 100
)


print("\n")
print("=" * 60)
print("FINAL RESULT")
print("=" * 60)

print(
    "Prediction:",
    predicted_class
)

print(
    f"Confidence: {predicted_confidence:.2f}%"
)

print("=" * 60)