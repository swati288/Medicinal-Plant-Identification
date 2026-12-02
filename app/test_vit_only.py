import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_MODEL_PATH = r"C:\Users\m\Downloads\medicinal-plant-identification\models\vit\vit-base-patch16-224-in21k"

CHECKPOINT_PATH = r"C:\Users\m\Downloads\medicinal-plant-identification\models\vit\best_vit_medicinal_plants.pth"

IMAGE_PATH = r"C:\Users\m\Downloads\medicinal-plant-identification\app\uploads\aloe.jpg"


# --------------------------------------------------
# CLASS NAMES
# --------------------------------------------------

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


# --------------------------------------------------
# DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# --------------------------------------------------
# LOAD PROCESSOR
# --------------------------------------------------

processor = ViTImageProcessor.from_pretrained(
    BASE_MODEL_PATH,
    local_files_only=True
)


# --------------------------------------------------
# LOAD BASE MODEL
# --------------------------------------------------

model = ViTForImageClassification.from_pretrained(
    BASE_MODEL_PATH,
    num_labels=len(CLASS_NAMES),
    ignore_mismatched_sizes=True,
    local_files_only=True
)


# --------------------------------------------------
# LOAD TRAINED CHECKPOINT
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)


if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=False
    )

elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=False
    )

else:

    model.load_state_dict(
        checkpoint,
        strict=False
    )


model.to(device)
model.eval()


print("ViT loaded successfully.")


# --------------------------------------------------
# LOAD IMAGE
# --------------------------------------------------

image = Image.open(
    r"C:\Users\m\Downloads\medicinal-plant-identification\app\uploads\aloevera.jpg"
).convert("RGB")


print("Image:", IMAGE_PATH)
print("Image size:", image.size)


# --------------------------------------------------
# PREPROCESS
# --------------------------------------------------

inputs = processor(
    images=image,
    return_tensors="pt"
)

pixel_values = inputs["pixel_values"].to(device)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

with torch.no_grad():

    outputs = model(
        pixel_values=pixel_values
    )

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )

    confidence, predicted_index = torch.max(
        probabilities,
        dim=-1
    )


predicted_class = CLASS_NAMES[
    predicted_index.item()
]

confidence_value = confidence.item() * 100


# --------------------------------------------------
# TOP 5
# --------------------------------------------------

top_values, top_indices = torch.topk(
    probabilities,
    k=5,
    dim=-1
)


print("\n==============================")
print("VIT ONLY RESULT")
print("==============================")

print(
    "Prediction:",
    predicted_class
)

print(
    "Confidence:",
    f"{confidence_value:.2f}%"
)

print("\nTop 5 predictions:")

for probability, index in zip(
    top_values[0],
    top_indices[0]
):

    print(
        f"{CLASS_NAMES[index.item()]:20s}"
        f" {probability.item() * 100:.2f}%"
    )

print("==============================")