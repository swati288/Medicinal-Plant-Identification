
from pathlib import Path
import csv
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "models" / "vit"

CHECKPOINT_PATH = (
    MODEL_DIR / "best_vit_medicinal_plants_finetuned_50epochs.pth"
)

VIT_DIR = MODEL_DIR / "vit-base-patch16-224-in21k"
TEST_DIR = BASE_DIR.parent / "real_test"
OUTPUT_DIR = BASE_DIR.parent / "evaluation_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load best checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]

print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation accuracy:", checkpoint["best_val_accuracy"])
print("Number of classes:", len(class_names))

# Load processor and model
processor = ViTImageProcessor.from_pretrained(str(VIT_DIR))

from transformers import ViTModel
import torch.nn as nn

class MedicinalPlantViT(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.vit = ViTModel.from_pretrained(
            str(VIT_DIR),
            add_pooling_layer=False
        )

        self.classifier = nn.Linear(768, num_classes)

    def forward(self, pixel_values):
        outputs = self.vit(pixel_values=pixel_values)
        features = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(features)
        return logits

model = MedicinalPlantViT(len(class_names))

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(device)
model.eval()

print("All checkpoint weights loaded successfully!")

# Supported image formats
extensions = {".jpg", ".jpeg", ".png", ".webp"}

y_true = []
y_pred = []
results = []
unmapped = []

# Evaluate images
for class_dir in sorted(TEST_DIR.iterdir()):

    if not class_dir.is_dir():
        continue

    actual_class = class_dir.name

    # Do not silently map unknown classes
    if actual_class not in class_names:
        print("Skipping unsupported class:", actual_class)
        unmapped.append(actual_class)
        continue

    for image_path in sorted(class_dir.iterdir()):

        if image_path.suffix.lower() not in extensions:
            continue

        try:
            image = Image.open(image_path).convert("RGB")

            inputs = processor(
                images=image,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            with torch.no_grad():
                logits = model(inputs["pixel_values"])
                probabilities = torch.softmax(logits, dim=1)

            predicted_index = probabilities.argmax(dim=1).item()
            predicted_class = class_names[predicted_index]
            confidence = probabilities[0, predicted_index].item()

            y_true.append(actual_class)
            y_pred.append(predicted_class)

            results.append({
                "image": str(image_path),
                "actual": actual_class,
                "predicted": predicted_class,
                "confidence": round(confidence * 100, 2),
                "correct": actual_class == predicted_class
            })

        except Exception as error:
            print("Error:", image_path, error)

# Metrics
if not y_true:
    raise RuntimeError("No supported test images were evaluated.")

accuracy = accuracy_score(y_true, y_pred)

precision, recall, f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels=class_names,
    average="macro",
    zero_division=0
)

print("\n========== REAL-WORLD TEST RESULTS ==========")
print("Total evaluated images:", len(y_true))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro precision:", round(precision * 100, 2), "%")
print("Macro recall:", round(recall * 100, 2), "%")
print("Macro F1-score:", round(f1 * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    labels=class_names,
    zero_division=0
))

# Save image-level results
with open(
    OUTPUT_DIR / "real_test_predictions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Save confusion matrix
matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=class_names
)

with open(
    OUTPUT_DIR / "confusion_matrix.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow(["Actual/Predicted"] + class_names)

    for name, row in zip(class_names, matrix):
        writer.writerow([name] + row.tolist())

print("\nResults saved in:", OUTPUT_DIR)
print("Unsupported classes:", unmapped)
