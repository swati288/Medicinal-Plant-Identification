
import torch
import pandas as pd
import numpy as np

from pathlib import Path
from PIL import Image
from torchvision import transforms
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

VIT_DIR = PROJECT_DIR / "models" / "vit" / "vit-base-patch16-224-in21k"

CHECKPOINT_PATH = (
    PROJECT_DIR / "models" / "vit" /
    "best_vit_medicinal_plants_finetuned_50epochs.pth"
)

EXTERNAL_DATASETS = {
    "External_Dataset_1": PROJECT_DIR / "external_dataset_1",
    "External_Dataset_2": PROJECT_DIR / "external_dataset_2"
}
RESULTS_DIR = PROJECT_DIR / "evaluation_results_external"


# --------------------------------------------------
# CLASS NAMES - EXACT TRAINING ORDER
# --------------------------------------------------

CLASS_NAMES = [
    "Aloevera", "Amla", "Amruta_Balli", "Arali", "Ashoka",
    "Ashwagandha", "Avacado", "Bamboo", "Basale", "Betel",
    "Betel_Nut", "Brahmi", "Castor", "Curry_Leaf", "Doddapatre",
    "Ekka", "Ganike", "Gauva", "Geranium", "Henna",
    "Hibiscus", "Honge", "Insulin", "Jasmine", "Lemon",
    "Lemon_grass", "Mango", "Mint", "Nagadali", "Neem",
    "Nithyapushpa", "Nooni", "Pappaya", "Pepper",
    "Pomegranate", "Raktachandini", "Rose", "Sapota",
    "Tulasi", "Wood_sorel"
]


# --------------------------------------------------
# DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# --------------------------------------------------
# LOAD IMAGE PROCESSOR
# --------------------------------------------------

processor = ViTImageProcessor.from_pretrained(
    str(VIT_DIR),
    local_files_only=True
)

print("Image mean:", processor.image_mean)
print("Image std:", processor.image_std)


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=processor.image_mean,
        std=processor.image_std
    )
])


# --------------------------------------------------
# LOAD EXACT ORIGINAL MODEL
# --------------------------------------------------

print("\nLoading original ViT architecture...")

model = ViTForImageClassification.from_pretrained(
    str(VIT_DIR),
    num_labels=len(CLASS_NAMES),
    ignore_mismatched_sizes=True,
    local_files_only=True
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

saved_classes = checkpoint.get("class_names")

if saved_classes is not None and list(saved_classes) != CLASS_NAMES:
    raise ValueError("Checkpoint class order mismatch!")

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(device)
model.eval()

print("Checkpoint epoch:", checkpoint.get("epoch"))
print("Best validation accuracy:", checkpoint.get("best_val_accuracy"))
print("Model loaded successfully!")


# --------------------------------------------------
# EVALUATE EXTERNAL DATASETS INDEPENDENTLY
# --------------------------------------------------

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
comparison_rows = []
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for dataset_name, dataset_dir in EXTERNAL_DATASETS.items():
    output_dir = RESULTS_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = []
    y_pred = []
    records = []

    print(f"\nStarting evaluation: {dataset_name}")
    if not dataset_dir.is_dir():
        print("Dataset directory not found:", dataset_dir)

    for class_name in CLASS_NAMES:
        class_dir = dataset_dir / class_name
        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in image_extensions:
                continue

            try:
                with Image.open(image_path) as source_image:
                    image = source_image.convert("RGB")
                image_tensor = transform(image).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(pixel_values=image_tensor)
                    probabilities = torch.softmax(outputs.logits, dim=1)
                    confidence, predicted_index = torch.max(probabilities, dim=1)

                predicted_class = CLASS_NAMES[predicted_index.item()]
                confidence_value = confidence.item()
                y_true.append(class_name)
                y_pred.append(predicted_class)
                records.append({
                    "image": str(image_path.relative_to(dataset_dir)),
                    "actual": class_name,
                    "predicted": predicted_class,
                    "confidence": confidence_value,
                    "correct": class_name == predicted_class
                })
            except Exception as error:
                print("Error:", image_path, error)

    count = len(y_true)
    accuracy = accuracy_score(y_true, y_pred) if count else 0.0
    precision = precision_score(
        y_true, y_pred, labels=CLASS_NAMES, average="macro", zero_division=0
    ) if count else 0.0
    recall = recall_score(
        y_true, y_pred, labels=CLASS_NAMES, average="macro", zero_division=0
    ) if count else 0.0
    f1 = f1_score(
        y_true, y_pred, labels=CLASS_NAMES, average="macro", zero_division=0
    ) if count else 0.0

    print(f"\n========== {dataset_name} RESULTS ==========")
    print("Total images:", count)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro Precision: {precision * 100:.2f}%")
    print(f"Macro Recall: {recall * 100:.2f}%")
    print(f"Macro F1-score: {f1 * 100:.2f}%")

    if count:
        report_text = classification_report(
            y_true,
            y_pred,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            zero_division=0
        )
        report_data = classification_report(
            y_true,
            y_pred,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )
        report_df = pd.DataFrame(report_data).transpose()
    else:
        report_text = "No images were evaluated for this dataset.\n"
        report_df = pd.DataFrame(
            0.0,
            index=CLASS_NAMES,
            columns=["precision", "recall", "f1-score", "support"]
        )

    print("\nClassification Report:\n")
    print(report_text)
    (output_dir / "classification_report.txt").write_text(
        report_text,
        encoding="utf-8"
    )
    report_df.to_csv(output_dir / "classification_report.csv", index_label="class")
    pd.DataFrame(
        records,
        columns=["image", "actual", "predicted", "confidence", "correct"]
    ).to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    raw_cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    row_totals = raw_cm.sum(axis=1, keepdims=True)
    normalized_cm = np.divide(
        raw_cm,
        row_totals,
        out=np.zeros_like(raw_cm, dtype=float),
        where=row_totals != 0
    )

    pd.DataFrame(raw_cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        output_dir / "confusion_matrix_raw.csv",
        index_label="actual"
    )
    pd.DataFrame(
        normalized_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(output_dir / "confusion_matrix_normalized.csv", index_label="actual")

    for matrix, title, filename, fmt in (
        (raw_cm, "Raw Confusion Matrix", "confusion_matrix_raw.png", "d"),
        (normalized_cm, "Normalized Confusion Matrix", "confusion_matrix_normalized.png", ".2f")
    ):
        plt.figure(figsize=(20, 17))
        sns.heatmap(
            matrix,
            annot=False,
            fmt=fmt,
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES
        )
        plt.xlabel("Predicted Class")
        plt.ylabel("Actual Class")
        plt.title(f"{dataset_name} ViT {title}")
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=300)
        plt.close()

    comparison_rows.append({
        "dataset": dataset_name,
        "image_count": count,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    })
    print("Results saved to:", output_dir)

pd.DataFrame(comparison_rows).to_csv(
    RESULTS_DIR / "dataset_comparison.csv",
    index=False
)
print("\nDataset comparison saved to:", RESULTS_DIR / "dataset_comparison.csv")
