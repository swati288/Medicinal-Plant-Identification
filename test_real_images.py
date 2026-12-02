
import sys
import json
import csv
from pathlib import Path
from collections import defaultdict, Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "app"))

from inference import predict_plant

TEST_DIR = PROJECT_DIR / "real_test"
OUTPUT_DIR = PROJECT_DIR / "evaluation_results" / "real_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

results = []
class_results = defaultdict(lambda: {"total": 0, "correct": 0})
confusion = Counter()

print("\n" + "=" * 65)
print("FINAL REAL-WORLD MODEL EVALUATION")
print("=" * 65)

for folder in sorted(TEST_DIR.iterdir()):
    if not folder.is_dir():
        continue

    actual = folder.name

    images = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        continue

    print(f"\nTesting {actual}: {len(images)} images")

    for image_path in sorted(images):
        try:
            result = predict_plant(str(image_path))

            predicted = result["plant_name"]
            confidence = result["confidence"]
            correct = predicted.lower() == actual.lower()

            class_results[actual]["total"] += 1
            if correct:
                class_results[actual]["correct"] += 1

            confusion[(actual, predicted)] += 1

            results.append({
                "actual": actual,
                "predicted": predicted,
                "confidence": confidence,
                "correct": correct,
                "image": image_path.name
            })

            print(
                f"{image_path.name}: {predicted} "
                f"({confidence}%) "
                f"{'CORRECT' if correct else 'WRONG'}"
            )

        except Exception as error:
            print(f"ERROR: {image_path.name}: {error}")

if not results:
    print("No images were successfully evaluated.")
    raise SystemExit(1)

y_true = [r["actual"] for r in results]
y_pred = [r["predicted"] for r in results]

labels = sorted(set(y_true) | set(y_pred))

accuracy = accuracy_score(y_true, y_pred)
matrix = confusion_matrix(y_true, y_pred, labels=labels)

# 1. Save individual predictions
with open(OUTPUT_DIR / "predictions.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "image", "actual", "predicted", "confidence", "correct"
    ])
    writer.writeheader()
    writer.writerows(results)

# 2. Save class-wise accuracy
with open(OUTPUT_DIR / "class_wise_accuracy.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Plant", "Correct", "Total", "Accuracy_Percent"])

    for plant, data in sorted(class_results.items()):
        class_accuracy = data["correct"] / data["total"] * 100
        writer.writerow([
            plant,
            data["correct"],
            data["total"],
            round(class_accuracy, 2)
        ])

# 3. Save classification report
report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=labels,
    zero_division=0
)

with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
    f.write("REAL-WORLD CLASSIFICATION REPORT\n\n")
    f.write(report)

# 4. Save confusion matrix as CSV
with open(OUTPUT_DIR / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Actual / Predicted"] + labels)

    for plant, row in zip(labels, matrix):
        writer.writerow([plant] + row.tolist())

# 5. Generate confusion matrix image
fig, ax = plt.subplots(figsize=(20, 17))
image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
fig.colorbar(image, ax=ax)

ax.set(
    xticks=range(len(labels)),
    yticks=range(len(labels)),
    xticklabels=labels,
    yticklabels=labels,
    xlabel="Predicted Plant",
    ylabel="Actual Plant",
    title="Medicinal Plant Identification - Confusion Matrix"
)

plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
plt.setp(ax.get_yticklabels(), fontsize=7)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
plt.close(fig)

# 6. Save overall summary
summary = {
    "total_images": len(results),
    "correct_predictions": sum(r["correct"] for r in results),
    "incorrect_predictions": sum(not r["correct"] for r in results),
    "accuracy_percent": round(accuracy * 100, 2),
    "classes_tested": len(class_results)
}

with open(OUTPUT_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

# 7. Display results
print("\n" + "=" * 65)
print("FINAL EVALUATION RESULTS")
print("=" * 65)

print("Total images:", summary["total_images"])
print("Correct:", summary["correct_predictions"])
print("Incorrect:", summary["incorrect_predictions"])
print("Accuracy:", summary["accuracy_percent"], "%")

print("\nCLASSIFICATION REPORT")
print(report)

print("\nMOST FREQUENT MISCLASSIFICATIONS")

wrong = [
    (pair, count)
    for pair, count in confusion.items()
    if pair[0] != pair[1]
]

for (actual, predicted), count in sorted(
    wrong, key=lambda item: item[1], reverse=True
)[:20]:
    print(f"{actual} -> {predicted}: {count}")

print("\n" + "=" * 65)
print("ALL EVALUATION FILES SAVED")
print("=" * 65)
print("Output folder:", OUTPUT_DIR)
