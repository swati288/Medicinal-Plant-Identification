
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from pathlib import Path

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "evaluation_results_external" / "BD_Mediflora"
OUTPUT = BASE / "evaluation_results_external" / "BD_Mediflora" / "corrected"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE / "bd_mediflora_predictions.csv")

classes = [
    "Gauva", "Lemon", "Tulasi",
    "Hibiscus", "Neem", "Henna"
]

# Preserve every prediction; group other predicted classes.
df["predicted_group"] = df["predicted_class"].where(
    df["predicted_class"].isin(classes),
    "Other"
)

# Build a complete matrix from all 785 images.
matrix = pd.crosstab(
    df["true_class"],
    df["predicted_group"]
).reindex(
    index=classes,
    columns=classes + ["Other"],
    fill_value=0
)

matrix.to_csv(OUTPUT / "bd_mediflora_complete_confusion_matrix.csv")

# Calculate accuracy from original predictions.
accuracy = accuracy_score(
    df["true_class"],
    df["predicted_class"]
)

print("Total images:", len(df))
print("Correct predictions:", (df["true_class"] == df["predicted_class"]).sum())
print("Incorrect predictions:", (df["true_class"] != df["predicted_class"]).sum())
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nComplete confusion matrix:")
print(matrix)

# Draw the complete matrix.
fig, ax = plt.subplots(figsize=(12, 7))

image = ax.imshow(matrix.values, cmap="Blues")

ax.set_xticks(range(len(matrix.columns)))
ax.set_xticklabels(matrix.columns, rotation=35, ha="right")
ax.set_yticks(range(len(matrix.index)))
ax.set_yticklabels(matrix.index)

ax.set_xlabel("Predicted Plant")
ax.set_ylabel("Actual Plant")
ax.set_title("BD-MediFlora-22 External Evaluation\nAll 785 Images")

for i in range(len(matrix.index)):
    for j in range(len(matrix.columns)):
        ax.text(
            j, i, str(matrix.iloc[i, j]),
            ha="center", va="center"
        )

fig.colorbar(image, ax=ax, label="Number of Images")
fig.tight_layout()

fig.savefig(
    OUTPUT / "bd_mediflora_complete_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nCorrected files saved in:", OUTPUT)
