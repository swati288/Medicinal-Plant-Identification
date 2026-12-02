import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "evaluation_results_external" / "CIMPD"
OUTPUT = SOURCE / "corrected"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE / "cimpd_predictions.csv")

classes = [
    "Ashoka", "Bamboo", "Curry_Leaf", "Gauva", "Hibiscus",
    "Lemon", "Mint", "Pappaya", "Rose", "Tulasi"
]

df["predicted_group"] = df["predicted_class"].where(
    df["predicted_class"].isin(classes), "Other"
)

matrix = pd.crosstab(
    df["true_class"], df["predicted_group"]
).reindex(
    index=classes,
    columns=classes + ["Other"],
    fill_value=0
)

matrix.to_csv(OUTPUT / "cimpd_complete_confusion_matrix.csv")

correct = (df["true_class"] == df["predicted_class"]).sum()
accuracy = accuracy_score(df["true_class"], df["predicted_class"])

print("Total images:", len(df))
print("Correct predictions:", correct)
print("Incorrect predictions:", len(df) - correct)
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nComplete confusion matrix:")
print(matrix)

fig, ax = plt.subplots(figsize=(14, 8))
image = ax.imshow(matrix.values, cmap="Blues")

ax.set_xticks(range(len(matrix.columns)))
ax.set_xticklabels(matrix.columns, rotation=40, ha="right")
ax.set_yticks(range(len(matrix.index)))
ax.set_yticklabels(matrix.index)

ax.set_xlabel("Predicted Plant")
ax.set_ylabel("Actual Plant")
ax.set_title("CIMPD External Evaluation\nAll Images")

for i in range(len(matrix.index)):
    for j in range(len(matrix.columns)):
        ax.text(j, i, str(matrix.iloc[i, j]),
                ha="center", va="center")

fig.colorbar(image, ax=ax, label="Number of Images")
fig.tight_layout()

fig.savefig(
    OUTPUT / "cimpd_complete_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nCorrected files saved in:", OUTPUT)