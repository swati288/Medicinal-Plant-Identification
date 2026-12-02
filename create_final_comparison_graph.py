
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# Project directory
BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "evaluation_results"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Evaluation results
data = {
    "Evaluation": [
        "Internal Validation",
        "Real-Test Images",
        "CIMPD",
        "BD-MediFlora-22"
    ],
    "Accuracy": [99.24, 32.47, 16.12, 7.90],
    "Images": [5945, 154, 2674, 785]
}

df = pd.DataFrame(data)

# Save comparison data
df.to_csv(
    OUTPUT / "final_accuracy_comparison.csv",
    index=False
)

# Create graph
fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    df["Evaluation"],
    df["Accuracy"],
    width=0.55
)

# Add accuracy labels
for bar, accuracy, images in zip(
    bars, df["Accuracy"], df["Images"]
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.5,
        f"{accuracy:.2f}%\n({images:,} images)",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax.set_title(
    "Vision Transformer - Model Accuracy Comparison",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Evaluation Dataset")
ax.set_ylabel("Accuracy (%)")

ax.set_ylim(0, 115)
ax.set_yticks(range(0, 101, 10))
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

plt.xticks(rotation=12, ha="right")
plt.tight_layout()

# Save graph
graph_path = OUTPUT / "final_accuracy_comparison.png"

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nComparison graph saved successfully!")
print("Graph:", graph_path)
print("CSV:", OUTPUT / "final_accuracy_comparison.csv")
print("\nEvaluation Summary:")
print(df.to_string(index=False))
