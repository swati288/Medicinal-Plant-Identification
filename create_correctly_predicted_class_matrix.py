
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent

datasets = {
    "CIMPD": {
        "folder": "CIMPD",
        "file": "cimpd_predictions.csv",
        "prefix": "cimpd",
        "classes": [
            "Ashoka", "Bamboo", "Curry_Leaf", "Gauva",
            "Hibiscus", "Lemon", "Mint", "Pappaya",
            "Rose", "Tulasi"
        ]
    },
    "BD-MediFlora-22": {
        "folder": "BD_Mediflora",
        "file": "bd_mediflora_predictions.csv",
        "prefix": "bd_mediflora",
        "classes": [
            "Gauva", "Lemon", "Tulasi",
            "Hibiscus", "Neem", "Henna"
        ]
    }
}

for dataset_name, config in datasets.items():

    source = BASE / "evaluation_results_external" / config["folder"]
    output = source / "correctly_predicted_classes"
    output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(source / config["file"])

    # Find classes with at least one correct prediction
    correct_rows = df[
        (df["true_class"] == df["predicted_class"]) &
        (df["true_class"].isin(config["classes"]))
    ]

    selected_classes = [
        c for c in config["classes"]
        if c in correct_rows["true_class"].values
    ]

    # Keep ALL images belonging to selected actual classes
    # Do not remove incorrectly predicted images
    subset = df[df["true_class"].isin(selected_classes)].copy()

    # Group predictions outside selected classes as Other
    subset["predicted_group"] = subset["predicted_class"].where(
        subset["predicted_class"].isin(selected_classes),
        "Other"
    )

    # Complete reduced matrix: includes Other
    matrix = pd.crosstab(
        subset["true_class"],
        subset["predicted_group"]
    ).reindex(
        index=selected_classes,
        columns=selected_classes + ["Other"],
        fill_value=0
    )

    # Accuracy calculated using ALL images of selected actual classes
    total_images = len(subset)
    correct = (
        subset["true_class"] == subset["predicted_class"]
    ).sum()
    incorrect = total_images - correct
    accuracy = correct / total_images * 100 if total_images else 0

    # Per-class accuracy
    class_results = []

    for plant in selected_classes:
        class_data = subset[subset["true_class"] == plant]
        class_correct = (
            class_data["true_class"] == class_data["predicted_class"]
        ).sum()

        class_results.append({
            "Plant": plant,
            "Correct": int(class_correct),
            "Total": len(class_data),
            "Accuracy_Percent": (
                class_correct / len(class_data) * 100
            )
        })

    results_df = pd.DataFrame(class_results)

    # Save CSV files
    matrix.to_csv(
        output / f"{config['prefix']}_matrix_with_other.csv"
    )

    # Square matrix containing only selected prediction labels
    square_matrix = matrix[selected_classes]
    square_matrix.to_csv(
        output / f"{config['prefix']}_selected_only_matrix.csv"
    )

    results_df.to_csv(
        output / f"{config['prefix']}_class_accuracy.csv",
        index=False
    )

    # Plot complete reduced matrix
    fig, ax = plt.subplots(
        figsize=(max(8, len(selected_classes) * 1.3), 7)
    )

    im = ax.imshow(matrix.values, cmap="Blues")

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)

    ax.set_xlabel("Predicted Plant")
    ax.set_ylabel("Actual Plant")
    ax.set_title(
        f"{dataset_name} - Correctly Predicted Classes\n"
        f"{total_images} Images | Accuracy: {accuracy:.2f}%"
    )

    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(
                j, i, str(matrix.iloc[i, j]),
                ha="center", va="center"
            )

    fig.colorbar(im, ax=ax, label="Number of Images")
    fig.tight_layout()

    fig.savefig(
        output / f"{config['prefix']}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # Print verification
    print("\n" + "=" * 55)
    print(dataset_name)
    print("=" * 55)

    print("Original images:", len(df))
    print("Selected correctly predicted classes:", selected_classes)
    print("Number of selected classes:", len(selected_classes))
    print("Total images in selected classes:", total_images)
    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)
    print(f"Selected-class accuracy: {accuracy:.2f}%")

    print("\nPer-class accuracy:")
    print(results_df.to_string(index=False))

    print("\nReduced confusion matrix (including Other):")
    print(matrix)

    print("\nSquare matrix (selected labels only):")
    print(square_matrix)

    print("\nFiles saved in:", output)

print("\nBoth external evaluations completed.")
