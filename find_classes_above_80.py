
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

datasets = {
    "CIMPD": BASE / "evaluation_results_external" / "CIMPD" / "cimpd_predictions.csv",
    "BD-MediFlora": BASE / "evaluation_results_external" / "BD_Mediflora" / "bd_mediflora_predictions.csv"
}

for name, path in datasets.items():

    df = pd.read_csv(path)

    df["correct"] = df["true_class"] == df["predicted_class"]

    results = (
        df.groupby("true_class")
        .agg(
            Total_Images=("correct", "size"),
            Correct_Predictions=("correct", "sum")
        )
        .reset_index()
    )

    results["Accuracy_Percent"] = (
        results["Correct_Predictions"] /
        results["Total_Images"] * 100
    )

    results = results.sort_values(
        "Accuracy_Percent", ascending=False
    )

    qualified = results[results["Accuracy_Percent"] > 80]

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)

    print("\nAll class-wise accuracy:")
    print(results.to_string(index=False))

    print("\nClasses above 80%:")
    if qualified.empty:
        print("NO CLASSES ABOVE 80%")
    else:
        print(qualified.to_string(index=False))

    output = path.parent / f"{name.lower()}_all_class_accuracy.csv"
    results.to_csv(output, index=False)

    print("\nSaved:", output)
