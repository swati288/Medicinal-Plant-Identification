
import pandas as pd
from pathlib import Path

files = {
    "CIMPD": Path("evaluation_results_external/CIMPD/cimpd_predictions.csv"),
    "BD-MediFlora": Path("evaluation_results_external/BD_Mediflora/bd_mediflora_predictions.csv")
}

THRESHOLD = 80

for name, path in files.items():
    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    df = pd.read_csv(path)

    df["correct"] = (
        df["true_class"].astype(str).str.lower()
        == df["predicted_class"].astype(str).str.lower()
    )

    df["confidence_percent"] = pd.to_numeric(
        df["confidence_percent"], errors="coerce"
    )

    accepted = df[df["confidence_percent"] >= THRESHOLD].copy()

    print("Total external images:", len(df))
    print("Images with confidence >= 80%:", len(accepted))

    if len(accepted) == 0:
        print("No images passed the confidence threshold.")
        continue

    accuracy = accepted["correct"].mean() * 100
    coverage = len(accepted) / len(df) * 100

    print(f"Selective accuracy: {accuracy:.2f}%")
    print(f"Coverage: {coverage:.2f}%")

    results = (
        accepted.groupby("true_class")
        .agg(
            Accepted_Images=("correct", "size"),
            Correct=("correct", "sum")
        )
        .reset_index()
    )

    results["Accuracy_Percent"] = (
        results["Correct"] / results["Accepted_Images"] * 100
    )

    print("\nClass-wise results:")
    print(results.to_string(index=False))

    output = path.parent / "confidence_filtered_results.csv"
    results.to_csv(output, index=False)

    print("\nSaved:", output)
