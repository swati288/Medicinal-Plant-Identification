
import pandas as pd
from pathlib import Path

files = [
    Path("evaluation_results_external/CIMPD/cimpd_predictions.csv"),
    Path("evaluation_results_external/BD_Mediflora/bd_mediflora_predictions.csv")
]

for file in files:
    print("\nDataset:", file.parent.name)
    df = pd.read_csv(file)

    print("Total images:", len(df))
    print("\nSample image paths:")

    for path in df["image_path"].head(5):
        p = Path(str(path))
        print(path, "| Exists:", p.exists())

    existing = sum(Path(str(p)).exists() for p in df["image_path"])
    print("\nAccessible images:", existing, "/", len(df))
