
import json
from pathlib import Path

path = Path("data_splits/clean_split_seed42.json")

with open(path, "r") as f:
    data = json.load(f)

print("JSON KEYS:")
print(list(data.keys()))

print("\nSPLIT SUMMARY:")
print(json.dumps(data.get("summary", {}), indent=2))

print("\nOTHER TOP-LEVEL DATA:")
for key, value in data.items():
    if key not in ["class_names", "summary"]:
        if isinstance(value, list):
            print(key, ":", len(value), "entries")
        else:
            print(key, ":", type(value).__name__)
