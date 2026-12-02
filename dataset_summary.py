from pathlib import Path

dataset = Path("dataset")

print("\nFINAL DATASET SUMMARY")
print("=" * 45)

total = 0

for folder in sorted(dataset.iterdir()):
    if folder.is_dir():
        count = sum(1 for f in folder.iterdir() if f.is_file())
        total += count
        print(f"{folder.name:<22} {count:>5} images")

print("=" * 45)
print(f"Total training images: {total}")
print(f"Total classes: {sum(1 for p in dataset.iterdir() if p.is_dir())}")
