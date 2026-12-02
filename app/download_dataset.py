
from datasets import load_dataset
from pathlib import Path
from collections import Counter

# Save downloaded images in the project's dataset folder
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "dataset"

def main():
    print("Connecting to the medicinal plant dataset...")

    # Load the verified 40-class medicinal plant dataset
    dataset = load_dataset(
        "Project-AgML/DIMPSAR_medicinal_plant_classification",
        split="train"
    )

    print("Dataset columns:", dataset.column_names)
    print("Total images:", len(dataset))

    # Check that the required columns exist
    if "image" not in dataset.column_names or "label" not in dataset.column_names:
        print("ERROR: Expected 'image' and 'label' columns were not found.")
        print("Please share the columns printed above.")
        return

    label_feature = dataset.features["label"]
    class_names = getattr(label_feature, "names", None)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    saved = 0

    for index, item in enumerate(dataset):
        try:
            label = item["label"]

            if isinstance(label, int) and class_names:
                class_name = class_names[label]
            else:
                class_name = str(label)

            image = item["image"]

            if image is None:
                continue

            # Ensure the image is in a standard RGB format
            image = image.convert("RGB")

            class_folder = OUTPUT_DIR / class_name
            class_folder.mkdir(parents=True, exist_ok=True)

            image_path = class_folder / f"image_{index:05d}.jpg"
            image.save(image_path, format="JPEG", quality=95)

            counts[class_name] += 1
            saved += 1

            if saved % 500 == 0:
                print(f"Saved {saved} images...")

        except Exception as error:
            print(f"Skipping image {index}: {error}")

    print("\nDownload and extraction finished.")
    print("Images saved:", saved)
    print("Dataset location:", OUTPUT_DIR)
    print("\nImages saved per class:")

    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")

    print("\nIMPORTANT: Check the folder names before retraining.")

if __name__ == "__main__":
    main()
