
import sys
from pathlib import Path

# Import the existing inference function
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "app"))

from inference import predict_plant

TEST_DIR = PROJECT_DIR / "real_test"

plant_folders = [
    "Amruta_Balli",
    "Betel"
]

print("\n" + "=" * 65)
print("REAL-WORLD IMAGE EVALUATION")
print("=" * 65)

total = 0
correct = 0

for actual_plant in plant_folders:

    folder = TEST_DIR / actual_plant

    if not folder.exists():
        print(f"Folder not found: {folder}")
        continue

    print(f"\nACTUAL PLANT: {actual_plant}")
    print("-" * 65)

    images = sorted([
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".webp"]
    ])

    for image_path in images:

        try:
            result = predict_plant(str(image_path))

            predicted = result["plant_name"]
            confidence = result["confidence"]

            is_correct = predicted.lower() == actual_plant.lower()

            total += 1
            if is_correct:
                correct += 1

            print(f"\nImage: {image_path.name}")
            print(f"Actual: {actual_plant}")
            print(f"Predicted: {predicted}")
            print(f"Confidence: {confidence}%")
            print(f"Correct: {'YES' if is_correct else 'NO'}")

            print("Top 5 predictions:")

            for item in result.get("top_predictions", []):
                print(
                    f"  {item['plant']}: "
                    f"{item['confidence']}%"
                )

        except Exception as error:
            print(f"Error processing {image_path.name}: {error}")

print("\n" + "=" * 65)
print("FINAL RESULTS")
print("=" * 65)

print(f"Total images tested: {total}")
print(f"Correct predictions: {correct}")
print(f"Incorrect predictions: {total - correct}")

if total:
    accuracy = (correct / total) * 100
    print(f"Accuracy: {accuracy:.2f}%")

print("=" * 65)
