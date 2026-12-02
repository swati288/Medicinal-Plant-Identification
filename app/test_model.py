from inference import predict_plant
from pathlib import Path


DATASET_DIR = Path("../dataset")

print("=" * 70)
print("TESTING FINETUNED MEDICINAL PLANT MODEL")
print("=" * 70)

correct = 0
total = 0

for class_dir in sorted(DATASET_DIR.iterdir()):

    if not class_dir.is_dir():
        continue

    images = [
        p for p in class_dir.iterdir()
        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    ]

    if not images:
        continue

    image_path = images[0]

    try:
        result = predict_plant(str(image_path))

        predicted = result["plant_name"]
        confidence = result["confidence"]
        expected = class_dir.name

        is_correct = predicted == expected

        if is_correct:
            correct += 1

        total += 1

        print()
        print(f"Expected   : {expected}")
        print(f"Predicted  : {predicted}")
        print(f"Confidence : {confidence}%")
        print(
            f"Result     : "
            f"{'✓ CORRECT' if is_correct else '✗ WRONG'}"
        )

    except Exception as e:
        print()
        print(f"ERROR testing {class_dir.name}: {e}")


print()
print("=" * 70)
print("FINAL RESULT")
print("=" * 70)

print(f"Correct : {correct}/{total}")

if total > 0:
    accuracy = correct / total * 100
    print(f"Accuracy: {accuracy:.2f}%")